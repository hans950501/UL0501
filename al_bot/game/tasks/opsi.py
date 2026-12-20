"""大型作戰（大世界 Operation Siren）代打模組：
支援港口日常/補給、行動力自動補箱、隱秘海域清理、深淵海域攻略、塞壬要塞清圖與安全海域自律循環.
"""

from __future__ import annotations

import time
from typing import Any

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger

logger = get_logger("task.opsi")


class OperationSirenTask(BaseTask):
    """大型作戰自動化狀態機."""

    task_id = "opsi"
    display_name = "大型作戰（大世界）"

    def __init__(self, nav, config: dict[str, Any]) -> None:
        super().__init__(nav, config)
        self._deadline: float = 0.0
        self._ap_exhausted: bool = False

    def _time_exceeded(self) -> bool:
        return time.time() >= self._deadline

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("opsi", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過大型作戰")

        max_minutes = max(5, int(cfg.get("max_runtime_minutes", 45)))
        self._deadline = time.time() + max_minutes * 60
        self._ap_exhausted = False

        logger.info("開始執行【大型作戰】，最長執行時間：%d 分鐘", max_minutes)
        if not self._enter_opsi():
            return TaskResult(self.display_name, False, "無法進入大型作戰介面")

        stats: dict[str, int] = {
            "port_actions": 0,
            "obscure_cleared": 0,
            "abyssal_cleared": 0,
            "stronghold_cleared": 0,
            "safe_zone_loops": 0,
            "ap_boxes_used": 0,
        }

        # 0. 先檢查目前所在海域是否處於未清完狀態（例如上次中斷在特殊海域內）
        self._clear_current_zone_if_active()

        # 1. 港口日常任務接取/提交與商店補給
        if cfg.get("port_missions", True) and not self._time_exceeded():
            stats["port_actions"] = self._run_port_missions_and_shop(cfg)

        # 2. 優先清理：隱秘海域（座標記錄儀）
        if cfg.get("clear_obscure_zones", True) and not self._time_exceeded() and not self._ap_exhausted:
            stats["obscure_cleared"] = self._clear_storage_coordinate_zones(
                zone_label="隱秘海域",
                keywords=KW["opsi_obscure"],
                template_name="opsi_obscure_logger",
                cfg=cfg,
                stats=stats,
                max_zones=6,
                zone_timeout_sec=420,
            )

        # 3. 優先清理：深淵海域（塞壬深淵座標）
        if cfg.get("clear_abyssal_zones", True) and not self._time_exceeded() and not self._ap_exhausted:
            stats["abyssal_cleared"] = self._clear_storage_coordinate_zones(
                zone_label="深淵海域",
                keywords=KW["opsi_abyssal"],
                template_name="opsi_abyssal_logger",
                cfg=cfg,
                stats=stats,
                max_zones=5,
                zone_timeout_sec=480,
                is_boss_zone=True,
            )

        # 4. 清理：塞壬要塞（大型據點）
        if cfg.get("clear_stronghold", True) and not self._time_exceeded() and not self._ap_exhausted:
            stats["stronghold_cleared"] = self._clear_strongholds(cfg, stats)

        # 5. 安全海域侵蝕自律循環
        if cfg.get("farm_safe_zone", True) and not self._time_exceeded() and not self._ap_exhausted:
            stats["safe_zone_loops"] = self._farm_safe_zones(cfg, stats)

        # 結束後返回母港，確保後續任務或關閉模擬器處於安全畫面
        self.nav.return_to_main()
        total_actions = sum(stats.values())
        summary = (
            f"大型作戰完成：隱秘海域 {stats['obscure_cleared']}、"
            f"深淵海域 {stats['abyssal_cleared']}、"
            f"塞壬要塞 {stats['stronghold_cleared']}、"
            f"安全海域 {stats['safe_zone_loops']} 輪"
        )
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=total_actions,
            details=stats,
        )

    # ------------------------------------------------------------------
    # 進入與大世界基礎互動
    # ------------------------------------------------------------------
    def _enter_opsi(self) -> bool:
        """從母港進入大型作戰畫面，若已在大型作戰則直接返回 True."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self._is_in_opsi_hud(img, boxes):
            logger.info("目前已在大型作戰介面")
            return True

        if not self.nav.open_battle_menu():
            return False

        hit = self.nav.find_and_tap(
            template_name="btn_battle_opsi",
            keywords=KW["opsi_entry"],
            fallback_pos=POS["battle_opsi"],
            timeout=6.0,
            label="進入大型作戰",
        )
        if hit is None:
            return False

        # 等待大世界載入完成，順便點掉領航員 TB 對話或月度結算彈窗
        deadline = time.time() + 35
        while time.time() < deadline:
            self.device.sleep(2.0)
            img = self.nav.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)
            if self._is_in_opsi_hud(img, boxes):
                logger.info("已成功進入大型作戰地圖介面")
                return True
            if self._handle_opsi_popups(img, boxes):
                continue
            # 點掉領航員劇情對話
            self.device.tap(*POS["safe_blank"], label="大世界入場過場")
        self.nav.save_debug_screenshot("opsi_enter_failed")
        return False

    def _is_in_opsi_hud(self, img, boxes) -> bool:
        markers = 0
        for kw_key in ("opsi_overview", "opsi_storage", "opsi_info", "opsi_auto_search"):
            if self.vision.ocr.find_first(img, KW[kw_key], boxes=boxes) is not None:
                markers += 1
                if markers >= 2:
                    return True
        return False

    def _handle_opsi_popups(self, img, boxes, cfg: dict[str, Any] | None = None, stats: dict[str, int] | None = None) -> bool:
        """處理大世界專屬彈窗（行動力不足、領航員提示、離開海域確認、通用獎勵彈窗）."""
        if self.nav.handle_common_popups(img, boxes):
            return True

        # 行動力不足彈窗
        if self.vision.ocr.find_first(img, KW["ap_empty"], boxes=boxes) is not None:
            auto_box = True if cfg is None else bool(cfg.get("auto_use_ap_box", True))
            if auto_box:
                logger.info("偵測到行動力不足彈窗，嘗試自動補充行動力箱...")
                conf = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
                if conf:
                    self.device.tap(conf.cx, conf.cy, label="開啟行動力補充")
                    self.device.sleep(1.3)
                    used = self._use_ap_box_in_dialog()
                    if used and stats is not None:
                        stats["ap_boxes_used"] += 1
                    if not used:
                        self._ap_exhausted = True
                    return True
            else:
                logger.info("行動力不足且未開啟自動補箱，標記本次大世界行動力耗盡")
                self._ap_exhausted = True
                cancel = self.vision.ocr.find_first(img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"])
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="取消行動力彈窗")
                return True

        # 大世界探索事件選項彈窗（常見 TB 詢問是否開啟裝置/調查，優先選確定）
        if self.vision.ocr.find_first(img, ("是否調查", "是否啟動", "啟動裝置", "離開當前海域"), boxes=boxes) is not None:
            conf = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="確認大世界事件")
                return True

        return False

    def _use_ap_box_in_dialog(self) -> bool:
        """在行動力補充視窗中選擇行動力儲備箱並確認使用."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        use_btn = self.vision.find_button(
            img,
            template_name="btn_opsi_ap_use",
            keywords=("使用", "確認", "確定"),
            roi=ROI_REGIONS["center_dialog"],
            ocr_boxes=boxes,
        )
        if use_btn is None:
            logger.warning("行動力補充視窗未找到可用的行動力箱或使用按鈕")
            self.device.tap(*POS["safe_blank"], label="關閉行動力視窗")
            return False

        # 先嘗試點選行動力箱項目再點確認/使用
        ap_item = self.vision.ocr.find_first(img, KW["opsi_ap_box"], boxes=boxes)
        if ap_item:
            self.device.tap(ap_item.cx, ap_item.cy, label="選擇行動力儲備箱")
            self.device.sleep(0.7)

        self.device.tap(use_btn.cx, use_btn.cy, label="確認使用行動力箱")
        self.device.sleep(1.2)
        self.device.tap(*POS["safe_blank"], label="關閉補箱提示")
        logger.info("已成功使用行動力儲備箱")
        return True

    def _ensure_ap(self, min_needed: int, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """檢查頂部行動力數值，不足時主動點擊行動力條補充."""
        img = self.nav.capture()
        ap_val = self.vision.ocr.read_int(img, ROI_REGIONS["opsi_ap_roi"])
        if ap_val is not None:
            logger.debug("目前大世界行動力：%d（需求：%d）", ap_val, min_needed)
            if ap_val >= min_needed:
                return True
            if not cfg.get("auto_use_ap_box", True):
                logger.info("行動力 %d 低於需求 %d，且停用自動補箱", ap_val, min_needed)
                self._ap_exhausted = True
                return False
            logger.info("行動力偏低（%d < %d），主動點擊行動力條補箱", ap_val, min_needed)
            self.device.tap(*POS["opsi_ap_bar"], label="點擊行動力條")
            self.device.sleep(1.2)
            if self._use_ap_box_in_dialog():
                stats["ap_boxes_used"] += 1
                return True
            self._ap_exhausted = True
            return False
        # 若 OCR 無法讀出行動力數字，仍放行由遊戲彈窗觸發 _handle_opsi_popups 處理
        return True

    def _clear_current_zone_if_active(self) -> None:
        """進入大世界時，若當前海域有『自律尋敵』按鈕且位於非港口區域，先順手清完."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["opsi_auto_stop"], boxes=boxes) is not None:
            logger.info("偵測到目前海域正在自律尋敵中，接手等待完成...")
            self._wait_auto_search_complete(timeout_sec=360)

    # ------------------------------------------------------------------
    # 1. 港口日常任務與商店補給
    # ------------------------------------------------------------------
    def _run_port_missions_and_shop(self, cfg: dict[str, Any]) -> int:
        logger.info("【大型作戰】開始檢查情報日常任務與港口補給...")
        actions = 0

        # Step A: 開啟底部『情報』（實測 802, 659）接取/領取已完成每日任務
        info_btn = self.nav.find_and_tap(
            template_name="btn_opsi_info",
            keywords=KW["opsi_info"],
            roi=ROI_REGIONS["opsi_bottom_menu"],
            fallback_pos=POS["opsi_info"],
            timeout=4.0,
            label="大世界情報任務",
        )
        if info_btn:
            self.device.sleep(1.5)
            for _ in range(5):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                if self._handle_opsi_popups(img, boxes, cfg):
                    continue
                claim = self.vision.ocr.find_first(img, ("領取", "提交", "接取", "全部接取"), boxes=boxes)
                if claim is None:
                    break
                self.device.tap(claim.cx, claim.cy, label=f"大世界任務-{claim.text}")
                self.device.sleep(1.2)
                self.device.tap(*POS["safe_blank"], label="關閉任務獎勵")
                actions += 1
            # 關閉情報視窗回到大世界地圖
            self.device.tap(*POS["top_back"], label="關閉情報視窗")
            self.device.sleep(1.2)

        # Step B: 若目前在港口海域（偵測到右下『進入港口』或『港口補給/商店』），進港檢視每日可購項目
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        enter_port = self.vision.ocr.find_first(img, KW["opsi_enter_port"], boxes=boxes)
        if enter_port is not None:
            self.device.tap(enter_port.cx, enter_port.cy, label="進入港口補給")
            self.device.sleep(1.6)
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
        shop_btn = self.vision.ocr.find_first(img, KW["opsi_port_shop"], boxes=boxes)
        if shop_btn is not None:
            logger.info("偵測到港口補給商店，進入檢視每日可購項目")
            self.device.tap(shop_btn.cx, shop_btn.cy, label="開啟港口商店")
            self.device.sleep(1.5)
            actions += self._buy_port_shop_items()
            self.device.tap(*POS["top_back"], label="離開港口商店")
            self.device.sleep(1.2)

        return actions

    def _buy_port_shop_items(self) -> int:
        """在港口商店優先購買行動力箱、座標記錄儀與高價值物資."""
        bought = 0
        priority_items = ("行動力", "座標記錄儀", "深淵", "金", "紫", "維修箱", "改裝")
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        for kw in priority_items:
            item = self.vision.ocr.find_first(img, kw, boxes=boxes)
            if item is None:
                continue
            self.device.tap(item.cx, item.cy, label=f"選購港口物資-{kw}")
            self.device.sleep(1.0)
            buy_btn = self.nav.find_and_tap(
                keywords=KW["opsi_buy"],
                roi=ROI_REGIONS["center_dialog"],
                timeout=2.5,
                label="購買港口物資",
            )
            if buy_btn:
                self.device.sleep(1.0)
                self.device.tap(*POS["safe_blank"], label="關閉購買獲得提示")
                bought += 1
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
        return bought

    # ------------------------------------------------------------------
    # 2 & 3. 清理隱秘海域 / 深淵海域（透過儲物倉使用座標記錄儀）
    # ------------------------------------------------------------------
    def _clear_storage_coordinate_zones(
        self,
        *,
        zone_label: str,
        keywords: tuple[str, ...],
        template_name: str,
        cfg: dict[str, Any],
        stats: dict[str, int],
        max_zones: int = 5,
        zone_timeout_sec: int = 420,
        is_boss_zone: bool = False,
    ) -> int:
        logger.info("【大型作戰】開始檢查並清理『%s』...", zone_label)
        cleared = 0

        for idx in range(max_zones):
            if self._time_exceeded() or self._ap_exhausted:
                break

            # 先確保行動力足夠（隱秘約需 20~60，深淵約需 40~100）
            min_ap = 60 if is_boss_zone else 40
            if not self._ensure_ap(min_ap, cfg, stats):
                break

            # 開啟底部『儲物艙』（實測 669, 659）
            storage_btn = self.nav.find_and_tap(
                template_name="btn_opsi_storage",
                keywords=KW["opsi_storage"],
                roi=ROI_REGIONS["opsi_bottom_menu"],
                fallback_pos=POS["opsi_storage"],
                timeout=4.5,
                label="開啟大世界儲物艙",
            )
            if storage_btn is None:
                logger.warning("找不到儲物倉按鈕，停止 %s 清理", zone_label)
                break
            self.device.sleep(1.6)

            # 在儲物倉尋找座標記錄儀（支援往下滑動搜尋）
            found_item = None
            for scroll in range(3):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                found_item = self.vision.find_button(
                    img,
                    template_name=template_name,
                    keywords=keywords,
                    ocr_boxes=boxes,
                )
                if found_item is not None:
                    break
                if scroll < 2:
                    self.device.swipe(640, 520, 640, 220, duration_ms=420)
                    self.device.sleep(0.8)

            if found_item is None:
                logger.info("儲物倉中沒有剩餘的『%s』座標道具", zone_label)
                self.device.tap(*POS["top_back"], label="關閉儲物倉")
                self.device.sleep(1.2)
                break

            logger.info("找到『%s』道具（第 %d 個），點擊使用並前往海域", zone_label, idx + 1)
            self.device.tap(found_item.cx, found_item.cy, label=f"選取{zone_label}道具")
            self.device.sleep(1.0)

            # 點擊「使用 / 解析」
            used = self.nav.find_and_tap(
                keywords=KW["opsi_use_item"],
                roi=ROI_REGIONS["center_dialog"],
                timeout=3.5,
                label=f"使用{zone_label}座標",
            )
            if used is None:
                self.device.tap(*POS["top_back"], label="返回大世界")
                break
            self.device.sleep(1.6)

            # 點擊「前往 / 進入海域」
            entered = self._confirm_enter_zone(cfg, stats)
            if not entered:
                logger.warning("無法進入 %s，返回地圖重試下一項", zone_label)
                self.device.tap(*POS["top_back"], label="退出選圖")
                self.device.sleep(1.2)
                continue

            # 進入海域後開啟自律尋敵並等待全清
            ok = self._run_auto_search_until_clear(
                zone_label=zone_label,
                cfg=cfg,
                stats=stats,
                timeout_sec=zone_timeout_sec,
                retry_on_boss_wipe=is_boss_zone,
            )
            if ok:
                cleared += 1
                logger.info("『%s』第 %d 個海域清理完成！", zone_label, cleared)
            else:
                logger.warning("『%s』清理逾時或中斷，嘗試離開海域", zone_label)

            self._leave_special_zone_if_needed()

        return cleared

    # ------------------------------------------------------------------
    # 4. 清理塞壬要塞（從總覽或情報定位）
    # ------------------------------------------------------------------
    def _clear_strongholds(self, cfg: dict[str, Any], stats: dict[str, int]) -> int:
        logger.info("【大型作戰】開始搜尋並清理『塞壬要塞』...")
        cleared = 0
        for idx in range(3):
            if self._time_exceeded() or self._ap_exhausted:
                break
            # 塞壬要塞入場通常消耗 200 行動力
            if not self._ensure_ap(200, cfg, stats):
                logger.info("行動力不足 200，略過塞壬要塞")
                break

            # 透過底部「作戰總覽」（實測 1028, 659）地圖檢視要塞紅渦標記或「塞壬要塞」文字
            self.nav.find_and_tap(
                template_name="btn_opsi_overview",
                keywords=KW["opsi_overview"],
                roi=ROI_REGIONS["opsi_bottom_menu"],
                fallback_pos=POS["opsi_overview"],
                timeout=4.5,
                label="開啟作戰總覽",
            )
            self.device.sleep(1.8)

            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            stronghold = self.vision.find_button(
                img,
                template_name="opsi_stronghold",
                keywords=KW["opsi_stronghold"],
                ocr_boxes=boxes,
            )
            if stronghold is None:
                logger.info("海域總覽上目前沒有偵測到『塞壬要塞』")
                self.device.tap(*POS["top_back"], label="退出總覽")
                self.device.sleep(1.2)
                break

            logger.info("定位到塞壬要塞（第 %d 座），準備進入自律清圖", idx + 1)
            self.device.tap(stronghold.cx, stronghold.cy, label="選擇塞壬要塞")
            self.device.sleep(1.3)

            if not self._confirm_enter_zone(cfg, stats):
                self.device.tap(*POS["top_back"], label="退出總覽")
                break

            ok = self._run_auto_search_until_clear(
                zone_label="塞壬要塞",
                cfg=cfg,
                stats=stats,
                timeout_sec=900,  # 要塞戰鬥場次較多，給予 15 分鐘上限
                retry_on_boss_wipe=True,
            )
            if ok:
                cleared += 1
                logger.info("塞壬要塞第 %d 座清理完成！", cleared)
            self._leave_special_zone_if_needed()

        return cleared

    # ------------------------------------------------------------------
    # 5. 安全海域侵蝕自律循環
    # ------------------------------------------------------------------
    def _farm_safe_zones(self, cfg: dict[str, Any], stats: dict[str, int]) -> int:
        corrosion = max(1, min(6, int(cfg.get("safe_zone_corrosion", 5))))
        max_loops = max(1, int(cfg.get("safe_zone_max_loops", 10)))
        logger.info("【大型作戰】開始刷侵蝕 %d 安全海域（最多 %d 輪）...", corrosion, max_loops)
        loops = 0

        for loop_idx in range(max_loops):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._ensure_ap(40, cfg, stats):
                break

            if loop_idx == 0:
                # 首次透過總覽挑一個對應侵蝕等級的安全海域
                if not self._enter_safe_zone_by_corrosion(corrosion, cfg, stats):
                    logger.info("未能從總覽定位侵蝕 %d 安全海域，結束安全海域循環", corrosion)
                    break
            else:
                # 第 2 輪起優先點擊結算/地圖上的「再次前往」，否則重進總覽
                again = self.nav.find_and_tap(
                    keywords=KW["go_again"],
                    timeout=3.5,
                    label="安全海域再次前往",
                )
                if again is None:
                    if not self._enter_safe_zone_by_corrosion(corrosion, cfg, stats):
                        break
                else:
                    self.device.sleep(1.5)
                    img = self.nav.capture()
                    self._handle_opsi_popups(img, self.vision.ocr.scan(img), cfg, stats)

            ok = self._run_auto_search_until_clear(
                zone_label=f"侵蝕{corrosion}安全海域",
                cfg=cfg,
                stats=stats,
                timeout_sec=360,
                retry_on_boss_wipe=False,
            )
            if ok:
                loops += 1
                logger.info("安全海域已完成第 %d / %d 輪", loops, max_loops)
            else:
                break

        return loops

    def _enter_safe_zone_by_corrosion(
        self,
        corrosion: int,
        cfg: dict[str, Any],
        stats: dict[str, int],
    ) -> bool:
        self.nav.find_and_tap(
            template_name="btn_opsi_overview",
            keywords=KW["opsi_overview"],
            roi=ROI_REGIONS["opsi_bottom_menu"],
            fallback_pos=POS["opsi_overview"],
            timeout=4.5,
            label="開啟作戰總覽找安全海域",
        )
        self.device.sleep(1.8)

        # 尋找指定侵蝕等級文字（如「侵蝕5」「侵蝕 5」或「安全海域」或自訂範本）
        target_kws = (f"侵蝕{corrosion}", f"侵蝕 {corrosion}", "安全海域")
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        zone = self.vision.find_button(
            img,
            template_name=f"opsi_safe_c{corrosion}",
            keywords=target_kws,
            ocr_boxes=boxes,
        )
        if zone is None:
            self.device.tap(*POS["top_back"], label="退出總覽")
            return False

        self.device.tap(zone.cx, zone.cy, label=f"選取侵蝕{corrosion}安全海域")
        self.device.sleep(1.2)
        return self._confirm_enter_zone(cfg, stats)

    # ------------------------------------------------------------------
    # 共用：進圖確認、自律尋敵監控、艦隊休整與離開海域
    # ------------------------------------------------------------------
    def _confirm_enter_zone(self, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        for _ in range(5):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self._handle_opsi_popups(img, boxes, cfg, stats):
                self.device.sleep(1.2)
                if self._ap_exhausted:
                    return False
                continue

            enter_btn = self.vision.ocr.find_first(img, KW["opsi_enter_zone"], boxes=boxes)
            if enter_btn is not None:
                self.device.tap(enter_btn.cx, enter_btn.cy, label="點擊進入海域")
                self.device.sleep(2.5)
                continue

            confirm_btn = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if confirm_btn is not None:
                self.device.tap(confirm_btn.cx, confirm_btn.cy, label="確認進入海域")
                self.device.sleep(2.5)
                continue

            # 若已看到右下角「自律尋敵」表示已進圖成功
            if self.vision.ocr.find_first(img, KW["opsi_auto_search"], roi=ROI_REGIONS["opsi_bottom_right"]) is not None:
                return True
            self.device.sleep(1.2)
        return self.vision.ocr.find_first(
            self.nav.capture(), KW["opsi_auto_search"], roi=ROI_REGIONS["opsi_bottom_right"]
        ) is not None

    def _run_auto_search_until_clear(
        self,
        *,
        zone_label: str,
        cfg: dict[str, Any],
        stats: dict[str, int],
        timeout_sec: int = 420,
        retry_on_boss_wipe: bool = False,
    ) -> bool:
        """啟動右下角『自律尋敵』並低耗能監控至全圖清理完成."""
        logger.info("在【%s】啟動自律尋敵...", zone_label)
        btn = self.nav.find_and_tap(
            template_name="btn_opsi_auto_search",
            keywords=KW["opsi_auto_search"],
            roi=ROI_REGIONS["opsi_bottom_right"],
            fallback_pos=POS["opsi_auto_search"],
            timeout=5.0,
            label=f"{zone_label}自律尋敵",
        )
        if btn is None:
            return False

        self.device.sleep(2.0)
        # 若跳出「開始自律尋敵」確認視窗則確認
        img0 = self.nav.capture()
        conf0 = self.vision.ocr.find_first(img0, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
        if conf0:
            self.device.tap(conf0.cx, conf0.cy, label="確認自律尋敵")

        return self._wait_auto_search_complete(
            timeout_sec=timeout_sec,
            cfg=cfg,
            stats=stats,
            retry_on_boss_wipe=retry_on_boss_wipe,
        )

    def _wait_auto_search_complete(
        self,
        *,
        timeout_sec: int = 420,
        cfg: dict[str, Any] | None = None,
        stats: dict[str, int] | None = None,
        retry_on_boss_wipe: bool = False,
    ) -> bool:
        """輪詢監控自律尋敵進度，自動點掉戰鬥結算/獎勵/TB對話，直到自律結束."""
        deadline = min(self._deadline, time.time() + timeout_sec) if self._deadline else (time.time() + timeout_sec)
        idle_ticks = 0
        re_engage_count = 0

        while time.time() < deadline:
            # 戰鬥與移動期間採低頻率輪詢以極大降低 CPU 佔用
            self.device.sleep(max(2.0, self.nav.low_cpu_sleep_sec))
            img = self.nav.capture()
            if self.vision.is_screen_dark(img):
                continue

            boxes = self.vision.ocr.scan(img)

            # 1. 處理戰鬥結算與大世界彈窗
            if self._handle_opsi_popups(img, boxes, cfg, stats):
                idle_ticks = 0
                if self._ap_exhausted:
                    return False
                continue

            # 2. 戰鬥勝利/失敗結算「確定」
            confirm = self.vision.ocr.find_first(img, KW["confirm"], boxes=boxes)
            if confirm is not None and self.vision.ocr.find_first(img, ("再次前往",), boxes=boxes) is None:
                self.device.tap(confirm.cx, confirm.cy, label="大世界戰鬥/事件確認")
                idle_ticks = 0
                continue

            # 3. 若出現「再次前往」或「自律尋敵已完成」表示本海域已全清！
            if self.vision.ocr.find_first(img, ("再次前往", "自律尋敵已完成", "海域壓制", "已清理"), boxes=boxes) is not None:
                logger.info("偵測到自律尋敵完成提示")
                return True

            # 4. 檢查右下角狀態：仍在自律中則重置計數
            if self.vision.ocr.find_first(img, KW["opsi_auto_stop"], roi=ROI_REGIONS["opsi_bottom_right"]) is not None:
                idle_ticks = 0
                continue

            # 5. 若回到一般地圖 HUD 且自律按鈕重新亮起（未處於自律中），累計觀察 3 輪確認是否真的全清
            if self.vision.ocr.find_first(img, KW["opsi_auto_search"], roi=ROI_REGIONS["opsi_bottom_right"]) is not None:
                idle_ticks += 1
                # 深淵/要塞若主力團滅可能中止自律，允許自動重啟自律（換隊繼續車輪戰）最多 2 次
                if retry_on_boss_wipe and idle_ticks == 2 and re_engage_count < 2:
                    if cfg and cfg.get("auto_repair_at_port", True):
                        self._try_fleet_order_repair()
                    re_engage_count += 1
                    logger.info("深淵/要塞自律暫停，嘗試第 %d 次重新啟動自律尋敵...", re_engage_count)
                    self.device.tap(*POS["opsi_auto_search"], label="重啟自律尋敵")
                    self.device.sleep(2.0)
                    continue
                if idle_ticks >= 3:
                    logger.info("自律尋敵狀態已結束，判定本海域清理完畢")
                    return True
            else:
                # 可能正處於戰鬥畫面內（無地圖 HUD），保持低耗電等待
                idle_ticks = 0

        self.nav.save_debug_screenshot("opsi_auto_search_timeout")
        logger.warning("等待自律尋敵逾時（%d 秒）", timeout_sec)
        return False

    def _try_fleet_order_repair(self) -> None:
        """透過『艦隊指令 -> 艦隊休整』緊急回血（若冷卻就緒）."""
        order = self.nav.find_and_tap(
            keywords=KW["opsi_order"],
            roi=ROI_REGIONS["opsi_bottom_right"],
            timeout=2.5,
            label="艦隊指令",
        )
        if not order:
            return
        self.device.sleep(1.0)
        repair = self.nav.find_and_tap(
            keywords=KW["opsi_repair"],
            timeout=2.5,
            label="艦隊休整",
        )
        if repair:
            self.device.sleep(1.0)
            conf = self.nav.find_and_tap(
                keywords=KW["confirm"],
                roi=ROI_REGIONS["dialog_buttons"],
                timeout=2.0,
                label="確認艦隊休整",
            )
            if conf:
                logger.info("已透過艦隊指令執行艦隊休整")
        self.device.tap(*POS["safe_blank"], label="關閉艦隊指令")

    def _leave_special_zone_if_needed(self) -> None:
        """若仍在隱秘/深淵/要塞特殊海域，檢查是否有離開海域按鈕以便切回總覽."""
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        leave = self.vision.ocr.find_first(img, KW["opsi_leave_zone"], boxes=boxes)
        if leave is not None:
            self.device.tap(leave.cx, leave.cy, label="離開特殊海域")
            self.device.sleep(1.2)
            conf = self.nav.find_and_tap(
                keywords=KW["confirm"],
                roi=ROI_REGIONS["dialog_buttons"],
                timeout=3.0,
                label="確認離開海域",
            )
            if conf:
                self.device.sleep(2.0)
