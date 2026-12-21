"""大型作戰（大世界 Operation Siren）裝備研發素材高效代打模組：
依現代碧藍航線大世界刷裝備研發素材最佳節奏設計：
1. 每個階段自動保證位於大世界地圖 HUD（_ensure_opsi_hud），絕不卡在港口或子彈窗。
2. 儲物艙自動使用「適性樣本 / 戰役資訊記錄儀」，先拉高適性再打高侵蝕海域。
3. 港口補給商店優先掃光裝備研發素材（彩設計圖 / 金紫研發材料 / 金菜 T4 部件 / 行動力箱 / 座標記錄儀 / 指揮喵金箱）並接取/提交情報每日任務。
4. 儲物艙優先清理高收益「隱秘海域」與「深淵海域」（裝備研發素材與金菜大宗來源）。
5. 透過「情報任務『前往』按鈕」與「作戰總覽紅漩渦偵測」雙路定位清理「塞壬要塞」與每日任務海域。
6. 優先啟動官方「計劃作戰 (Strategic Search)」自動連續清圖與貓點打撈裝備研發素材，自動處理結算、異常事件與行動力補箱！
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.opsi")

# 港口商店商品採購優先順序（專攻裝備研發素材、金菜與大世界關鍵資源）
PORT_SHOP_PRIORITY: list[tuple[int, tuple[str, ...]]] = [
    (1000, ("設計圖", "彩", "特裝", "裝備研發", "研發材料", "研發箱")),
    (900, ("行動力", "座標記錄儀", "深淵", "記錄儀")),
    (850, ("T4", "強化部件", "金菜", "改造", "電子元件", "合金", "火藥")),
    (800, ("適性", "樣本", "指揮喵", "喵箱")),
    (700, ("紫", "金", "維修箱")),
]


def score_port_shop_item(item_text: str) -> int:
    """依裝備研發素材攻略為港口商店商品評分（分數 > 0 代表值得購買）."""
    if not item_text or text_matches(item_text, ("已售罄", "售罄", "售完", "已購買", "鑽石")):
        return 0
    for score, kws in PORT_SHOP_PRIORITY:
        if text_matches(item_text, kws):
            return score
    return 0


class OperationSirenTask(BaseTask):
    """大型作戰自動化狀態機（裝備研發素材最佳化版）."""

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

        logger.info("開始執行【大型作戰（裝備研發素材優先模式）】，最長執行時間：%d 分鐘", max_minutes)
        if not self._enter_opsi():
            return TaskResult(self.display_name, False, "無法進入大型作戰介面")

        stats: dict[str, int] = {
            "tuning_used": 0,
            "port_actions": 0,
            "daily_missions": 0,
            "obscure_cleared": 0,
            "abyssal_cleared": 0,
            "stronghold_cleared": 0,
            "strategic_loops": 0,
            "ap_boxes_used": 0,
        }

        # 0. 若目前海域正在自律尋敵/計劃作戰中，先接手等待跑完
        self._clear_current_zone_if_active(cfg, stats)

        # 1. 儲物艙先使用適性樣本（拉高適性避免高侵蝕翻車）
        if cfg.get("auto_use_tuning_items", True) and not self._time_exceeded():
            stats["tuning_used"] = self._use_storage_tuning_items()

        # 2. 港口補給商店搶購裝備研發素材 ＋ 情報每日任務接取/領取/前往
        if cfg.get("port_missions", True) and not self._time_exceeded():
            port_acts, daily_done = self._run_port_missions_and_shop(cfg, stats)
            stats["port_actions"] = port_acts
            stats["daily_missions"] = daily_done

        # 3. 儲物艙清理：隱秘海域（裝備研發素材與金菜重要來源）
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

        # 4. 儲物艙清理：深淵海域（大量金/紫裝備研發素材與彩設計圖）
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

        # 5. 清理：塞壬要塞（透過情報「前往」與總覽紅漩渦雙路定位）
        if cfg.get("clear_stronghold", True) and not self._time_exceeded() and not self._ap_exhausted:
            stats["stronghold_cleared"] = self._clear_strongholds(cfg, stats)

        # 6. 啟動官方「計劃作戰」或安全海域自律循環，自動連續清圖與貓點打撈裝備研發素材！
        if (cfg.get("use_strategic_search", True) or cfg.get("farm_safe_zone", True)) and not self._time_exceeded() and not self._ap_exhausted:
            stats["strategic_loops"] = self._run_strategic_and_safe_farming(cfg, stats)

        self.nav.return_to_main()
        total_actions = sum(stats.values())
        summary = (
            f"大型作戰完成：港口/商店 {stats['port_actions']}、每日任務 {stats['daily_missions']}、"
            f"隱秘 {stats['obscure_cleared']}、深淵 {stats['abyssal_cleared']}、"
            f"要塞 {stats['stronghold_cleared']}、計劃/安全刷圖 {stats['strategic_loops']} 輪"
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
    # 進入大世界與安全回退至大世界 HUD
    # ------------------------------------------------------------------
    def _enter_opsi(self) -> bool:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self._is_in_opsi_hud(img, boxes):
            logger.info("目前已在大型作戰地圖介面")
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
            self.device.tap(*POS["safe_blank"], label="大世界入場過場")
        self.nav.save_debug_screenshot("opsi_enter_failed")
        return False

    def _is_in_opsi_hud(self, img, boxes) -> bool:
        """確認目前處於大世界地圖主 HUD（而非港口子介面/儲物艙/情報/作戰總覽）."""
        markers = 0
        for kw_key in ("opsi_overview", "opsi_storage", "opsi_info", "opsi_auto_search", "opsi_strategic"):
            if self.vision.ocr.find_first(img, KW[kw_key], boxes=boxes) is not None:
                markers += 1
                if markers >= 2:
                    return True
        return False

    def _ensure_opsi_hud(self, max_steps: int = 6) -> bool:
        """確保從港口內部、儲物艙、情報或作戰總覽退回大世界地圖 HUD."""
        for _ in range(max_steps):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self._is_in_opsi_hud(img, boxes):
                return True
            if self._handle_opsi_popups(img, boxes):
                self.device.sleep(0.9)
                continue
            # 誤觸『需要暫時離開大型作戰嗎？』時必須按取消，避免中途跳出大世界
            if self.vision.ocr.find_first(img, ("需要暫時離開大型作戰", "暫時離開大型作戰"), boxes=boxes) is not None:
                cancel = self.vision.ocr.find_first(img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"], boxes=boxes)
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="取消離開大型作戰")
                    self.device.sleep(1.0)
                    continue
            # 若位於 G.M. 系統，點左上「退出G.M.系統」回地圖/總覽
            gm_exit = self.vision.ocr.find_first(img, ("退出G.M.系統", "退出GM系統"), boxes=boxes)
            if gm_exit is not None:
                self.device.tap(gm_exit.cx, gm_exit.cy, label="退出G.M.系統")
                self.device.sleep(1.2)
                continue
            # 優先點擊明確的「退出港口 / 返回 / X」按鈕，避免誤點最左上角離開大世界
            close_x = [
                b for b in boxes
                if b.norm_text in ("x", "×", "✕") and b.cx >= 850 and b.cy <= 220
            ]
            if close_x:
                bx = max(close_x, key=lambda b: b.cx)
                self.device.tap(bx.cx, bx.cy, label="關閉大世界子視窗X")
            elif self.vision.ocr.find_first(img, ("離開港口", "退出港口"), boxes=boxes):
                leave = self.vision.ocr.find_first(img, ("離開港口", "退出港口"), boxes=boxes)
                assert leave is not None
                self.device.tap(leave.cx, leave.cy, label="離開港口回大世界地圖")
            else:
                self.device.tap(*POS["top_back"], label="返回大世界地圖HUD")
            self.device.sleep(1.3)
        return self._is_in_opsi_hud(self.nav.capture(), None)

    def _handle_opsi_popups(
        self,
        img,
        boxes,
        cfg: dict[str, Any] | None = None,
        stats: dict[str, int] | None = None,
    ) -> bool:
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
                logger.info("行動力不足且未開啟自動補箱，結束本次大世界循環")
                self._ap_exhausted = True
                cancel = self.vision.ocr.find_first(img, KW["cancel"], roi=ROI_REGIONS["dialog_buttons"])
                if cancel:
                    self.device.tap(cancel.cx, cancel.cy, label="取消行動力彈窗")
                return True

        # 探索事件/裝置/貓點/TB 確認對話框
        if self.vision.ocr.find_first(
            img,
            ("是否調查", "是否啟動", "啟動裝置", "離開當前海域", "異常海域", "搜救", "繼續探索"),
            boxes=boxes,
        ) is not None:
            conf = self.vision.ocr.find_first(img, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="確認大世界事件")
                return True

        return False

    def _use_ap_box_in_dialog(self) -> bool:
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
            logger.warning("行動力補充視窗未找到可用的行動力箱")
            self.device.tap(*POS["safe_blank"], label="關閉行動力視窗")
            return False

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
        if not self._ensure_opsi_hud():
            return True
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
            logger.info("行動力偏低（%d < %d），點擊頂部行動力條補箱", ap_val, min_needed)
            self.device.tap(*POS["opsi_ap_bar"], label="點擊行動力條")
            self.device.sleep(1.2)
            if self._use_ap_box_in_dialog():
                stats["ap_boxes_used"] += 1
                return True
            self._ap_exhausted = True
            return False
        return True

    def _clear_current_zone_if_active(self, cfg: dict[str, Any], stats: dict[str, int]) -> None:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["opsi_auto_stop"], boxes=boxes) is not None:
            logger.info("偵測到目前海域正在自律尋敵/計劃作戰中，接手等待完成...")
            self._wait_auto_search_complete(timeout_sec=360, cfg=cfg, stats=stats)

    # ------------------------------------------------------------------
    # 1. 儲物艙自動使用「適性樣本 / 戰役資訊記錄儀」
    # ------------------------------------------------------------------
    def _use_storage_tuning_items(self) -> int:
        if not self._ensure_opsi_hud():
            return 0
        logger.info("【大型作戰】檢查儲物艙適性樣本（拉高適性以穩刷高侵蝕素材）...")
        btn = self.nav.find_and_tap(
            template_name="btn_opsi_storage",
            keywords=KW["opsi_storage"],
            roi=ROI_REGIONS["opsi_bottom_menu"],
            fallback_pos=POS["opsi_storage"],
            timeout=4.0,
            label="開啟儲物艙檢查適性樣本",
        )
        if btn is None:
            return 0
        self.device.sleep(1.5)

        used = 0
        for _ in range(4):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            item = self.vision.ocr.find_first(img, KW["opsi_tuning_item"], boxes=boxes)
            if item is None:
                break
            logger.info("使用儲物艙適性/資訊道具：%s", item.text)
            self.device.tap(item.cx, item.cy, label="選取適性樣本")
            self.device.sleep(0.9)
            u = self.nav.find_and_tap(keywords=KW["opsi_use_item"], roi=ROI_REGIONS["center_dialog"], timeout=2.5, label="使用適性樣本")
            if u:
                self.device.sleep(1.1)
                self.device.tap(*POS["safe_blank"], label="關閉使用提示")
                used += 1
            else:
                break

        self._ensure_opsi_hud()
        return used

    # ------------------------------------------------------------------
    # 2. 港口商店掃貨（裝備研發素材優先）＋ 情報每日任務（接取/領取/前往）
    # ------------------------------------------------------------------
    def _run_port_missions_and_shop(self, cfg: dict[str, Any], stats: dict[str, int]) -> tuple[int, int]:
        logger.info("【大型作戰】開始檢查港口補給（裝備研發素材）與情報每日任務...")
        port_actions = 0
        daily_missions_done = 0

        if not self._ensure_opsi_hud():
            return 0, 0

        # Step A: 若目前就在港口海域（右下有『進入港口』），先進港掃貨裝備研發素材與接港口任務
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        enter_port = self.vision.ocr.find_first(img, KW["opsi_enter_port"], boxes=boxes)
        if enter_port is not None:
            logger.info("目前位於港口海域，點擊『進入港口』檢查港口補給商店與任務")
            self.device.tap(enter_port.cx, enter_port.cy, label="進入港口")
            self.device.sleep(1.8)

            # 檢查港口任務（接取/領取）
            port_img = self.nav.capture()
            port_boxes = self.vision.ocr.scan(port_img)
            pm = self.vision.ocr.find_first(port_img, ("任務", "港口任務", "每日任務"), boxes=port_boxes)
            if pm:
                self.device.tap(pm.cx, pm.cy, label="開啟港口任務")
                self.device.sleep(1.3)
                for _ in range(4):
                    m_img = self.nav.capture()
                    m_boxes = self.vision.ocr.scan(m_img)
                    btn = self.vision.ocr.find_first(m_img, ("全部接取", "接取", "領取", "提交"), boxes=m_boxes)
                    if btn is None:
                        break
                    self.device.tap(btn.cx, btn.cy, label=f"港口任務-{btn.text}")
                    self.device.sleep(1.1)
                    self.device.tap(*POS["safe_blank"], label="關閉港口任務彈窗")
                    port_actions += 1
                self.device.tap(*POS["top_back"], label="返回港口主選單")
                self.device.sleep(1.2)

            # 檢查港口補給商店（優先搶購裝備研發素材、彩設計圖、金菜、行動力箱）
            port_img2 = self.nav.capture()
            port_boxes2 = self.vision.ocr.scan(port_img2)
            shop_btn = self.vision.ocr.find_first(port_img2, KW["opsi_port_shop"], boxes=port_boxes2)
            if shop_btn is not None:
                logger.info("開啟港口補給商店，優先採購裝備研發素材與關鍵道具...")
                self.device.tap(shop_btn.cx, shop_btn.cy, label="開啟港口商店")
                self.device.sleep(1.6)
                port_actions += self._buy_port_shop_items()
                self.device.tap(*POS["top_back"], label="關閉港口商店")
                self.device.sleep(1.2)

            # 關鍵修正：必定安全退出港口回到大世界地圖 HUD！
            self._ensure_opsi_hud()

        # Step B: 開啟底部『情報 (802, 659)』領取完成獎勵，並依「前往」解每日任務（賺裝備研發素材）
        for _ in range(3):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._ensure_opsi_hud():
                break
            info_btn = self.nav.find_and_tap(
                template_name="btn_opsi_info",
                keywords=KW["opsi_info"],
                roi=ROI_REGIONS["opsi_bottom_menu"],
                fallback_pos=POS["opsi_info"],
                timeout=4.0,
                label="開啟大世界情報",
            )
            if info_btn is None:
                break
            self.device.sleep(1.5)

            # 先收已完成任務獎勵
            for _ in range(4):
                img = self.nav.capture()
                boxes = self.vision.ocr.scan(img)
                if self._handle_opsi_popups(img, boxes, cfg, stats):
                    continue
                claim = self.vision.ocr.find_first(img, ("領取", "提交", "全部接取", "接取"), boxes=boxes)
                if claim is None:
                    break
                self.device.tap(claim.cx, claim.cy, label=f"情報-{claim.text}")
                self.device.sleep(1.1)
                self.device.tap(*POS["safe_blank"], label="關閉情報獎勵")
                port_actions += 1

            # 若有每日任務帶「前往」按鈕，直接前往自律清完拿研發素材！
            img_go = self.nav.capture()
            boxes_go = self.vision.ocr.scan(img_go)
            go_btn = self.vision.ocr.find_first(img_go, ("前往",), roi=(750, 140, 1250, 640), boxes=None)
            if go_btn is not None:
                logger.info("情報清單發現可執行任務，點擊『前往』自動解任務拿裝備研發素材")
                self.device.tap(go_btn.cx, go_btn.cy, label="情報任務前往")
                self.device.sleep(2.2)
                if self._confirm_enter_zone(cfg, stats):
                    if self._run_auto_search_until_clear(
                        zone_label="情報每日任務海域",
                        cfg=cfg,
                        stats=stats,
                        timeout_sec=360,
                    ):
                        daily_missions_done += 1
                    continue
            self._ensure_opsi_hud()
            break

        return port_actions, daily_missions_done

    def _buy_port_shop_items(self) -> int:
        """共用玩家自訂或系統推薦的 opsi_shop 裝備研發與強化清單採購港口商店物品."""
        from al_bot.game.tasks.opsi_shop import score_opsi_shop_item

        shop_cfg = self.config.get("opsi_shop", {})
        bought = 0
        for _ in range(10):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img, roi=(120, 110, 1220, 650))
            scored: list[tuple[int, Any]] = []
            for b in boxes:
                sc, _ = score_opsi_shop_item(b.text, shop_cfg)
                if sc <= 0:
                    sc = score_port_shop_item(b.text)
                if sc > 0:
                    scored.append((sc, b))
            if not scored:
                break
            scored.sort(key=lambda x: x[0], reverse=True)
            best_sc, best_box = scored[0]
            logger.info("港口商店優先選購（權重=%d）：%s", best_sc, best_box.text)
            self.device.tap(best_box.cx, max(160, best_box.cy - 25), label=f"選購港口-{best_box.text}")
            self.device.sleep(1.0)
            buy_btn = self.nav.find_and_tap(
                keywords=KW["opsi_buy"],
                roi=ROI_REGIONS["center_dialog"],
                timeout=2.5,
                label="購買港口裝備研發物資",
            )
            if buy_btn:
                self.device.sleep(1.0)
                self.device.tap(*POS["safe_blank"], label="關閉購買獲得提示")
                bought += 1
            else:
                self.device.tap(*POS["safe_blank"], label="關閉港口商品視窗")
                break
        return bought

    # ------------------------------------------------------------------
    # 3 & 4. 清理隱秘海域 / 深淵海域（透過儲物艙使用座標記錄儀）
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
        logger.info("【大型作戰】開始檢查儲物艙『%s』座標記錄儀...", zone_label)
        cleared = 0

        for idx in range(max_zones):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._ensure_opsi_hud():
                break

            min_ap = 60 if is_boss_zone else 40
            if not self._ensure_ap(min_ap, cfg, stats):
                break

            storage_btn = self.nav.find_and_tap(
                template_name="btn_opsi_storage",
                keywords=KW["opsi_storage"],
                roi=ROI_REGIONS["opsi_bottom_menu"],
                fallback_pos=POS["opsi_storage"],
                timeout=4.5,
                label="開啟大世界儲物艙",
            )
            if storage_btn is None:
                break
            self.device.sleep(1.6)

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
                logger.info("儲物艙中沒有剩餘的『%s』座標道具", zone_label)
                self._ensure_opsi_hud()
                break

            logger.info("找到『%s』道具（第 %d 個），點擊使用並前往海域", zone_label, idx + 1)
            self.device.tap(found_item.cx, found_item.cy, label=f"選取{zone_label}道具")
            self.device.sleep(1.0)

            used = self.nav.find_and_tap(
                keywords=KW["opsi_use_item"],
                roi=ROI_REGIONS["center_dialog"],
                timeout=3.5,
                label=f"使用{zone_label}座標",
            )
            if used is None:
                self._ensure_opsi_hud()
                break
            self.device.sleep(1.6)

            if not self._confirm_enter_zone(cfg, stats):
                logger.warning("無法進入 %s，返回地圖重試", zone_label)
                self._ensure_opsi_hud()
                continue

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
            self._leave_special_zone_if_needed()

        return cleared

    # ------------------------------------------------------------------
    # 5. 清理塞壬要塞（作戰總覽紅漩渦偵測 + 範本/文字雙重定位）
    # ------------------------------------------------------------------
    def _clear_strongholds(self, cfg: dict[str, Any], stats: dict[str, int]) -> int:
        logger.info("【大型作戰】開始搜尋並清理『塞壬要塞』...")
        cleared = 0
        for idx in range(3):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._ensure_opsi_hud():
                break
            if not self._ensure_ap(200, cfg, stats):
                logger.info("行動力不足 200，略過塞壬要塞")
                break

            self.nav.find_and_tap(
                template_name="btn_opsi_overview",
                keywords=KW["opsi_overview"],
                roi=ROI_REGIONS["opsi_bottom_menu"],
                fallback_pos=POS["opsi_overview"],
                timeout=4.5,
                label="開啟作戰總覽找塞壬要塞",
            )
            self.device.sleep(2.0)

            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            stronghold = self.vision.find_button(
                img,
                template_name="opsi_stronghold",
                keywords=KW["opsi_stronghold"],
                ocr_boxes=boxes,
            )
            target_pt = (stronghold.cx, stronghold.cy) if stronghold else self._find_red_vortex_on_overview(img)

            if target_pt is None:
                logger.info("海域總覽上目前沒有偵測到『塞壬要塞』")
                self._ensure_opsi_hud()
                break

            logger.info("定位到塞壬要塞（第 %d 座，座標 %s），準備進入清圖", idx + 1, target_pt)
            self.device.tap(target_pt[0], target_pt[1], label="選擇塞壬要塞")
            self.device.sleep(1.3)

            if not self._confirm_enter_zone(cfg, stats):
                self._ensure_opsi_hud()
                break

            ok = self._run_auto_search_until_clear(
                zone_label="塞壬要塞",
                cfg=cfg,
                stats=stats,
                timeout_sec=900,
                retry_on_boss_wipe=True,
            )
            if ok:
                cleared += 1
                logger.info("塞壬要塞第 %d 座清理完成！", cleared)
            self._leave_special_zone_if_needed()

        return cleared

    def _find_red_vortex_on_overview(self, img: np.ndarray) -> tuple[int, int] | None:
        """在作戰總覽地圖區域內透過 HSV 深紅色高飽和群集偵測塞壬要塞紅漩渦標記."""
        crop = img[90:610, 120:1140]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 170, 140]), np.array([8, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([172, 170, 140]), np.array([180, 255, 255]))
        mask = cv2.morphologyEx(m1 | m2, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_area = 0.0
        best_pt: tuple[int, int] | None = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # 塞壬要塞紅漩渦面積通常介於 400~8000 px（排除細小紅點與大面積邊框）
            if 450 <= area <= 8000 and area > best_area:
                x, y, w, h = cv2.boundingRect(cnt)
                best_area = area
                best_pt = (x + w // 2 + 120, y + h // 2 + 90)
        return best_pt

    # ------------------------------------------------------------------
    # 6. 核心刷裝備研發素材引擎：官方「計劃作戰 (Strategic Search)」＋ 安全海域自動連刷
    # ------------------------------------------------------------------
    def _run_strategic_and_safe_farming(self, cfg: dict[str, Any], stats: dict[str, int]) -> int:
        corrosion = max(1, min(6, int(cfg.get("safe_zone_corrosion", 5))))
        max_loops = max(1, int(cfg.get("safe_zone_max_loops", 10)))
        use_strategic = bool(cfg.get("use_strategic_search", True))

        if not self._ensure_opsi_hud():
            return 0
        if not self._ensure_ap(40, cfg, stats):
            return 0

        # 優先使用官方「計劃作戰 (1229, 595)」：會自動在全地圖連續清未壓制海域、刷安全海域與貓點打撈研發素材！
        if use_strategic:
            logger.info("【大型作戰】啟動官方『計劃作戰』自動連續清圖與打撈裝備研發素材...")
            if self._start_strategic_search(cfg, stats):
                ok = self._wait_auto_search_complete(
                    timeout_sec=min(1800, max(180, int(self._deadline - time.time()))),
                    cfg=cfg,
                    stats=stats,
                    retry_on_boss_wipe=False,
                )
                return max(1, max_loops) if ok else 1

        # 備案：若計劃作戰未解鎖（新手主線未通），從作戰總覽點選海域並啟動自律尋敵
        logger.info("【大型作戰】改由作戰總覽進入海域自律循環（目標侵蝕 %d，最多 %d 輪）...", corrosion, max_loops)
        loops = 0
        for loop_idx in range(max_loops):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._ensure_ap(40, cfg, stats):
                break
            if loop_idx > 0:
                again = self.nav.find_and_tap(keywords=KW["go_again"], timeout=3.0, label="安全海域再次前往")
                if again is not None:
                    self.device.sleep(1.5)
                    if self._run_auto_search_until_clear(
                        zone_label=f"侵蝕{corrosion}安全海域",
                        cfg=cfg,
                        stats=stats,
                        timeout_sec=360,
                    ):
                        loops += 1
                        continue
                    break
            if not self._enter_any_farmable_zone(corrosion, cfg, stats):
                break
            if self._run_auto_search_until_clear(
                zone_label=f"侵蝕{corrosion}海域",
                cfg=cfg,
                stats=stats,
                timeout_sec=360,
            ):
                loops += 1
            else:
                break
        return loops

    def _start_strategic_search(self, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """點擊右側『計劃作戰 (1229, 595)』並確認啟動官方連續自律清圖."""
        btn = self.nav.find_and_tap(
            template_name="btn_opsi_strategic",
            keywords=KW["opsi_strategic"],
            roi=ROI_REGIONS["opsi_bottom_right"],
            fallback_pos=POS["opsi_strategic"],
            timeout=4.0,
            label="開啟計劃作戰面板",
        )
        if btn is None:
            return False
        self.device.sleep(1.5)

        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self._handle_opsi_popups(img, boxes, cfg, stats):
            self.device.sleep(1.0)
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)

        # 點擊計劃作戰面板中的「開始作戰 / 確認 / 確定」啟動
        start = self.vision.ocr.find_first(img, ("開始作戰", "開始", "確定", "確認"), boxes=boxes)
        if start is None:
            logger.info("計劃作戰面板未顯示『開始作戰』（可能尚未通關大世界主線解鎖），改走總覽海域自律")
            self._ensure_opsi_hud()
            return False

        self.device.tap(start.cx, start.cy, label="啟動計劃作戰")
        self.device.sleep(2.0)

        # 處理可能跳出的二次確認或行動力補箱彈窗
        img2 = self.nav.capture()
        boxes2 = self.vision.ocr.scan(img2)
        self._handle_opsi_popups(img2, boxes2, cfg, stats)
        conf = self.vision.ocr.find_first(img2, KW["confirm"], roi=ROI_REGIONS["dialog_buttons"])
        if conf:
            self.device.tap(conf.cx, conf.cy, label="確認計劃作戰")
            self.device.sleep(1.5)
        return True

    def _enter_any_farmable_zone(
        self,
        corrosion: int,
        cfg: dict[str, Any],
        stats: dict[str, int],
    ) -> bool:
        """從作戰總覽尋找對應侵蝕等級海域（若找不到精準侵蝕等級，自動挑選任意可進入海域）."""
        if not self._ensure_opsi_hud():
            return False
        self.nav.find_and_tap(
            template_name="btn_opsi_overview",
            keywords=KW["opsi_overview"],
            roi=ROI_REGIONS["opsi_bottom_menu"],
            fallback_pos=POS["opsi_overview"],
            timeout=4.5,
            label="開啟作戰總覽選海域",
        )
        self.device.sleep(2.0)

        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        # 1. 優先找自訂範本或含目標侵蝕數值的節點
        target_kws = (f"侵蝕{corrosion}", f"侵蝕 {corrosion}", "安全海域", "可探索", "未壓制")
        zone = self.vision.find_button(
            img,
            template_name=f"opsi_safe_c{corrosion}",
            keywords=target_kws,
            ocr_boxes=boxes,
        )
        if zone is not None:
            self.device.tap(zone.cx, zone.cy, label=f"選取海域-{zone.name}")
            self.device.sleep(1.2)
            return self._confirm_enter_zone(cfg, stats)

        # 2. 在總覽地圖中間區域嘗試點擊常見侵蝕節點（先點海域點看右側卡片是否出現「進入海域」）
        probe_points = [(520, 290), (740, 320), (430, 410), (680, 440), (860, 260)]
        for px, py in probe_points:
            self.device.tap(px, py, label="探測總覽海域節點")
            self.device.sleep(1.1)
            chk = self.nav.capture()
            if self.vision.ocr.find_first(chk, KW["opsi_enter_zone"]) is not None:
                if self._confirm_enter_zone(cfg, stats):
                    return True

        self._ensure_opsi_hud()
        return False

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
        deadline = min(self._deadline, time.time() + timeout_sec) if self._deadline else (time.time() + timeout_sec)
        idle_ticks = 0
        re_engage_count = 0

        while time.time() < deadline:
            self.device.sleep(max(2.0, self.nav.low_cpu_sleep_sec))
            img = self.nav.capture()
            if self.vision.is_screen_dark(img):
                continue

            boxes = self.vision.ocr.scan(img)

            if self._handle_opsi_popups(img, boxes, cfg, stats):
                idle_ticks = 0
                if self._ap_exhausted:
                    return False
                continue

            confirm = self.vision.ocr.find_first(img, KW["confirm"], boxes=boxes)
            if confirm is not None and self.vision.ocr.find_first(img, ("再次前往",), boxes=boxes) is None:
                self.device.tap(confirm.cx, confirm.cy, label="大世界戰鬥/事件確認")
                idle_ticks = 0
                continue

            if self.vision.ocr.find_first(
                img,
                ("再次前往", "自律尋敵已完成", "計劃作戰已完成", "計畫作戰已完成", "海域壓制", "已清理"),
                boxes=boxes,
            ) is not None:
                logger.info("偵測到大世界自律/計劃作戰完成提示")
                return True

            if self.vision.ocr.find_first(img, KW["opsi_auto_stop"], roi=ROI_REGIONS["opsi_bottom_right"]) is not None:
                idle_ticks = 0
                continue

            if self.vision.ocr.find_first(img, KW["opsi_auto_search"], roi=ROI_REGIONS["opsi_bottom_right"]) is not None:
                idle_ticks += 1
                if retry_on_boss_wipe and idle_ticks == 2 and re_engage_count < 2:
                    if cfg and cfg.get("auto_repair_at_port", True):
                        self._try_fleet_order_repair()
                    re_engage_count += 1
                    logger.info("深淵/要塞自律暫停，嘗試第 %d 次重新啟動自律尋敵...", re_engage_count)
                    self.device.tap(*POS["opsi_auto_search"], label="重啟自律尋敵")
                    self.device.sleep(2.0)
                    continue
                if idle_ticks >= 3:
                    logger.info("自律狀態已結束，判定本輪清理完畢")
                    return True
            else:
                idle_ticks = 0

        self.nav.save_debug_screenshot("opsi_auto_search_timeout")
        logger.warning("等待自律尋敵/計劃作戰逾時（%d 秒）", timeout_sec)
        return False

    def _try_fleet_order_repair(self) -> None:
        order = self.nav.find_and_tap(
            keywords=KW["opsi_order"],
            roi=ROI_REGIONS["opsi_right_menu"],
            fallback_pos=POS["opsi_order"],
            timeout=2.5,
            label="艦隊指令",
        )
        if not order:
            return
        self.device.sleep(1.0)
        repair = self.nav.find_and_tap(keywords=KW["opsi_repair"], timeout=2.5, label="艦隊休整")
        if repair:
            self.device.sleep(1.0)
            conf = self.nav.find_and_tap(
                keywords=KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], timeout=2.0, label="確認艦隊休整"
            )
            if conf:
                logger.info("已透過艦隊指令執行艦隊休整")
        self.device.tap(*POS["safe_blank"], label="關閉艦隊指令")

    def _leave_special_zone_if_needed(self) -> None:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        leave = self.vision.ocr.find_first(img, KW["opsi_leave_zone"], boxes=boxes)
        if leave is not None:
            self.device.tap(leave.cx, leave.cy, label="離開特殊海域")
            self.device.sleep(1.2)
            conf = self.nav.find_and_tap(
                keywords=KW["confirm"], roi=ROI_REGIONS["dialog_buttons"], timeout=3.0, label="確認離開海域"
            )
            if conf:
                self.device.sleep(2.0)
        self._ensure_opsi_hud()
