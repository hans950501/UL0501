"""大世界四港自動掃貨模組（裝備研發優先）：
- 紫色「特別兌換憑證」四港共用：先看完四個港的貨，再依玩家的優先順序決定怎麼花，不會先逛到的先花掉
- 紫幣不夠買研發品時，先用多餘的黃幣（作戰補給憑證）在利物浦換特別兌換憑證
- 只買標價是這兩種大世界貨幣的商品；每個確認視窗都做鑽石檢查
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

import cv2
import numpy as np

from al_bot.config import DEFAULT_OPSI_SHOP_ORDER, OPSI_SHOP_RECOMMENDED_ENABLED
from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger, find_confirm_button
from al_bot.game.screen import Screen
from al_bot.game.tasks.base import BaseTask, TaskResult
from al_bot.logger import get_logger
from al_bot.vision.text_norm import text_matches

logger = get_logger("task.opsi_shop")

# 大世界四大藍色港口名稱與作戰總覽上的區域關鍵字
FOUR_BLUE_PORTS: list[str] = ["紐約港", "利物浦", "直布羅陀", "聖彼得堡"]

# 港口商店（PORT STORE）左側四港切換分頁實測座標（1280x720）
PORT_STORE_TABS: list[tuple[str, str, tuple[int, int]]] = [
    ("紐約港", "紐約", (158, 305)),
    ("利物浦", "利物浦", (158, 389)),
    ("直布羅陀", "直布羅陀", (160, 472)),
    ("聖彼得堡", "聖彼得堡", (158, 556)),
]
OPSI_PORT_SUPPLY_BTN = (915, 660)

# 品名明確、不必靠 T4／顏色等線索就能判斷的商品（依序比對，先中先贏）
_DIRECT_NAMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("meta_crystal", ("META",)),
    ("special_token", ("特別兌換憑證",)),
    ("regular_plan", ("常規實驗計",)),
    ("top_secret_plan", ("實驗計劃", "實驗計畫")),
    ("breakthrough_parts", ("突破部",)),
    ("t4_general", ("未知裝備部",)),
)

# 舊設定檔沒有的新項目：沿用它以前被歸到的類別，升級後行為不變
_LEGACY_PARENT: dict[str, str] = {
    "top_secret_plan": "gear_lab_gold_mat",
    "regular_plan": "gear_lab_gold_mat",
    "research_crate": "gear_lab_gold_mat",
    "research_crate_low": "gear_lab_gold_mat",
    "breakthrough_parts": "t3_parts",
}

# 各商品 ID 對應繁中服 OCR 精準匹配規則（群組內為 AND，tuple 內為 OR）
OPSI_SHOP_PATTERNS: dict[str, tuple[tuple[str, ...], ...]] = {
    "ur_design_plan": (("彩", "特種", "UR", "海上傳奇"), ("設計圖", "圖紙", "藍圖")),
    "ssr_design_plan": (("設計圖", "裝備設計圖", "研發設計圖", "研發圖紙", "藍圖"),),
    "t4_general": (("通用",), ("T4", "金")),
    "t4_main_gun": (("主砲", "主炮", "艦砲", "艦炮"), ("T4", "金")),
    "t4_torpedo": (("魚雷",), ("T4", "金")),
    "t4_aa_gun": (("防空",), ("T4", "金")),
    "t4_aircraft": (("艦載機", "艦載", "航空"), ("T4", "金")),
    "t3_parts": (("強化部件", "部件"), ("T3", "紫")),
    "gear_lab_gold_mat": (
        (
            "軍用電子",
            "超導",
            "實驗合金",
            "高能",
            "耐壓",
            "精密",
            "研發材料",
            "裝備研發",
            "特種合金",
            "高級電子",
            "火控",
            "金屬",
            "超空泡",
            "機械臂",
            "陶瓷鋁合",
            "熱強鋼",
        ),
    ),
    "gear_lab_purple_mat": (("電子元件", "合金", "火藥", "鋼", "研發箱", "素材", "材料"),),
    "abyssal_logger": (("深淵", "塞壬座標"),),
    "obscure_logger": (("隱秘", "座標記錄", "記錄儀"),),
    "ap_box": (("行動力", "能源補給箱", "作戰補給箱"),),
    "tuning_sample": (("適性", "樣本", "效能樣本", "資訊記錄儀", "信息記錄儀"),),
    "ssr_cat_box": (("指揮喵", "喵箱"),),
    "meta_crystal": (("META", "結晶", "餘燼", "信標"),),
    "repair_kit": (("維修箱", "修理箱"),),
    "coin_clear_all": (("箱", "部件", "材料", "樣本", "幣", "圖"),),
}


def is_opsi_item_sold_out(item_text: str) -> bool:
    """判定藍港商店商品是否已售罄（含『已售罄』與『可兌換次數 0/N』）."""
    if not item_text:
        return True
    if text_matches(item_text, ("已售罄", "售罄", "售完", "已購買", "鑽石", "儲值")):
        return True
    return re.search(r"(?:^|\D)0\s*/\s*[1-9]", item_text) is not None


def classify_opsi_shop_item(item_text: str, price: int | None = None) -> str | None:
    """將港口商店卡片文字對應至標準掃貨項目 ID（清單上的品名會被截斷，圖紙與物資箱要靠標價分等級）."""
    if is_opsi_item_sold_out(item_text):
        return None
    for item_id, names in _DIRECT_NAMES:
        if text_matches(item_text, names):
            return item_id
    if text_matches(item_text, ("研發物資",)):
        is_gold = "T3" in item_text.upper() or (price is not None and price >= 20)
        return "research_crate" if is_gold else "research_crate_low"
    if price is not None and price >= 300 and text_matches(item_text, ("研發圖紙",)):
        return "ur_design_plan"
    # 依精準度高到低依序判斷（先彩設計圖 / 細分 T4 部位，再一般設計圖 / 研發材料）
    ordered_ids = [
        "ur_design_plan",
        "t4_general",
        "t4_aircraft",
        "t4_main_gun",
        "t4_torpedo",
        "t4_aa_gun",
        "abyssal_logger",
        "obscure_logger",
        "ap_box",
        "tuning_sample",
        "ssr_cat_box",
        "ssr_design_plan",
        "gear_lab_gold_mat",  # 要在 META 結晶之前：「結晶化熱強鋼」是金色研發素材
        "meta_crystal",
        "repair_kit",
        "t3_parts",
        "gear_lab_purple_mat",
        "coin_clear_all",
    ]
    for item_id in ordered_ids:
        groups = OPSI_SHOP_PATTERNS[item_id]
        if all(text_matches(item_text, grp) for grp in groups):
            return item_id
    return None


def score_opsi_shop_item(
    item_text: str, shop_cfg: dict[str, Any], price: int | None = None
) -> tuple[int, str]:
    """
    依玩家自訂（或系統推薦）的掃貨清單計算商品分數。
    回傳 (score, matched_id_or_custom)：score > 0 代表應該購買，分數越高越優先！
    """
    if is_opsi_item_sold_out(item_text):
        return 0, ""

    # 1. 玩家額外手填的自訂關鍵字最優先
    custom_kws = [str(k).strip() for k in (shop_cfg.get("custom_buy_keywords") or []) if str(k).strip()]
    if custom_kws and text_matches(item_text, custom_kws):
        return 12000, "custom_keyword"

    # 2. 標準裝備研發與強化掃貨清單（依 priority_order 順序 + enabled_items 勾選）
    order: list[str] = list(shop_cfg.get("priority_order") or DEFAULT_OPSI_SHOP_ORDER)
    enabled_set: set[str] = set(shop_cfg.get("enabled_items") if shop_cfg.get("enabled_items") is not None else OPSI_SHOP_RECOMMENDED_ENABLED)

    item_id = classify_opsi_shop_item(item_text, price)
    listed = _LEGACY_PARENT.get(item_id, item_id) if item_id not in order else item_id
    if item_id is None or listed not in enabled_set:
        return 0, ""

    rank = order.index(listed) if listed in order else len(order)
    return 10000 - rank * 200, item_id


def days_to_reset(today: date | None = None) -> int:
    """離大世界每月重置還有幾天（含今天，最後一天是 1）."""
    today = today or date.today()
    return calendar.monthrange(today.year, today.month)[1] - today.day + 1


def wants_ap_boxes(shop_cfg: dict[str, Any]) -> bool:
    """玩家的掃貨清單有沒有勾能源補給箱."""
    return bool(shop_cfg.get("enabled", True)) and score_opsi_shop_item("能源補給箱", shop_cfg, 1000)[1] == "ap_box"


def is_poor_logger(item_id: str, price: int | None, opsi_cfg: dict[str, Any]) -> bool:
    """
    不划算的座標記錄儀：最低級的海域記錄儀（1000 黃幣，獎勵太少），以及艦隊設定不打的深淵。
    塞壬記錄儀的標價：侵蝕 4 是 36000、5 是 60000、6 是 100000 黃幣。
    """
    if item_id == "obscure_logger":
        return not opsi_cfg.get("clear_obscure_zones", True) or (price is not None and price <= 1000)
    if item_id == "abyssal_logger":
        level = 4 if price is None or price < 60000 else 5 if price < 100000 else 6
        return not opsi_cfg.get("clear_abyssal_zones", False) or level > int(opsi_cfg.get("abyssal_max_corrosion", 4))
    return False


@dataclass
class StoreCard:
    """港口商店清單上的一格商品."""

    name: str
    price: int | None
    left: int | None  # 還能兌換幾次
    currency: str  # "token"（紫，特別兌換憑證）/ "coin"（黃，作戰補給憑證）/ ""（認不出來，不買）
    cx: int
    cy: int  # 品名的中心
    locked: bool = False
    tab: int = 0
    page: int = 0


def is_covered(card: StoreCard) -> bool:
    """右下角的「批量購買」按鈕會蓋住最下排右邊兩格的標價與次數，讀到的不能信."""
    return card.cx >= 880 and card.cy >= 575


def same_store_page(a: list[StoreCard], b: list[StoreCard]) -> bool:
    """捲動前後是不是同一個畫面（已到底）。品名結尾的「..」每次辨識會不一樣，只比前面幾個字."""
    return len(a) == len(b) and all(
        x.name[:4] == y.name[:4] and x.left == y.left and x.cx == y.cx and abs(x.cy - y.cy) <= 4 for x, y in zip(a, b)
    )


def find_max_button(boxes: list[Any]) -> Any | None:
    """購買視窗「兌換數量」右邊的 MAX 鍵."""
    return next((b for b in boxes if b.norm_text == "max" and 740 <= b.cx <= 860 and 300 <= b.cy <= 360), None)


def read_currency_icon(img: np.ndarray, x: int, y: int) -> str:
    """看標價左邊的圖示顏色：紫色六角＝特別兌換憑證，橘色圓幣＝作戰補給憑證，其他一律不認."""
    crop = img[max(0, y - 14):y + 14, max(0, x - 14):x + 14]
    if crop.size == 0:
        return ""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    vivid = hsv[(hsv[:, 1] > 70) & (hsv[:, 2] > 70)]
    if len(vivid) < 100:
        return ""
    hue = vivid[:, 0]
    if ((hue >= 125) & (hue <= 157)).mean() >= 0.7:
        return "token"
    if ((hue <= 20) | (hue >= 178)).mean() >= 0.6:
        return "coin"
    return ""


def read_store_cards(img: np.ndarray, boxes: list[Any]) -> list[StoreCard]:
    """把 PORT STORE 畫面整理成一格一格的商品（品名、標價、貨幣、剩餘次數、是否未解鎖）."""
    cards: list[StoreCard] = []
    for b in boxes:
        col = round((b.cx - 418) / 160)
        if not 0 <= col <= 4 or abs(b.cx - 418 - 160 * col) > 48 or not 200 <= b.cy <= 660:
            continue
        if text_matches(b.text, ("可兌換次數", "未解鎖", "安全海域")) or not re.search(r"[^\W\d_]{2,}", b.text):
            continue
        same_col = [x for x in boxes if abs(x.cx - b.cx) <= 85 and round((x.cx - 418) / 160) == col]
        price = next(
            # 0 開頭的不是標價（實機把 50 讀成 05，結果當成 5 一直買不成），留給放大重讀
            (int(x.text) for x in same_col if 22 <= x.cy - b.cy <= 46 and re.fullmatch(r"0|[1-9]\d{0,5}", x.text.strip())), None
        )
        below = [x.text for x in same_col if 50 <= x.cy - b.cy <= 78]
        stock = next((m for m in (re.search(r"(\d+)\s*/\s*\d+", s) for s in below) if m), None)
        if price is None and not below:
            continue  # 不是品名（圖示上的字、標題），或整格還沒捲進畫面
        cards.append(StoreCard(
            name=b.text.strip(),
            price=price,
            left=int(stock.group(1)) if stock else None,
            currency=read_currency_icon(img, 386 + 160 * col, b.cy + 34),
            cx=418 + 160 * col,
            cy=b.cy,
            locked=any(20 <= b.cy - x.cy <= 80 and text_matches(x.text, ("未解鎖",)) for x in same_col),
        ))
    return cards


def coin_reserve(cards: list[StoreCard], shop_cfg: dict[str, Any]) -> int:
    """
    要替「下一層還沒解鎖的特別兌換憑證」預留多少黃幣。再壓制幾個海域就能換，
    先把黃幣花在昂貴的座標記錄儀上，到時就換不到買研發品的憑證。
    """
    locked = [
        c for c in cards
        if c.locked and c.left and score_opsi_shop_item(c.name, shop_cfg, c.price)[1] == "special_token"
    ]
    if not locked:
        return 0
    first = min(locked, key=lambda c: (c.page, c.cy))
    return (first.price or 100) * (first.left or 0)


def spendable(
    card: StoreCard, item_id: str, balance: dict[str, int | None], reserve: int, keep: int = 0
) -> int | None:
    """
    這格商品目前可以動用的貨幣。reserve 是替下一層憑證預留的（補給箱能幫忙壓制海域，不受限），
    keep 是玩家設定一定要留下的黃幣，買什麼都不能動到。
    """
    have = balance.get(card.currency)
    if have is None or card.currency != "coin":
        return have
    return max(0, have - (keep if item_id in ("special_token", "ap_box") else max(keep, reserve)))


def coin_keep(shop_cfg: dict[str, Any]) -> int:
    return max(0, int(shop_cfg.get("coin_min_reserve", 0) or 0))


def bought_quantity(shown: int, before: int | None, after: int | None, price: int | None) -> int:
    """實際買到幾個：能從餘額差額整除算出來就以它為準（視窗裡的數量偶爾讀不到，會被當成 1）."""
    if before is not None and after is not None and price and before > after and (before - after) % price == 0:
        return (before - after) // price
    return shown


def pick_next_purchase(
    cards: list[StoreCard],
    shop_cfg: dict[str, Any],
    balance: dict[str, int | None],
    opsi_cfg: dict[str, Any] | None = None,
) -> tuple[StoreCard, str] | None:
    """
    從四個港的所有商品挑下一個要買的：照玩家的優先順序，同類先買貴的（品質高）。
    黃幣先買能源補給箱（多壓制海域才能解鎖更多研發品），其次才換特別兌換憑證；月底最後一天買箱子來不及用，不買。
    """
    reserve = coin_reserve(cards, shop_cfg)

    def affordable(card: StoreCard, item_id: str) -> bool:
        have = spendable(card, item_id, balance, reserve, coin_keep(shop_cfg))
        return have is None or have >= (card.price or 1)

    wanted: list[tuple[int, StoreCard, str]] = []
    exchange: StoreCard | None = None
    for card in cards:
        if card.locked or card.left == 0 or not card.currency:
            continue
        score, item_id = score_opsi_shop_item(card.name, shop_cfg, card.price)
        if score <= 0 or (opsi_cfg is not None and is_poor_logger(item_id, card.price, opsi_cfg)):
            continue
        if item_id == "special_token":
            if card.currency == "coin" and affordable(card, item_id) and exchange is None:
                exchange = card
            continue
        wanted.append((score, card, item_id))

    tokens = balance.get("token")
    need = sum((c.price or 1) * (c.left or 1) for _, c, _ in wanted if c.currency == "token")
    if shop_cfg.get("ap_box_first", True) and days_to_reset() > 1:
        boxes = [c for _, c, i in wanted if i == "ap_box" and c.currency == "coin" and affordable(c, i)]
        if boxes:
            return min(boxes, key=lambda c: c.price or 0), "ap_box"
    if exchange is not None and tokens is not None and need > tokens:
        return exchange, "special_token"
    wanted = [w for w in wanted if affordable(w[1], w[2])]
    if not wanted:
        return None
    _, card, item_id = max(wanted, key=lambda w: (w[0], w[1].price or 0, -w[1].tab, -w[1].cy, -w[1].cx))
    return card, item_id


ARCHIVE_LOGGER_PRICE = 800
VOUCHER_ROI = (1120, 120, 1264, 160)


def is_voucher_shop(boxes: list[Any]) -> bool:
    """是否為大世界「特別兌換」（兌換券商店）頁."""
    return any(b.cx <= 330 and b.cy <= 50 and text_matches(b.text, ("特別兌換",)) for b in boxes)


def find_archive_loggers(boxes: list[Any]) -> list[tuple[int, int]]:
    """「特別兌換」頁上還沒買過、標價 800 兌換券的「檔案座標記錄儀」位置（由左上到右下）."""
    found = []
    for b in boxes:
        if b.cy < 200 or not text_matches(b.text, ("檔案座標",)):
            continue
        near = [o for o in boxes if abs(o.cx - b.cx) <= 80 and 20 <= o.cy - b.cy <= 80]
        price = any(o.text.strip() == str(ARCHIVE_LOGGER_PRICE) for o in near)
        available = any(re.search(r"1\s*/\s*1$", o.text.strip()) for o in near)
        if price and available:
            found.append((b.cx, b.cy))
    return sorted(found, key=lambda p: (round(p[1] / 60), p[0]))


CAMPAIGN_LOGGER_OIL = 5000


def find_campaign_logger(boxes: list[Any]) -> tuple[int, int] | None:
    """「特別兌換」頁上還能換、標價 5000 石油的「戰役訊息記錄儀」（解除整個月的海域移動限制）；換過了就沒有."""
    for b in boxes:
        if b.cy < 200 or not text_matches(b.text, ("戰役訊息",)):
            continue
        near = [o.text.strip() for o in boxes if abs(o.cx - b.cx) <= 80 and 20 <= o.cy - b.cy <= 80]
        if str(CAMPAIGN_LOGGER_OIL) in near and any(re.search(r"1\s*/\s*1$", t) for t in near):
            return b.cx, b.cy
    return None


class OpsiShopTask(BaseTask):
    """大世界四港自動掃貨（專攻裝備強化 +13 金菜與裝備研發素材）."""

    task_id = "opsi_shop"
    display_name = "大世界裝備研發掃貨"

    def __init__(self, nav, config: dict[str, Any]) -> None:
        super().__init__(nav, config)
        # 進出大世界、開頁面、前往海域都共用大型作戰任務的流程（延後匯入避免循環）
        from al_bot.game.tasks.opsi import OperationSirenTask

        self._opsi = OperationSirenTask(nav, config)
        self._all_tabs_done = False
        self.purchases: dict[str, int] = {}  # 品名 → 買到的數量

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("opsi_shop", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過大世界掃貨")

        enabled_items = cfg.get("enabled_items")
        custom_kws = cfg.get("custom_buy_keywords") or []
        if enabled_items is not None and len(enabled_items) == 0 and len(custom_kws) == 0:
            return TaskResult(self.display_name, True, "未勾選任何掃貨項目，略過大世界掃貨")

        logger.info(
            "開始執行【大世界裝備研發掃貨】（已啟用 %d 類裝備強化/研發項目，四港巡航=%s）",
            len(enabled_items) if enabled_items is not None else len(OPSI_SHOP_RECOMMENDED_ENABLED),
            bool(cfg.get("visit_all_four_ports", True)),
        )

        if not self._enter_opsi():
            return TaskResult(self.display_name, False, "無法進入大型作戰介面")

        self._all_tabs_done = False
        max_per_port = max(1, int(cfg.get("max_purchases_per_port", 16)))
        visit_all = bool(cfg.get("visit_all_four_ports", True))

        total_bought = 0
        ports_visited: list[str] = []

        # 1. 若目前已經在某個藍港海域（右下有『進入港口』），直接先掃這個港口
        cur_port = self._detect_current_port_name()
        if cur_port:
            bought = self._shop_at_current_port(cur_port, cfg, max_per_port)
            total_bought += bought
            ports_visited.append(cur_port)

        # 2. 若開啟四港巡航，透過『作戰總覽』依序前往其餘藍港掃光裝備研發素材
        if visit_all:
            for port_name in FOUR_BLUE_PORTS:
                # 任一港口的商店都能用左側分頁切換四港，掃完一次就不必再航行
                if self._all_tabs_done:
                    break
                if port_name in ports_visited:
                    continue
                if self._travel_to_port(port_name):
                    bought = self._shop_at_current_port(port_name, cfg, max_per_port)
                    total_bought += bought
                    ports_visited.append(port_name)

        if cfg.get("auto_buy_archive_logger", False) and self._buy_archive_logger():
            total_bought += 1

        self.nav.return_to_main()
        if not ports_visited:
            summary = "大世界掃貨：沒有找到任何可進入的港口，未採購"
            logger.warning(summary)
            return TaskResult(self.display_name, False, summary)
        summary = (
            f"大世界裝備研發掃貨完成：巡訪 {len(ports_visited)} 個港口（{'、'.join(ports_visited) or '無'}），"
            + (f"買到 {self.describe_purchases()}" if self.purchases else "沒有買得起或想買的商品")
        )
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=True,
            summary=summary,
            actions=total_bought,
            details={"ports_visited": ports_visited, "total_bought": total_bought, "purchases": dict(self.purchases)},
        )

    # ------------------------------------------------------------------
    # 特別兌換：月初用 5000 石油換「戰役訊息記錄儀」並使用
    # ------------------------------------------------------------------
    def buy_campaign_logger(self) -> bool:
        """
        換到並從儲物艙使用後，整個月的海域都能直接前往，計劃作戰才能一路壓制下去。
        會花 5000 石油，所以玩家要自己打開設定；品名、標價、鑽石檢查有一項不符就取消。
        """
        name = "戰役訊息記錄儀"
        if not self._opsi._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW):
            return False
        self.device.tap(235, 672, label="開啟特別兌換")
        self.device.sleep(2.0)
        _, boxes, _ = self.nav.look()
        spot = find_campaign_logger(boxes) if is_voucher_shop(boxes) else None
        if spot is None:
            logger.info("這個月的%s已經換過，或商店沒有這個商品", name)
            self._ensure_opsi_hud()
            return False
        self.device.tap(spot[0], spot[1] - 74, label=f"選擇{name}")
        self.device.sleep(1.5)
        img, boxes, _ = self.nav.look()
        buy = next((b for b in boxes if b.norm_text == "兑换" and b.cx >= 640 and b.cy >= 460), None)
        title = any(text_matches(b.text, (name,)) and 240 <= b.cy <= 310 for b in boxes)
        if buy is None or not title or detect_dialog_gem_danger(img, boxes, self.vision) is not None:
            logger.warning("兌換視窗的內容不是%s，取消", name)
            self.nav.cancel_dialog(img, boxes)
            self._ensure_opsi_hud()
            return False
        self.device.tap(buy.cx, buy.cy, label=f"兌換{name}")
        self.device.sleep(2.0)
        _, boxes, state = self.nav.look()
        if state.screen is not Screen.REWARD:
            logger.warning("沒有換到%s（石油可能不足）", name)
            self._ensure_opsi_hud()
            return False
        logger.info("花 %d 石油換到%s", CAMPAIGN_LOGGER_OIL, name)
        self.device.tap(*POS["safe_blank"], label="關閉兌換獎勵提示")
        self.device.sleep(1.0)
        return self.use_campaign_logger()

    def use_campaign_logger(self) -> bool:
        """換到的記錄儀要從儲物艙按「使用」才會生效."""
        name = "戰役訊息記錄儀"
        if not self._opsi._open_from_hud("儲物艙", Screen.OPSI_CARGO):
            return False
        _, boxes, _ = self.nav.look()
        item = next((b for b in boxes if text_matches(b.text, ("戰役訊息",))), None)
        if item is None:
            self._ensure_opsi_hud()
            return False
        self.device.tap(item.cx, item.cy - 82, label=f"選取{name}")
        self.device.sleep(1.5)
        img, boxes, _ = self.nav.look()
        use = next((b for b in boxes if b.norm_text == "使用" and b.cy >= 470), None)
        title = any(text_matches(b.text, (name,)) and 250 <= b.cy <= 300 for b in boxes)
        if use is None or not title or detect_dialog_gem_danger(img, boxes, self.vision) is not None:
            self.nav.cancel_dialog(img, boxes)
            self._ensure_opsi_hud()
            return False
        self.device.tap(use.cx, use.cy, label=f"使用{name}")
        self.device.sleep(2.0)
        logger.info("已使用%s，這個月的海域都可以直接前往", name)
        return self._ensure_opsi_hud()

    # ------------------------------------------------------------------
    # 特別兌換：用兌換券換「檔案座標記錄儀」
    # ------------------------------------------------------------------
    def _buy_archive_logger(self) -> bool:
        """
        換下一個「檔案座標記錄儀」（自選 UR 圖紙＋T4 部件的來源），每次最多一個。
        遊戲規定手上有未完成的檔案任務時不能再買；看不懂畫面或品名不符時一律不買。
        """
        if not self._opsi._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW):
            return False
        self.device.tap(235, 672, label="開啟特別兌換")
        self.device.sleep(2.0)
        img, boxes, _ = self.nav.look()
        if not is_voucher_shop(boxes):
            logger.warning("沒有開啟特別兌換頁，不換檔案座標記錄儀")
            return False
        before = self._read_number(img, VOUCHER_ROI, boxes)
        cards = find_archive_loggers(boxes)
        if not cards or before is None or before < ARCHIVE_LOGGER_PRICE:
            logger.info("不換檔案座標記錄儀：兌換券 %s 張、可換 %d 個", before, len(cards))
            return False
        x, y = cards[0]
        self.device.tap(x, y - 74, label="選擇檔案座標記錄儀")
        self.device.sleep(0.8)
        img, boxes, state = self.nav.look()
        if any(text_matches(b.text, ("進行中的檔案任務", "無法繼續購買")) for b in boxes):
            logger.info("手上還有未完成的檔案任務，打完才能換下一個記錄儀")
            return False
        has_buy = any(b.norm_text in ("兑换", "购买") and b.cx >= 560 and b.cy >= 460 for b in boxes)
        if is_voucher_shop(boxes) and not has_buy and not state.is_dialog:
            logger.info("沒有出現購買視窗，不換檔案座標記錄儀")
            return False
        name = "檔案座標記錄儀"
        if not any(text_matches(b.text, ("檔案座標",)) for b in boxes) or any(
            text_matches(b.text, ("石油",)) for b in boxes
        ):
            logger.warning("購買視窗的內容不是檔案座標記錄儀，取消")
            self.nav.cancel_dialog(img, boxes)
            return False
        if not self._purchase_dialog_safe(img, boxes, name):
            return False
        if has_buy:
            self._confirm_purchase(boxes, name)
        else:
            self.nav.confirm_dialogs(f"兌換{name}")
        # 以兌換券真的少了 800 張為準
        self.device.sleep(1.0)
        img, boxes, state = self.nav.look()
        if state.screen is Screen.REWARD:
            self.device.tap(*POS["safe_blank"], label="關閉兌換獎勵提示")
            self.device.sleep(1.0)
            img, boxes, state = self.nav.look()
        after = self._read_number(img, VOUCHER_ROI, boxes) if is_voucher_shop(boxes) else None
        if after != before - ARCHIVE_LOGGER_PRICE:
            logger.warning("換檔案座標記錄儀後無法確認結果（兌換券 %s → %s）", before, after)
            return False
        self.purchases[name] = self.purchases.get(name, 0) + 1
        logger.info("已換到檔案座標記錄儀，兌換券 %d → %d", before, after)
        return True

    def describe_purchases(self) -> str:
        return "、".join(f"{name}×{qty}" for name, qty in self.purchases.items())

    def _enter_opsi(self) -> bool:
        return self._opsi._enter_opsi()

    def _ensure_opsi_hud(self) -> bool:
        return self._opsi._ensure_opsi_hud()

    def _detect_current_port_name(self) -> str:
        img = self.nav.capture()
        boxes = self.vision.ocr.scan(img)
        if self.vision.ocr.find_first(img, KW["opsi_enter_port"], boxes=boxes) is None:
            return ""
        for p in FOUR_BLUE_PORTS:
            if self.vision.ocr.find_first(img, p, roi=ROI_REGIONS["opsi_zone_title"], boxes=None) is not None:
                return p
        return "目前港口"

    def _travel_to_port(self, port_name: str) -> bool:
        logger.info("【大世界掃貨】透過區域總覽前往『%s』...", port_name)
        return self._opsi._travel_to_port(port_name, self.config.get("opsi", {}), {"ap_boxes_used": 0})

    def _shop_at_current_port(
        self, port_name: str, shop_cfg: dict[str, Any], max_purchases: int, tabs: list[int] | None = None
    ) -> int:
        if not self._ensure_opsi_hud():
            return 0
        enter = self.nav.find_and_tap(
            keywords=KW["opsi_enter_port"],
            roi=ROI_REGIONS["opsi_bottom_right"],
            fallback_pos=POS["opsi_enter_port"],
            timeout=3.5,
            label=f"進入{port_name}",
        )
        if enter is None:
            return 0
        self.device.sleep(1.8)
        return self.sweep_from_port_menu(port_name, shop_cfg, max_purchases, tabs)

    def buy_ap_boxes(self) -> int:
        """艦隊已在藍港海域時：只買能源補給箱（都在利物浦分頁），買完回到大世界地圖；回傳買了幾種."""
        shop_cfg = {**self.config.get("opsi_shop", {}), "enabled_items": ["ap_box"], "custom_buy_keywords": []}
        port = self._detect_current_port_name()
        if not port:
            logger.warning("艦隊不在港口，買不到能源補給箱")
            return 0
        return self._shop_at_current_port(port, shop_cfg, 16, tabs=[1])

    def sweep_from_port_menu(
        self, port_name: str, shop_cfg: dict[str, Any], max_purchases: int | None = None, tabs: list[int] | None = None
    ) -> int:
        """已在港口主選單時：開補給商店、依清單採購，最後回到大世界地圖（tabs 指定只看哪幾個港的分頁）."""
        if max_purchases is None:
            max_purchases = max(1, int(shop_cfg.get("max_purchases_per_port", 16)))
        shop_btn = self.nav.find_and_tap(
            keywords=("補給商店", "補給", "SUPPLY", "商店"),
            roi=(760, 580, 1080, 715),
            fallback_pos=OPSI_PORT_SUPPLY_BTN,
            timeout=4.0,
            label=f"開啟{port_name}補給商店",
        )
        if shop_btn is None:
            logger.info("%s 未發現港口補給商店按鈕，返回地圖", port_name)
            self._ensure_opsi_hud()
            return 0
        self.device.sleep(1.6)

        img, boxes, _ = self.nav.look()
        bought = 0
        if self.vision.ocr.find_first(img, ("PORT STORE", "特別兌換憑證", "可兌換次數", "批量購買"), boxes=boxes) is None:
            logger.warning("沒有看到港口商店的商品清單，不採購")
        else:
            # 進入任一藍港的商店後，左側分頁就能切換四大港口（免重複航行）
            all_tabs = bool(shop_cfg.get("visit_all_four_ports", True))
            if tabs is None:
                tabs = list(range(len(PORT_STORE_TABS))) if all_tabs else []
                self._all_tabs_done = all_tabs
            bought = self._sweep_store(tabs, shop_cfg, max_purchases)

        self._ensure_opsi_hud()
        logger.info("【%s】掃貨結束，共購買 %d 種：%s", port_name, bought, self.describe_purchases() or "無")
        return bought

    # ------------------------------------------------------------------
    # 商店分頁：看貨 → 決定 → 購買
    # ------------------------------------------------------------------
    def _open_store_tab(self, tab: int) -> None:
        name, keyword, fallback = PORT_STORE_TABS[tab]
        hit = self.vision.ocr.find_first(self.nav.capture(), (keyword,), roi=(20, 240, 260, 610))
        x, y = (hit.cx, hit.cy) if hit is not None else fallback
        self.device.tap(x, y, label=f"切換PORT STORE-{name}")
        self.device.sleep(0.9)

    def _goto_store_page(self, tab: int, page: int, tabs: list[int]) -> None:
        """切到某分頁的第 page 頁。實測換分頁時清單會停在原本的捲動位置，所以一律先捲回最上面."""
        if tabs:
            self._open_store_tab(tab)
        for _ in range(3):
            self.device.swipe(1150, 270, 1150, 640, 300)
            self.device.sleep(0.4)
        self.device.sleep(0.8)
        for _ in range(page):
            self._scroll_store()

    def _scroll_store(self) -> None:
        # 慢慢拖剛好一排（約 260 像素）；拖快了會滑過頭，中間那排的右邊兩格就一直被按鈕蓋著
        self.device.swipe(1150, 590, 1150, 420, 900)
        self.device.sleep(1.2)

    def _read_store_page(self, tab: int, page: int) -> tuple[list[StoreCard], dict[str, int | None]]:
        """讀目前畫面的商品與兩種貨幣餘額；讀不到的標價放大再讀一次."""
        img, boxes, _ = self.nav.look()
        cards = read_store_cards(img, boxes)
        for card in cards:
            card.tab, card.page = tab, page
            if card.price is None and not card.locked:
                card.price = self._read_number(img, (card.cx - 8, card.cy + 18, card.cx + 68, card.cy + 50))
            known = self._covered_names.get((tab, card.cx))
            if known and is_covered(card) and card.name[:4] == known[0][:4]:
                card.name, card.currency = known
                card.price = None
        return cards, {
            "token": self._read_number(img, (1050, 154, 1172, 188), boxes),
            "coin": self._read_number(img, (1030, 22, 1131, 52), boxes),
        }

    def _identify_covered(self, tab: int, page: int, seen: list[StoreCard]) -> list[StoreCard]:
        """最底一排捲不上來：把被按鈕蓋住的商品點開看完整品名（看完就取消），貨幣看圖示或同分頁的同名商品."""
        for card in seen:
            if (card.tab, card.page) != (tab, page) or not is_covered(card) or card.left == 0 or card.locked:
                continue
            currency = card.currency or next((c.currency for c in seen if c.currency and c.name[:4] == card.name[:4]), "")
            if not currency:
                continue
            self.device.tap(card.cx, card.cy - 66, label=f"看被按鈕蓋住的商品-{card.name}")
            self.device.sleep(1.1)
            img, boxes, _ = self.nav.look()
            if not any(b.norm_text in ("兑换", "购买") and b.cy >= 460 for b in boxes):
                continue
            title = next((b.text.strip() for b in boxes if 520 <= b.x1 <= 620 and 105 <= b.cy <= 140), card.name)
            self.nav.cancel_dialog(img, boxes)
            self.device.sleep(0.8)
            if title[:4] == card.name[:4]:
                self._covered_names[(tab, card.cx)] = (title, currency)
        return self._read_store_page(tab, page)[0]

    def _read_number(
        self, img: np.ndarray, roi: tuple[int, int, int, int], boxes: list[Any] | None = None
    ) -> int | None:
        """讀某一小塊的數字：整頁辨識已經讀到純數字就直接用，否則放大重讀."""
        x1, y1, x2, y2 = roi
        for b in boxes or []:
            if x1 <= b.cx <= x2 and y1 <= b.cy <= y2 and re.fullmatch(r"0|[1-9]\d{0,6}", b.text.strip()):
                return int(b.text.strip())
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        big = cv2.copyMakeBorder(big, 20, 20, 40, 40, cv2.BORDER_REPLICATE)
        for b in self.vision.ocr.scan(big, min_confidence=0.5):
            if re.fullmatch(r"0|[1-9]\d{0,6}", b.text.strip()):
                return int(b.text.strip())
        return None

    def _sweep_store(self, tabs: list[int], shop_cfg: dict[str, Any], max_per_tab: int) -> int:
        """先看完所有分頁再依優先順序購買；tabs 為空代表只掃目前這一頁."""
        stock: dict[tuple[int, int], list[StoreCard]] = {}
        balance: dict[str, int | None] = {}
        here = (0, 0)
        self._covered_names = {}
        for tab in tabs or [0]:
            self._goto_store_page(tab, 0, tabs)
            for page in range(9):
                here = (tab, page)
                cards, balance = self._read_store_page(tab, page)
                if page and cards and same_store_page(cards, stock[(tab, page - 1)]):  # 內容沒變代表已到底
                    here = (tab, page - 1)
                    if any(is_covered(c) for c in cards):
                        seen = [c for (t, _p), rows in stock.items() if t == tab for c in rows]
                        stock[here] = self._identify_covered(tab, page - 1, seen)
                    break
                stock[here] = cards
                if not cards or any(c.locked for c in cards):  # 看到未解鎖的商品就不用再往下
                    break
                self._scroll_store()
        logger.info("四港看貨完成：特別兌換憑證 %s、作戰補給憑證 %s", balance.get("token"), balance.get("coin"))

        bought: dict[int, int] = {}
        failed: set[tuple[int, str, int | None, int | None]] = set()
        for _ in range(max_per_tab * 4 + 24):
            pool = [
                c for page_cards in stock.values() for c in page_cards
                if bought.get(c.tab, 0) < max_per_tab and (c.tab, c.name.rstrip("."), c.price, c.left) not in failed
                and (not is_covered(c) or c.locked or (c.tab, c.cx) in self._covered_names)  # 沒看清楚的不買
            ]
            choice = pick_next_purchase(pool, shop_cfg, balance, self.config.get("opsi", {}))
            if choice is None:
                logger.info("清單上沒有其他買得起的商品了")
                break
            card, item_id = choice
            if (card.tab, card.page) != here:
                # 換頁後先重讀一次再決定，避免用舊資料購買
                here = (card.tab, card.page)
                self._goto_store_page(card.tab, card.page, tabs)
                stock[here], balance = self._read_store_page(*here)
                continue
            logger.info("選購 %s（%s，標價 %s，剩 %s 次）", card.name, item_id, card.price, card.left)
            have = balance.get(card.currency)
            budget = spendable(card, item_id, balance, coin_reserve(pool, shop_cfg), coin_keep(shop_cfg))
            # 按 MAX 會動到預留的黃幣時，一次只買一個
            use_max = have is None or budget == have or budget // (card.price or 1) >= min(
                card.left or 1, have // (card.price or 1)
            )
            name, qty = self._buy_card(card, item_id, shop_cfg, use_max)
            if qty > 0:
                bought[card.tab] = bought.get(card.tab, 0) + 1
            else:
                failed.add((card.tab, card.name.rstrip("."), card.price, card.left))
            before_buy = balance.get(card.currency)
            stock[here], balance = self._read_store_page(*here)
            if qty > 0:
                qty = bought_quantity(qty, before_buy, balance.get(card.currency), card.price)
                self.purchases[name] = self.purchases.get(name, 0) + qty
            if balance.get(card.currency) is None and before_buy is not None:
                # 餘額讀不到時用算的，不要當成「錢夠」去亂試
                balance[card.currency] = max(0, before_buy - qty * (card.price or 1))
        return sum(bought.values())

    def _buy_card(
        self, card: StoreCard, item_id: str, shop_cfg: dict[str, Any], use_max: bool = True
    ) -> tuple[str, int]:
        """點開商品、確認品名與貨幣安全後按 MAX 一次買到上限（use_max=False 時只買一個）。回傳 (完整品名, 買到的數量)."""
        # 平常點圖示；整排捲到最上緣時圖示被遮住，改點品名
        self.device.tap(card.cx, card.cy - 66 if card.cy >= 281 else card.cy, label=f"選購-{card.name}")
        self.device.sleep(1.1)
        img, boxes, _ = self.nav.look()
        if find_max_button(boxes) is None and not any(b.norm_text in ("兑换", "购买") and b.cy >= 460 for b in boxes):
            logger.info("「%s」的購買視窗沒有打開（憑證可能不足），略過", card.name)
            self.nav.cancel_dialog(img, boxes)
            return card.name, 0
        title = next((b.text.strip() for b in boxes if 520 <= b.x1 <= 620 and 105 <= b.cy <= 140), card.name)
        # 清單上的品名會被截斷，用視窗裡的完整品名再核對一次，必須跟要買的那一格是同一類
        if score_opsi_shop_item(title, shop_cfg, card.price)[1] != item_id:
            logger.info("要買「%s」但打開的是「%s」，不購買", card.name, title)
            self.nav.cancel_dialog(img, boxes)
            self.device.sleep(0.8)
            return title, 0
        if not self._purchase_dialog_safe(img, boxes, title):
            return title, 0

        qty = 1
        max_btn = find_max_button(boxes)
        if use_max and max_btn is not None and card.left != 1:
            self.device.tap(max_btn.cx, max_btn.cy, label="兌換數量調到上限")
            self.device.sleep(0.8)
            img, boxes, _ = self.nav.look()
            if not self._purchase_dialog_safe(img, boxes, title):
                return title, 0
            shown = next(
                (b.text.strip() for b in boxes if 590 <= b.cx <= 690 and 310 <= b.cy <= 350 and b.text.strip().isdigit()),
                None,
            )
            qty = int(shown) if shown else 1
        return title, qty if self._confirm_purchase(boxes, title) else 0

    def _purchase_dialog_safe(self, img: np.ndarray, boxes: list[Any], name: str) -> bool:
        """購買視窗的鑽石與餘額檢查；不安全就取消並回傳 False."""
        reason = detect_dialog_gem_danger(img, boxes, self.vision)
        if reason is not None:
            logger.warning("大世界掃貨彈窗觸發零鑽石防護（%s），立即取消！", reason)
        elif any(
            text_matches(b.text, ("不足", "鑽石", "儲值", "無法購買")) and 240 <= b.cx <= 1040 and 140 <= b.cy <= 600
            for b in boxes
        ):
            logger.info("代幣不足或非大世界代幣商品，略過：%s", name)
        else:
            return True
        if not self.nav.cancel_dialog(img, boxes):
            self.device.tap(*POS["safe_blank"], label="關閉購買視窗")
        self.device.sleep(0.8)
        return False

    def _confirm_purchase(self, boxes: list[Any], name: str) -> bool:
        """按下商品視窗右下的「兌換/購買」；看到「獲得道具」才算買到（只比對整格文字，避開「兌換數量」）."""
        buy = next(
            (b for b in boxes if b.norm_text in ("兑换", "购买") and 560 <= b.cx <= 1000 and 460 <= b.cy <= 700), None
        )
        if buy is None:
            logger.info("商品視窗沒有兌換鍵，略過：%s", name)
        else:
            self.device.tap(buy.cx, buy.cy, label=f"確認掃貨-{name}")
            for _ in range(4):
                self.device.sleep(1.0)
                img, now, state = self.nav.look()
                if state.screen is Screen.REWARD:
                    self.device.tap(*POS["safe_blank"], label="關閉掃貨獎勵提示")
                    self.device.sleep(0.8)
                    logger.info("已購買：%s", name)
                    return True
                if any(text_matches(b.text, ("購買成功", "兌換成功")) for b in now):  # 特別兌換頁只閃提示，沒有獎勵畫面
                    logger.info("已購買：%s", name)
                    return True
                if any(text_matches(b.text, ("憑證不足", "不足")) for b in now):
                    break
                if find_confirm_button(now, ROI_REGIONS["dialog_buttons"]) is not None:
                    if self.nav.confirm_dialogs(f"購買{name}") == "blocked":
                        break
            logger.info("按了兌換但沒有拿到「%s」（代幣可能不足），略過", name)
        img, now, state = self.nav.look()
        if any(b.norm_text in ("兑换", "购买") and b.cy >= 460 for b in now) or state.is_dialog:
            self.nav.cancel_dialog(img, now)
            self.device.sleep(0.8)
        return False
