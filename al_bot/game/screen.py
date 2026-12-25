"""統一畫面辨識器：先判斷「現在是哪個畫面」，其他模組才決定能不能點、點哪裡.

判斷順序是由上層往下層：彈窗 -> 全頁公告/活動頁 -> 抽屜/選單 -> 子頁（左上角頁名）-> 母港。
碧藍航線所有子頁都把頁名放在左上角，因此沒看過的新頁面也能認出「這是名為 X 的子頁」並安全返回，
只有連頁名都讀不到時才回報 UNKNOWN。所有判斷只吃 OCR 文字框，可離線測試。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import re
from typing import Iterable

from al_bot.vision.ocr import OCRBox, ROI
from al_bot.vision.text_norm import text_matches


class Screen(str, Enum):
    """遊戲畫面種類（值即日誌顯示名稱）."""

    # 彈窗（最上層，必須先處理）
    PAUSE = "戰鬥暫停彈窗"
    REWARD = "獲得道具"
    MATERIAL_PREVIEW = "將獲得材料確認"
    DISMANTLE_SELECT = "拆解裝備選擇"
    RETIRE_CONFIRM = "退役確認"
    DIALOG = "一般彈窗"
    ANNOUNCEMENT = "遊戲公告"
    CHECKIN = "每日簽到彈窗"
    FILTER = "篩選視窗"

    # 全頁式干擾畫面
    STANDBY = "待機畫面"
    LOGIN = "登入畫面"
    ACCOUNT_LOGIN = "帳號登入視窗"
    UPDATE_PROMPT = "遊戲更新提示"
    UPDATING = "遊戲更新中"
    MAINTENANCE = "維護公告"
    EVENT_HUB = "活動匯總"
    EVENT_LIST = "活動總覽"

    # 母港與其上的選單
    MAIN = "母港"
    DRAWER = "快捷抽屜"
    LIVING = "生活區選單"

    # 主要子頁
    BATTLE_MENU = "出擊選單"
    CAMPAIGN = "主線章節"
    COMMISSION = "委託"
    COMMISSION_RESULT = "委託結算"
    DAILY_RAID = "每日副本"
    PVP = "演習"
    ACADEMY = "學院"
    TACTICAL = "戰術學院"
    DORM = "後宅"
    ROOM = "角色互動房"
    LAB = "科研選單"
    RESEARCH = "軍部科研室"
    RESEARCH_QUEUE = "科研隊列"
    GUILD = "大艦隊"
    SHOP = "商店"
    MISSIONS = "任務"
    BUILD = "建造"
    DOCK = "船塢"
    RETIRE_SELECT = "退役選船"
    SHIP_DETAIL = "角色詳情"
    FORMATION = "編隊"
    META_LIST = "信標列表"
    PVP_OPPONENT = "演習對手資訊"
    CHAT = "聊天室"
    SETTINGS = "設定"

    # 大型作戰
    OPSI_MAP = "大世界地圖"
    OPSI_OVERVIEW = "大世界總覽"
    OPSI_GM = "大世界G.M.系統"
    OPSI_PORT = "大世界港口"
    OPSI_SHOP = "大世界港口商店"
    OPSI_CARGO = "大世界儲物艙"
    OPSI_DAILY = "大世界日常任務板"
    OPSI_INFO = "大世界作戰情報"

    BATTLE = "戰鬥中"
    BATTLE_RESULT = "戰鬥結算"
    DESKTOP = "模擬器桌面"
    SUBPAGE = "其他子頁"
    UNKNOWN = "無法辨識"


# 會蓋住底下畫面的彈窗：出現時不可對底層座標做任何盲點
DIALOG_SCREENS = frozenset({
    Screen.PAUSE, Screen.REWARD, Screen.MATERIAL_PREVIEW, Screen.DISMANTLE_SELECT,
    Screen.RETIRE_CONFIRM, Screen.DIALOG, Screen.ANNOUNCEMENT, Screen.CHECKIN,
})

# 不屬於任何任務流程、只需要離開的畫面
INTERRUPT_SCREENS = frozenset({
    Screen.STANDBY, Screen.LOGIN, Screen.ACCOUNT_LOGIN, Screen.UPDATE_PROMPT, Screen.UPDATING,
    Screen.MAINTENANCE, Screen.EVENT_HUB, Screen.EVENT_LIST,
})

# 可以用左上角返回鍵 (58, 48) 離開的子頁
BACKABLE_SCREENS = frozenset({
    Screen.BATTLE_MENU, Screen.CAMPAIGN, Screen.COMMISSION, Screen.DAILY_RAID, Screen.PVP,
    Screen.ACADEMY, Screen.TACTICAL, Screen.LAB, Screen.RESEARCH, Screen.RESEARCH_QUEUE,
    Screen.GUILD, Screen.SHOP, Screen.MISSIONS, Screen.BUILD, Screen.DOCK, Screen.RETIRE_SELECT,
    Screen.SHIP_DETAIL, Screen.FORMATION, Screen.META_LIST, Screen.SETTINGS,
    Screen.OPSI_PORT, Screen.OPSI_SHOP, Screen.OPSI_OVERVIEW, Screen.OPSI_CARGO, Screen.OPSI_DAILY,
    Screen.OPSI_INFO, Screen.SUBPAGE,
})


_NO_BLIND_TAP = frozenset({Screen.UNKNOWN, Screen.COMMISSION_RESULT, Screen.BATTLE, Screen.BATTLE_RESULT, Screen.DESKTOP})


@dataclass(frozen=True)
class ScreenState:
    """辨識結果；evidence 記錄判斷依據，寫進日誌方便查誤判."""

    screen: Screen
    title: str = ""
    evidence: tuple[str, ...] = ()

    @property
    def is_dialog(self) -> bool:
        return self.screen in DIALOG_SCREENS

    @property
    def is_interrupt(self) -> bool:
        return self.screen in INTERRUPT_SCREENS

    @property
    def allows_blind_tap(self) -> bool:
        """是否允許使用標準後備座標（彈窗、干擾頁、不明畫面一律禁止盲點）."""
        return not (self.is_dialog or self.is_interrupt or self.screen in _NO_BLIND_TAP)

    def __str__(self) -> str:
        name = self.screen.value
        if self.screen is Screen.SUBPAGE and self.title:
            name = f"{name}「{self.title}」"
        return f"{name}（依據：{'、'.join(self.evidence)}）" if self.evidence else name


# 左上角頁名 -> 畫面。以「頁名開頭或完全相等」比對；較長、較專一的名稱排前面。
_TITLE_RULES: tuple[tuple[str, Screen], ...] = (
    ("軍部科研室", Screen.RESEARCH),
    ("軍部研究室", Screen.RESEARCH),
    ("隊列詳情", Screen.RESEARCH_QUEUE),
    ("戰術學院", Screen.TACTICAL),
    ("作戰總覽", Screen.OPSI_OVERVIEW),
    ("日常任務板", Screen.OPSI_DAILY),
    ("儲物艙", Screen.OPSI_CARGO),
    ("信標列表", Screen.META_LIST),
    ("角色詳情", Screen.SHIP_DETAIL),
    ("大艦隊", Screen.GUILD),
    ("委託", Screen.COMMISSION),
    ("每日", Screen.DAILY_RAID),
    ("演習", Screen.PVP),
    ("學院", Screen.ACADEMY),
    ("科研", Screen.LAB),
    ("商店", Screen.SHOP),
    ("任務", Screen.MISSIONS),
    ("建造", Screen.BUILD),
    ("船塢", Screen.DOCK),
    ("編隊", Screen.FORMATION),
    ("出擊", Screen.BATTLE_MENU),
    ("設定", Screen.SETTINGS),
)

TITLE_ROI: ROI = (88, 10, 330, 62)
_BOTTOM_BAR: ROI = (0, 645, 1280, 720)
_BOTTOM_LABELS = ("商店", "船塢", "倉庫", "生活區", "科研", "任務", "建造", "大艦隊")
_LIVING_CARDS = ("學院", "後宅", "指揮喵", "島嶼計劃", "養成計劃", "宿舍計劃")
_DRAWER_ITEMS = ("海軍食堂", "合作社", "大講堂", "軍事委託", "戰術學院", "軍部研究室")
_CJK_RE = re.compile(r"[一-鿿]")
_CLOCK_RE = re.compile(r"\d{1,2}[:：]\d{2}")


def boxes_in(boxes: Iterable[OCRBox], roi: ROI) -> list[OCRBox]:
    x1, y1, x2, y2 = roi
    return [b for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]


def find_text(
    boxes: Iterable[OCRBox],
    keywords: str | Iterable[str],
    roi: ROI | None = None,
) -> OCRBox | None:
    """在（可選的）區域內找第一個含關鍵字的文字框，取信心最高者."""
    pool = boxes_in(boxes, roi) if roi is not None else list(boxes)
    kws = (keywords,) if isinstance(keywords, str) else tuple(keywords)
    hits = [b for b in pool if text_matches(b.text, kws)]
    return max(hits, key=lambda b: b.score) if hits else None


def count_texts(boxes: Iterable[OCRBox], keywords: Iterable[str], roi: ROI | None = None) -> int:
    pool = boxes_in(boxes, roi) if roi is not None else list(boxes)
    return sum(1 for kw in keywords if any(text_matches(b.text, (kw,)) for b in pool))


def read_title(boxes: Iterable[OCRBox]) -> str:
    """讀出左上角頁名（取最靠左的中文文字框，略過英文副標）."""
    cands = [b for b in boxes_in(boxes, TITLE_ROI) if _CJK_RE.search(b.text)]
    return min(cands, key=lambda b: b.x1).text.strip() if cands else ""


def classify_screen(boxes: list[OCRBox]) -> ScreenState:
    """依 OCR 文字框判斷目前最上層的畫面."""
    title = read_title(boxes)

    # 更新提示也有「取消/確定」，要先認出來：當成一般彈窗會被按取消，遊戲就進不去
    if find_text(boxes, "更新提示", (330, 160, 660, 240)) is not None:
        return ScreenState(Screen.UPDATE_PROMPT, evidence=("更新提示",))

    dialog = _classify_dialog(boxes)
    if dialog is not None:
        return dialog

    full = _classify_full_page(boxes)
    if full is not None:
        return full

    # 快捷抽屜：左側成排的設施名稱（抽屜底下的母港仍可能讀到底部列，所以要先判斷）
    drawer_hits = count_texts(boxes, _DRAWER_ITEMS, (20, 90, 560, 640))
    # 委託、學院、科研全都做完時，三個按鈕都是「完成」，一個「前往」都沒有
    drawer_btn = find_text(boxes, ("前往", "完成", "領取"), (400, 230, 540, 640))
    if drawer_hits >= 3 and drawer_btn is not None:
        return ScreenState(Screen.DRAWER, evidence=(f"抽屜項目x{drawer_hits}", drawer_btn.text))

    # 生活區選單：同一排卡片 + 右側兩個計劃（學院地圖沒有這些計劃卡）
    living_hits = count_texts(boxes, _LIVING_CARDS, (90, 240, 1200, 620))
    has_plan = find_text(boxes, ("養成計劃", "宿舍計劃"), (960, 240, 1200, 620)) is not None
    if has_plan and living_hits >= 3:
        return ScreenState(Screen.LIVING, evidence=(f"生活區卡片x{living_hits}",))

    if count_texts(boxes, ("目前樓層", "舒適度", "食量")) >= 1 and count_texts(boxes, _BOTTOM_LABELS, _BOTTOM_BAR) < 3:
        return ScreenState(Screen.DORM, evidence=("目前樓層/舒適度/食量",))

    if find_text(boxes, ("停止自律", "自律戰鬥"), (0, 0, 280, 110)) is not None:
        return ScreenState(Screen.BATTLE, evidence=("左上自律戰鬥",))
    # 演習戰鬥左上角是玩家名字，改認右上角的暫停鈕
    if find_text(boxes, "暫停", (1090, 20, 1270, 80)) is not None:
        return ScreenState(Screen.BATTLE, evidence=("右上暫停",))

    opsi = _classify_opsi(boxes, title)
    if opsi is not None:
        return opsi

    bottom = count_texts(boxes, _BOTTOM_LABELS, _BOTTOM_BAR)
    sortie = find_text(boxes, "出擊", (1090, 420, 1275, 605))
    if bottom >= 4 or (bottom >= 2 and sortie is not None):
        return ScreenState(Screen.MAIN, evidence=(f"底部導航x{bottom}",) + (("出擊鈕",) if sortie else ()))

    if find_text(boxes, "隱藏", (1050, 0, 1280, 100)) is not None:
        return ScreenState(Screen.ROOM, evidence=("右上隱藏",))
    if (
        find_text(boxes, "返回", (0, 0, 220, 100)) is not None
        and count_texts(boxes, ("拍照", "收藏", "傢俱", "相伴"), (0, 600, 1280, 720)) >= 2
    ):
        return ScreenState(Screen.ROOM, evidence=("返回", "互動房選單"))

    page = _classify_titled_page(boxes, title)
    if page is not None:
        return page

    return ScreenState(Screen.UNKNOWN, title, tuple(b.text for b in boxes[:4]))


def read_update_size_mb(boxes: list[OCRBox]) -> float | None:
    """讀更新提示裡的下載大小（MB）；讀不到回傳 None."""
    for b in boxes_in(boxes, (320, 280, 960, 460)):
        m = re.search(r"(\d+(?:\.\d+)?)\s*([KMG])B", b.text, re.IGNORECASE)
        if m is not None:
            return float(m.group(1)) * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[m.group(2).upper()]
    return None


def read_maintenance_window(boxes: list[OCRBox]) -> tuple[datetime, datetime] | None:
    """讀維護公告的起訖時間（伺服器時間 UTC+8）；讀不到回傳 None."""
    body = sorted(boxes_in(boxes, (290, 335, 990, 580)), key=lambda b: (b.cy, b.cx))
    text = "".join(b.text for b in body)  # 日期和時間可能被拆到上下兩行
    found = re.findall(r"(\d{4})\.(\d{1,2})\.(\d{1,2})\s*(\d{1,2})[:：](\d{2})", text)
    if len(found) < 2:
        return None
    try:
        start, end = (datetime(*map(int, parts)) for parts in found[:2])
    except ValueError:
        return None
    return (start, end) if start < end else None


def _classify_dialog(boxes: list[OCRBox]) -> ScreenState | None:
    if find_text(boxes, "繼續戰鬥") is not None and find_text(boxes, "退出戰鬥") is not None:
        return ScreenState(Screen.PAUSE, evidence=("繼續戰鬥", "退出戰鬥"))

    reward = find_text(boxes, ("獲得道具", "獲得獎勵", "GET ITEMS"), (400, 60, 900, 420))
    if reward is not None:
        return ScreenState(Screen.REWARD, evidence=(reward.text,))

    # 先確認真的有成對的按鈕，避免把頁面內文當成彈窗
    ok = find_text(boxes, ("確定", "確認"), (520, 440, 1120, 700))
    cancel = next(
        (
            b for b in boxes_in(boxes, (280, 440, 960, 700))
            if text_matches(b.text, ("取消",)) and len(b.norm_text) <= 3
            and (ok is None or abs(b.cy - ok.cy) <= 25)
        ),
        None,
    )
    if find_text(boxes, ("需要拆解的裝備", "未選的裝備"), (100, 400, 1100, 640)) is not None:
        return ScreenState(Screen.DISMANTLE_SELECT, evidence=("請選擇需要拆解的裝備",))
    if find_text(boxes, "將獲得以下材料", (300, 60, 980, 260)) is not None:
        return ScreenState(Screen.MATERIAL_PREVIEW, evidence=("將獲得以下材料",))

    # 船塢等處的篩選視窗蓋滿整頁，左上角的「排序」「稀有度」不是頁名，返回鍵也點不到，只能按取消
    if ok is not None and cancel is not None and ok.cy >= 600 and count_texts(
        boxes, ("排序", "索引", "陣營"), (0, 0, 200, 620)
    ) >= 2:
        return ScreenState(Screen.FILTER, evidence=("排序/索引/陣營", "取消/確定"))

    header = find_text(boxes, ("訊息", "INFORMATION"), (130, 40, 620, 260))
    if header is not None and ok is not None and cancel is not None:
        # 退役確認是大型彈窗：標題靠上、按鈕在 y~645，左下列出可獲得的物資與勳章
        if header.cy <= 110 and ok.cy >= 610 and find_text(boxes, "可獲得", (140, 610, 480, 690)) is not None:
            return ScreenState(Screen.RETIRE_CONFIRM, evidence=("訊息", "可獲得"))
        return ScreenState(Screen.DIALOG, evidence=("訊息", "取消/確定"))
    if header is not None and header.cy >= 130:
        return ScreenState(Screen.DIALOG, evidence=("訊息",))
    if ok is not None and cancel is not None and ok.cy <= 620 and not read_title(boxes):
        return ScreenState(Screen.DIALOG, evidence=("取消/確定",))
    return None


def _classify_full_page(boxes: list[OCRBox]) -> ScreenState | None:
    if count_texts(boxes, ("活動公告", "系統公告", "ANNOUNCEMENTS"), (60, 60, 760, 140)) >= 2:
        return ScreenState(Screen.ANNOUNCEMENT, evidence=("活動公告", "系統公告"))

    if find_text(boxes, ("活動總覽", "EVENT LIST"), (0, 0, 420, 70)) is not None:
        return ScreenState(Screen.EVENT_LIST, evidence=("活動總覽",))
    # 「活動匯總」是手寫字，OCR 常讀成「活重力匯總」，而且母港右上也有同名小按鈕，
    # 所以只認標題位置的「匯總」，或同時有「活動簽到」與「獎勵預覽」。
    hub_title = find_text(boxes, "匯總", (180, 25, 640, 140))
    hub_checkin = find_text(boxes, "活動簽到", (920, 130, 1270, 210))
    if hub_checkin is not None and (hub_title is not None or find_text(boxes, "獎勵預覽") is not None):
        return ScreenState(Screen.EVENT_HUB, evidence=("活動匯總標題", "活動簽到"))
    if hub_title is not None and find_text(boxes, "獎勵預覽") is not None:
        return ScreenState(Screen.EVENT_HUB, evidence=("活動匯總標題", "獎勵預覽"))

    # 下載更新時進度列在最下方；「更新完成，正在進入遊戲」也含「進入遊戲」，要在標題畫面之前判斷
    progress = find_text(boxes, ("正在下載更新", "更新完成", "正在下載資源"), (160, 640, 1120, 712))
    if progress is not None:
        return ScreenState(Screen.UPDATING, evidence=(progress.text,))

    # 標題畫面上的小視窗公告；遊戲內的公告頁標題在更上方，不會混淆
    if (
        find_text(boxes, "系統公告", (290, 135, 520, 195)) is not None
        and find_text(boxes, "維護", (290, 335, 990, 580)) is not None
    ):
        return ScreenState(Screen.MAINTENANCE, evidence=("系統公告", "維護時間"))

    # 帳號已登出：視窗底下仍讀得到「點擊螢幕…」，必須先判斷，否則會被當成一般標題畫面一直點
    if count_texts(boxes, ("帳號登入", "密碼登入", "快速登入", "註冊帳號", "遊客登入", "忘記密碼"), (350, 180, 930, 540)) >= 3:
        return ScreenState(Screen.ACCOUNT_LOGIN, evidence=("帳號登入", "註冊帳號/遊客登入"))

    if find_text(boxes, ("點擊螢幕", "進入遊戲", "開始遊戲", "點擊開始")) is not None:
        return ScreenState(Screen.LOGIN, evidence=("點擊進入",))

    if find_text(boxes, ("雷電商店", "搜索熱門遊戲", "System Apps")) is not None:
        return ScreenState(Screen.DESKTOP, evidence=("模擬器桌面圖示",))
    if find_text(boxes, ("戰鬥完成", "作戰完成"), (0, 40, 640, 200)) is not None:
        return ScreenState(Screen.BATTLE_RESULT, evidence=("戰鬥完成",))

    # 待機畫面：畫面上幾乎只剩右下角的大時鐘與日期
    if len(boxes) <= 8:
        clock = next((b for b in boxes_in(boxes, (820, 520, 1270, 660)) if _CLOCK_RE.search(b.text)), None)
        date = find_text(boxes, ("DAY",), (940, 655, 1270, 705))
        if clock is not None and date is not None:
            return ScreenState(Screen.STANDBY, evidence=(clock.text, date.text))

    if find_text(boxes, ("委託成功", "委託大成功", "委託失敗"), (220, 100, 440, 155)) is not None:
        return ScreenState(Screen.COMMISSION_RESULT, evidence=("委託成功",))
    if find_text(boxes, "演習對手資訊", (480, 150, 800, 250)) is not None:
        return ScreenState(Screen.PVP_OPPONENT, evidence=("演習對手資訊",))
    if count_texts(boxes, ("全部", "世界", "公告", "戰友", "艦隊", "信標"), (640, 20, 1180, 75)) >= 4:
        return ScreenState(Screen.CHAT, evidence=("聊天室頻道分頁",))

    checkin = find_text(boxes, ("每月簽到", "每日簽到"))
    if checkin is not None:
        return ScreenState(Screen.CHECKIN, evidence=(checkin.text,))
    return None


def find_auto_summary_leave(boxes: list[OCRBox]) -> OCRBox | None:
    """自動作戰結束時「合計獲得獎勵」視窗的離開鈕；不是該視窗時回傳 None."""
    if not any(text_matches(b.text, ("合計獲得獎勵",)) or "TOTAL REWARD" in b.text.upper() for b in boxes):
        return None
    return next((b for b in boxes if b.norm_text == "离开" and b.cy >= 560), None)


def _classify_opsi(boxes: list[OCRBox], title: str) -> ScreenState | None:
    if find_text(boxes, ("退出G.M.系統", "退出GM系統"), (40, 40, 360, 160)) is not None:
        return ScreenState(Screen.OPSI_GM, evidence=("退出G.M.系統",))
    if text_matches(title, ("補給",)) and find_text(boxes, ("PORT STORE", "利物浦", "紐約")) is not None:
        return ScreenState(Screen.OPSI_SHOP, title, ("補給", "PORT STORE"))
    map_hits = count_texts(boxes, ("儲物艙", "情報", "作戰總覽"), (560, 610, 1280, 715))
    if map_hits >= 2:
        return ScreenState(Screen.OPSI_MAP, title, (f"大世界底部選單x{map_hits}",))
    # 「情報」是蓋在地圖上的面板，左上角頁名被模糊掉，改看面板自己的標題
    if find_text(boxes, "作戰情報", (110, 110, 260, 165)) is not None and find_text(
        boxes, "日常任務板", (180, 415, 360, 470)
    ) is not None:
        return ScreenState(Screen.OPSI_INFO, title, ("作戰情報面板", "日常任務板按鈕"))
    if count_texts(boxes, ("任務", "補給", "船塢"), (560, 610, 1280, 715)) >= 2 and find_text(
        boxes, ("作戰情報", "OPERATIONINFO", "海域探索"), (980, 100, 1280, 620)
    ) is not None:
        return ScreenState(Screen.OPSI_PORT, title, ("港口選單", "作戰情報"))
    return None


def _classify_titled_page(boxes: list[OCRBox], title: str) -> ScreenState | None:
    # 主線章節地圖的左上角是章節名，用「第 N 章 / 上一章 / 下一章」辨認
    if any(re.match(r"^第.{1,3}章", b.text) for b in boxes) or find_text(boxes, ("上一章", "下一章")) is not None:
        return ScreenState(Screen.CAMPAIGN, title, ("章節標示",))
    if not title:
        return None
    for name, screen in _TITLE_RULES:
        if not text_matches(title, (name,)):
            continue
        if screen is Screen.DOCK and (
            find_text(boxes, "一鍵退役", (600, 620, 1000, 715)) is not None
            or find_text(boxes, "鍵退役", (600, 620, 1000, 715)) is not None
        ):
            return ScreenState(Screen.RETIRE_SELECT, title, ("船塢", "一鍵退役"))
        return ScreenState(screen, title, (f"頁名「{title}」",))
    return ScreenState(Screen.SUBPAGE, title, (f"頁名「{title}」",))
