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

import csv
from datetime import date, datetime
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np

from al_bot.config import DEFAULT_OPSI_MISSION_ORDER, OPSI_MISSION_ITEMS
from al_bot.config import LOGS_DIR
from al_bot.game.constants import KW, POS, ROI_REGIONS
from al_bot.game.navigator import detect_dialog_gem_danger, find_confirm_button, read_story_choices
from al_bot.game.screen import Screen, classify_screen, find_auto_summary_leave, find_text
from al_bot.game.tasks.base import BaseTask, TaskResult, seconds_to_daily_reset
from al_bot.game.tasks.opsi_shop import OpsiShopTask, days_to_reset, wants_ap_boxes
from al_bot.logger import get_logger
from al_bot.vision.text_norm import normalize_text, text_matches

logger = get_logger("task.opsi")

# 「區域總覽」世界地圖上四個港口的位置；點下去會拉近到該區域，再從畫面上找港口圖示
WORLD_PORTS: dict[str, tuple[int, int]] = {
    "紐約": (223, 362),
    "利物浦": (838, 218),
    "直布羅陀": (858, 385),
    "聖彼得堡": (1058, 145),
}

# 進入一個海域最多大約要這麼多行動力；低於它才算真的用完
MIN_USEFUL_AP = 40
SWEEP_MIN_AP = 80  # 低於這個數就先補箱再開始計劃作戰
SWEEP_TOP_UP_AP = 160  # 計劃作戰開跑前一次補到這麼多，遊戲才能連續壓制好幾個海域（一般海域一個約 20 點）
RESET_MARGIN_SEC = 20 * 60  # 半夜 12 點前這麼久先停下來，讓引擎去領任務獎勵再接著打
OVERRUN_GRACE_SEC = 240  # 總時間到了但艦隊還在打時，最多多等這麼久讓它打完這一片海域
# 行動力補充視窗中，小/中/大能源補給箱的位置（最左邊那格是石油，刻意不列入）
AP_BOX_SLOTS_X = (553, 726, 900)


# 已壓制海域達到這些數量時，港口商店各解鎖一層商品（碧藍航線 WIKI「港口商店」）；50 個全開
SHOP_UNLOCK_ZONES = tuple(range(5, 51, 5))
MONTH_END_DAYS = 5  # 重置前剩這麼多天時，先把月底會消失的座標與要塞打掉


def read_suppressed_zones(boxes: list[Any]) -> int | None:
    """「作戰情報」頁上的「壓制統計」：這個月已經壓制幾個海域."""
    label = next((b for b in boxes if text_matches(b.text, ("壓制統計",))), None)
    if label is None:
        return None
    near = [b for b in boxes if abs(b.cx - label.cx) <= 70 and 8 <= b.cy - label.cy <= 50]
    return next((int(b.text.strip()) for b in near if re.fullmatch(r"\d{1,3}", b.text.strip())), None)


def describe_unlock(count: int) -> str:
    target = next((n for n in SHOP_UNLOCK_ZONES if n > count), None)
    if target is None:
        return f"已壓制 {count} 個海域，港口商店全部解鎖"
    return f"已壓制 {count}/{SHOP_UNLOCK_ZONES[-1]} 個海域，再 {target - count} 個解鎖下一層商品"


def plan_stages(suppressed: int | None, days_left: int, strategy: str = "auto") -> list[str]:
    """
    日常任務之後先做什麼。商店品項跟著「已壓制海域數」解鎖，所以還沒全開時先壓制；
    全開之後、或快重置時，改成先打月底會消失的座標與要塞，最後才刷安全海域（每點行動力的收益最低）。
    """
    unlock_first = strategy == "unlock" or (
        strategy != "rewards"
        and (suppressed is None or suppressed < SHOP_UNLOCK_ZONES[-1])
        and days_left > MONTH_END_DAYS
    )
    if unlock_first:
        return ["suppress", "coordinates", "stronghold", "farm"]
    return ["coordinates", "stronghold", "suppress", "farm"]


def zones_due(day: int, days_left: int) -> int:
    """今天結束前應該壓制到幾個海域：從月初平均分配，重置前 MONTH_END_DAYS 天要滿 50 個."""
    total = SHOP_UNLOCK_ZONES[-1]
    usable = max(1, day + days_left - 1 - MONTH_END_DAYS)
    return min(total, -(-total * day // usable))


def boxes_allowed_today(suppressed: int | None, day: int, days_left: int) -> bool:
    """平均分配時今天可不可以動用補給箱：進度落後、讀不到進度，或快重置（座標會消失）才用."""
    return suppressed is None or days_left <= MONTH_END_DAYS or suppressed < zones_due(day, days_left)


def is_ap_refill_dialog(boxes: list[Any]) -> bool:
    """是否為行動力補充視窗（石油 / 能源補給箱 四選一）."""
    slots = [b for b in boxes if 395 <= b.cy <= 440 and text_matches(b.text, ("能源補給箱",))]
    return len(slots) >= 2 and any(b.norm_text == "使用" and b.cy >= 500 for b in boxes)


def ap_dialog_selected_box(boxes: list[Any]) -> bool:
    """說明列是否寫著「使用能源補給箱…恢復行動力」（選到石油時不成立）."""
    line = "".join(b.text for b in sorted(boxes, key=lambda b: b.cx) if 450 <= b.cy <= 490 and 300 <= b.cx <= 1000)
    return text_matches(line, ("能源補給箱",)) and not text_matches(line, ("石油",))


def read_ap_in_dialog(boxes: list[Any]) -> int | None:
    """補充視窗右上角目前的行動力."""
    for b in boxes:
        if 860 <= b.cx <= 1000 and 210 <= b.cy <= 250 and re.fullmatch(r"\d+", b.text.strip()):
            return int(b.text.strip())
    return None


def is_opsi_auto_running(img: np.ndarray) -> bool:
    """
    大世界地圖右側按鈕是否為「進行中」：自律尋敵由紅字變藍字，計劃作戰由白字變綠字。
    （實測停止時紅 216/藍 0/綠 0；進行中藍 801/綠 951 像素）
    """
    def count(y1: int, y2: int, h1: int, h2: int) -> int:
        hsv = cv2.cvtColor(img[y1:y2, 1182:1278], cv2.COLOR_BGR2HSV)
        return int(cv2.countNonZero(cv2.inRange(hsv, np.array([h1, 36, 151]), np.array([h2, 255, 255]))))

    if count(520, 556, 0, 12) >= 80:
        return False
    return count(520, 556, 91, 125) >= 300 or count(577, 613, 60, 90) >= 300


UNLIMITED_MINUTES = 12 * 60

HISTORY_FILE = LOGS_DIR / "opsi_history.csv"
HISTORY_COLUMNS = (
    "開始時間", "分鐘", "壓制前", "壓制後", "行動力前", "行動力後", "用掉補給箱", "黃幣前", "黃幣後", "日常任務", "隱秘", "深淵", "要塞",
)


def read_map_coins(boxes: list[Any]) -> int | None:
    """大世界地圖右上角的黃幣；讀不準回傳 None."""
    for b in boxes:
        m = re.fullmatch(r"(\d{1,7})\s*[+十]?", b.text.strip())
        if m and 1060 <= b.cx <= 1150 and b.cy <= 55:
            return int(m.group(1))
    return None


def append_history(row: dict[str, Any], path: Path = HISTORY_FILE) -> None:
    """每次執行記一列，方便回頭看打一個海域要多久、花多少行動力；寫不進去不影響執行."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            writer = csv.DictWriter(f, HISTORY_COLUMNS, restval="", extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({k: "" if v is None else v for k, v in row.items()})
    except OSError as e:
        logger.warning("大世界紀錄寫不進 %s：%s", path, e)

# 計劃作戰面板上會讓自律中途停下的選項：標題 -> (要勾的選項, 勾選框的 x)；勾選框在標題下方 35 像素
PANEL_OPTIONS = {
    "是否因神秘商人暫停": ("否", 526),
    "是否因塞壬裝置暫停": ("否", 526),
    "信標數據點數提示": ("關", 451),
    "自律時自動提交道具": ("開", 524),
}


def panel_option_checked(image: np.ndarray, x: int, y: int) -> bool:
    """面板勾選框是否打了綠勾."""
    hsv = cv2.cvtColor(image[max(0, y - 14):y + 14, max(0, x - 14):x + 14], cv2.COLOR_BGR2HSV)
    return int(np.count_nonzero(cv2.inRange(hsv, np.array([35, 120, 150]), np.array([75, 255, 255])))) >= 20


def nothing_in_view(boxes: list[Any]) -> bool:
    """遊戲提示「當前所選艦隊視野內無可自律事件，無法繼續自律尋敵」."""
    return any(text_matches(b.text, ("無可自律事件",)) for b in boxes)


def find_zone_exit(boxes: list[Any]) -> Any | None:
    """隱秘/深淵等特殊海域右下角的「退出」鈕；一般海域沒有這顆按鈕."""
    return next((b for b in boxes if b.norm_text == "退出" and b.cx >= 1130 and b.cy >= 640), None)


def special_zone_cleared(boxes: list[Any]) -> bool:
    """特殊海域的目標是否已變成「從塞壬特殊通行裝置離開…」（代表該打的都打完了）."""
    return any(text_matches(b.text, ("通行裝置離開",)) for b in boxes)


def find_exact_button(boxes: list[Any], names: tuple[str, ...], min_y: int = 0) -> Any | None:
    """找整格文字就是按鈕名稱的按鈕；避免把「當前沒有任務可以接取」這種句子當成按鈕."""
    wanted = {normalize_text(n) for n in names}
    return next((b for b in boxes if b.norm_text in wanted and b.cy >= min_y), None)


def find_port_icon(img: np.ndarray) -> tuple[int, int] | None:
    """在拉近的作戰總覽上找藍色港口圖示（藍白發光的堡壘；紅色的是不能停靠的港口）."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([104, 40, 200]), np.array([118, 150, 255]))
    mask[:110], mask[625:], mask[:, 1005:] = 0, 0, 0
    n, _, sizes, centers = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((9, 9), np.uint8)))
    best: tuple[int, int, int] | None = None
    for i in range(1, n):
        w, h, area = (int(sizes[i][k]) for k in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if 65 <= w <= 115 and 70 <= h <= 120 and area >= 3300 and (best is None or area > best[0]):
            best = (area, int(centers[i][0]), int(centers[i][1]))
    return (best[1], best[2]) if best else None


# 雷達上「?」的字形，用來找緊貼（或疊在）艦隊箭頭上的「?」
_RADAR_QUESTION_MARK = (
    "...........",
    "....####...",
    "...######..",
    ".####..###.",
    ".###....##.",
    "........##.",
    ".......###.",
    "......###..",
    ".....###...",
    ".....##....",
    ".....##....",
    "...........",
    ".....##....",
    "....###....",
    ".....##....",
    "...........",
)


def find_question_marks_near_fleet(white: np.ndarray, cx: int, cy: int) -> list[tuple[int, int]]:
    """
    雷達中央兩格內的「?」，回傳相對艦隊的格數。
    太近時「?」會和艦隊箭頭或十字線連在一起，只看大小分不出來，所以比對字形（實機 759 張圖：對的 ≥0.69）。
    """
    glyph = np.array([[255 if c == "#" else 0 for c in row] for row in _RADAR_QUESTION_MARK], np.float32)
    h, w = glyph.shape
    area = cv2.GaussianBlur(white[cy - 32 : cy + 33, cx - 32 : cx + 33].astype(np.float32), (3, 3), 0)
    score = cv2.matchTemplate(area, cv2.GaussianBlur(glyph, (3, 3), 0), cv2.TM_CCOEFF_NORMED)
    cells: list[tuple[int, int]] = []
    while True:
        _, best, _, (x, y) = cv2.minMaxLoc(score)
        if best < 0.65:
            return cells
        cell = (round((x + w // 2 - 32) / 11.7), round((y + h / 2 - 0.5 - 32) / 11.7))
        if cell != (0, 0) and cell not in cells:
            cells.append(cell)
        score[max(0, y - 8) : y + 9, max(0, x - 6) : x + 7] = -1


def read_radar_targets(img: np.ndarray) -> list[tuple[str, int, int]]:
    """
    右上雷達的目標，換算成相對艦隊的格數 (右為正, 下為正)。
    順序：任務目標（黃色「!」，太遠時會貼在雷達邊緣指示方向）→ 敵艦（紅）→ 補給箱（綠方塊）
    → 未知事件（白色「?」），同類由近到遠。
    """
    x1, y1, x2, y2 = 1060, 145, 1222, 308
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, np.array([0, 140, 150]), np.array([12, 255, 255])) | cv2.inRange(
        hsv, np.array([170, 140, 150]), np.array([180, 255, 255])
    )
    green = cv2.inRange(hsv, np.array([45, 120, 130]), np.array([82, 255, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 60, 255]))
    yellow = cv2.inRange(hsv, np.array([18, 120, 150]), np.array([35, 255, 255]))
    targets: list[tuple[str, int, int]] = []
    for kind, mask in (("任務目標", yellow), ("敵艦", red), ("補給箱", green), ("未知事件", white)):
        n, _, sizes, centers = cv2.connectedComponentsWithStats(mask)
        found = []
        for i in range(1, n):
            w, h, area = (int(sizes[i][k]) for k in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
            x, y = centers[i][0] + x1, centers[i][1] + y1
            if kind == "未知事件":
                # 排除刻度、虛線、十字線與艦隊箭頭，只留「?」大小的字形
                # （「?」可能剛好壓在十字線上，所以只排除中心的艦隊箭頭，不排除整條軸線）
                if not (6 <= w <= 12 and 8 <= h <= 17 and area >= 20 and np.hypot(x - 1141, y - 227) > 20):
                    continue
            elif area < 25:
                continue
            dx, dy = round((x - 1141) / 11.7), round((y - 227) / 11.7)
            if (dx, dy) != (0, 0):
                found.append((kind, dx, dy))
        if kind == "未知事件":
            for dx, dy in find_question_marks_near_fleet(mask, 1141 - x1, 227 - y1):
                if all(abs(dx - fx) + abs(dy - fy) > 1 for _, fx, fy in found):
                    found.append((kind, dx, dy))
        targets += sorted(found, key=lambda t: abs(t[1]) + abs(t[2]))
    return targets


def pick_step_toward(img: np.ndarray, enemy: tuple[int, int]) -> tuple[int, int] | None:
    """
    往目標方向、艦隊走得到的最遠一格的點擊位置；沒有可走的格子時回傳 None。
    走得到的格子是明亮的水藍色（實測亮度 180~217）；超出移動範圍的海面與地圖外的格子較暗（60~150）。
    """
    options = []
    for dx in range(-3, 4):
        for dy in range(-2, 3):
            if (dx, dy) == (0, 0):
                continue
            x, y = 640 + dx * 103, 360 + dy * 74
            if not (190 <= x <= 980 and 150 <= y <= 590):
                continue
            patch = cv2.cvtColor(img[y - 12:y + 12, x - 16:x + 16], cv2.COLOR_BGR2HSV)
            hue, sat, val = (float(np.median(patch[..., k])) for k in range(3))
            if not (85 <= hue <= 115 and 60 <= sat <= 160 and val >= 165):
                continue
            options.append((abs(enemy[0] - dx) + abs(enemy[1] - dy), abs(dx) + abs(dy), x, y))
    here = abs(enemy[0]) + abs(enemy[1])
    options = [o for o in options if o[0] < here]
    if not options:
        return None
    _, _, x, y = min(options)
    return x, y


# 儲物艙的座標道具：海域座標 → 隱秘海域、塞壬座標 → 深淵海域（也包含同名開頭的「座標記錄儀」）
COORDINATE_ITEMS = ("海域座標", "塞壬座標")


def find_boss_start(boxes: list[Any]) -> tuple[Any, int | None] | None:
    """塞壬旗艦情報頁的「開始戰鬥」鈕與剩餘血量百分比（同一排左邊有「撤退」才算）."""
    low = [b for b in boxes if b.cy >= 640]
    start = next((b for b in low if b.cx >= 1020 and text_matches(b.text, ("開始戰鬥",))), None)
    if start is None or not any(text_matches(b.text, ("撤退",)) for b in low):
        return None
    hp = next((m for b in boxes if 580 <= b.cy <= 640 and (m := re.fullmatch(r"(\d{1,3})/100", b.text.strip()))), None)
    return start, int(hp.group(1)) if hp else None


def read_repair_cost(boxes: list[Any]) -> int | None:
    """港口「修復所有艦船需要：」視窗上的黃幣數；不是這個視窗或看不清楚時回傳 None."""
    if not any(text_matches(b.text, ("修復所有艦船",)) for b in boxes):
        return None
    costs = [m for b in boxes if 340 <= b.cy <= 440 and (m := re.fullmatch(r"\D{0,2}(\d[\d,]*)", b.text.strip()))]
    return int(costs[0].group(1).replace(",", "")) if len(costs) == 1 else None


FLEET_NAMES = ("第一艦隊", "第二艦隊", "第三艦隊", "第四艦隊")


def is_fleet_wiped(img: np.ndarray) -> bool:
    """左側六個頭像是不是全都變暗、血條全空（整支艦隊大破）；頭像列收起來時回傳 False."""
    for i in range(6):
        y = 125 + 100 * i
        bar = cv2.cvtColor(img[y + 76 : y + 88, 36:104], cv2.COLOR_BGR2HSV)
        if cv2.inRange(bar, (20, 110, 120), (85, 255, 255)).any():
            return False
        icon = cv2.cvtColor(img[y + 18 : y + 72, 30:92], cv2.COLOR_BGR2HSV)
        if cv2.inRange(icon, (50, 70, 150), (85, 255, 255)).mean() / 255 < 0.02:  # 沒有扳手圖示
            return False
    return True


def find_retreat_button(boxes: list[Any]) -> tuple[int, int] | None:
    """旗艦沒打倒時，地圖上艦隊旁的「脫離」鈕（常和「行動中」併成一格，鈕在右端）."""
    hit = next(
        (b for b in boxes if text_matches(b.text, ("脫離",)) and 300 <= b.cx <= 1000 and 110 <= b.cy <= 620), None
    )
    return (hit.x2 - 38, hit.cy) if hit is not None else None


def is_abyssal_map(boxes: list[Any]) -> bool:
    """艦隊是否在深淵海域的地圖上（左上角海域名帶「深淵海域」；這裡沒有自律尋敵可用）."""
    return any(b.cy <= 60 and b.cx <= 420 and text_matches(b.text, ("深淵海域",)) for b in boxes)


Cell = tuple[int, int]


def find_path(here: Cell, target: Cell, blocked: set[Cell]) -> list[Cell]:
    """繞開已知走不通的格子到目標的最短路（不含起點）；還沒探過的格子先當作能走，沒有路時回傳空清單."""
    came: dict[Cell, Cell | None] = {here: None}
    queue = [here]
    for cell in queue:
        if cell == target:
            break
        for step in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            n = (cell[0] + step[0], cell[1] + step[1])
            if n in came or n in blocked or max(abs(n[0] - here[0]), abs(n[1] - here[1])) > 12:
                continue
            came[n] = cell
            queue.append(n)
    if target not in came or target == here:
        return []
    path = [target]
    while (prev := came[path[-1]]) is not None and prev != here:
        path.append(prev)
    return path[::-1]


def step_on_path(here: Cell, path: list[Cell], reach: int) -> Cell:
    """沿路徑這一步要走的位移：最多 reach 格，而且要在畫面點得到的範圍內."""
    best = path[0]
    for cell in path[:reach]:
        if abs(cell[0] - here[0]) > 3 or abs(cell[1] - here[1]) > 2:
            break
        best = cell
    return best[0] - here[0], best[1] - here[1]


def find_coordinate_slots(boxes: list[Any]) -> list[tuple[int, int]]:
    """儲物艙中「海域座標／塞壬座標」道具的圖示位置（相鄰品名會被 OCR 併成一個框，要拆回每一格）."""
    slots: list[tuple[int, int]] = []
    for b in boxes:
        if not text_matches(b.text, COORDINATE_ITEMS):
            continue
        for k in range(7):
            x = 205 + 159 * k
            if b.x1 - 10 <= x <= b.x2 + 10:
                slots.append((x, b.cy - 82))
    return slots


def read_coordinate_name(boxes: list[Any]) -> str | None:
    """座標道具說明視窗中的海域名稱."""
    for b in boxes:
        if 250 <= b.cy <= 300 and text_matches(b.text, COORDINATE_ITEMS):
            return re.split(r"[:：]", b.text, maxsplit=1)[-1].strip()
    return None


def is_siren_coordinate(boxes: list[Any]) -> bool:
    """說明視窗是不是「塞壬座標…」（深淵海域）."""
    return any(250 <= b.cy <= 300 and text_matches(b.text, ("塞壬座標",)) for b in boxes)


def read_zone_corrosion(boxes: list[Any]) -> int | None:
    """總覽海域卡片上的侵蝕等級."""
    for b in boxes:
        m = re.search(r"[侵蝕蚀等級级]{2,}\s*[:：]?\s*([1-6])$", b.text.strip()) if b.cx <= 640 else None
        if m:
            return int(m.group(1))
    return None


def read_board_missions(boxes: list[Any]) -> list[str]:
    """日常任務板上由上到下的任務名（每列「接受」鈕左上方那一行，不受中央提示文字影響）."""
    names: list[str] = []
    for btn in sorted((b for b in boxes if b.cx >= 1000 and b.norm_text == "接受"), key=lambda b: b.cy):
        row = [b for b in boxes if 200 <= b.cx <= 420 and 20 <= btn.cy - b.cy <= 45]
        names.append(re.sub(r"[^\u4e00-\u9fff]", "", row[0].text) if row else "")
    return names


def read_zone_lock(boxes: list[Any]) -> str | None:
    """海域卡片上的鎖定原因（例如「周邊海域未壓制」）；可進入時回傳 None."""
    card = [b for b in boxes if 390 <= b.cx <= 720 and 250 <= b.cy <= 340]
    reason = next((b.text for b in card if text_matches(b.text, ("未壓制", "解鎖", "無法進入"))), None)
    if reason:
        return reason
    return "海域鎖定中" if any("LOCKED" in b.text.upper() for b in card) else None


def read_info_missions(boxes: list[Any]) -> list[tuple[str, Any]]:
    """作戰情報清單：回傳 (任務名, 檢視按鈕)."""
    rows: list[tuple[str, Any]] = []
    for btn in sorted((b for b in boxes if b.cx >= 980 and b.norm_text in ("检视", "查看")), key=lambda b: b.cy):
        names = [b for b in boxes if 540 <= b.cx <= 760 and 5 <= btn.cy - b.cy <= 45]
        if names:
            rows.append((min(names, key=lambda b: b.cy).text.strip(), btn))
    return rows


def key_missions(rows: list[tuple[str, Any]]) -> list[tuple[str, str, Any]]:
    """替每列任務加上識別碼「中文名#同名的第幾個」：同名不同等級的任務，一個被鎖時另一個仍要試."""
    seen: dict[str, int] = {}
    out: list[tuple[str, str, Any]] = []
    for name, btn in rows:
        key = mission_key(name)
        out.append((f"{key}#{seen.get(key, 0)}", name, btn))
        seen[key] = seen.get(key, 0) + 1
    return out


def is_manual_mission(name: str) -> bool:
    """
    不適合自律去做的任務：要交出黃幣或物資的，以及每月魔王「仲裁機關」（需要專門配隊）。
    艦隊演習是在港口近海打友軍艦隊，可以自律。
    """
    return text_matches(name, ("補給兌換", "物資交付", "仲裁機關"))


def is_coin_mission(name: str) -> bool:
    """交出黃幣（作戰補給憑證）就完成的任務，沒開「submit_coin_missions」時不接，免得占住任務欄位."""
    return text_matches(name, ("補給兌換", "塞壬研究"))


def is_submit_dialog(boxes: list[Any]) -> bool:
    return any(text_matches(b.text, ("是否提交以下物品",)) for b in boxes)


def submitted_currency(boxes: list[Any]) -> str | None:
    """提交視窗只要交一種貨幣時回傳 "coin"（黃，作戰補給憑證）或 "token"（紫，特別兌換憑證），其他物品一律 None."""
    names = [b for b in boxes if 340 <= b.cx <= 940 and 348 <= b.cy <= 470]
    if len(names) != 1:
        return None
    kinds = (("coin", ("作戰補給憑證",)), ("token", ("特別兌換憑證",)))
    return next((kind for kind, kws in kinds if text_matches(names[0].text, kws)), None)


def mission_key(name: str) -> str:
    """
    用來記住試過哪些任務：後面的羅馬數字每次辨識都不太一樣，只取中文部分。
    檔案任務例外：141-3、141-4 是不同關卡，打完一關會接著出現下一關，要保留關卡編號。
    """
    key = re.sub(r"[^\u4e00-\u9fff]", "", normalize_text(name))
    stage = re.search(r"(\d{3})\D*(\d)", name) if text_matches(name, ("檔案任務",)) else None
    return f"{key}{stage[1]}-{stage[2]}" if stage else key


def mission_kind(name: str) -> str | None:
    """任務名稱 → 設定裡的種類代號；不認識的回傳 None."""
    return next((m["id"] for m in OPSI_MISSION_ITEMS if text_matches(name, (m["keyword"],))), None)


def mission_rank(name: str, cfg: dict[str, Any]) -> int:
    """這個任務排第幾（越小越先做），照玩家的 mission_priority；清單沒列到的種類依預設順序接在後面."""
    order = [k for k in cfg.get("mission_priority") or [] if k in DEFAULT_OPSI_MISSION_ORDER]
    order += [k for k in DEFAULT_OPSI_MISSION_ORDER if k not in order]
    kind = mission_kind(name)
    return 2 * order.index(kind) if kind else len(order)  # 不認識的任務排中間


def is_mission_wanted(name: str, cfg: dict[str, Any]) -> bool:
    """玩家沒有關掉、而且程式做得來的任務."""
    if mission_kind(name) in (cfg.get("mission_disabled") or []):
        return False
    if is_coin_mission(name):
        return bool(cfg.get("submit_coin_missions", False))
    if mission_kind(name) == "sea_explore":  # 要交特別兌換憑證；不肯交就不接，免得占住任務欄位
        return int(cfg.get("max_token_submission", 0)) > 0
    return not is_manual_mission(name)


STAGE_NAMES = {"suppress": "壓制新海域", "coordinates": "隱秘/深淵座標", "stronghold": "塞壬要塞", "farm": "刷安全海域"}


class OperationSirenTask(BaseTask):
    """大型作戰自動化狀態機（裝備研發素材最佳化版）."""

    task_id = "opsi"
    display_name = "大型作戰（大世界）"

    def __init__(self, nav, config: dict[str, Any]) -> None:
        super().__init__(nav, config)
        self._deadline: float = 0.0
        self._mission_deadline: float = float("inf")
        self._home_fleet: str | None = None  # 深淵接力前原本使用的艦隊，有值代表換過艦隊還沒換回來
        self._tuned_panels: set[str] = set()
        self._boxes_empty = False  # 這次執行已經把補給箱用完（不必每輪都再打開視窗確認）
        self._saving_boxes = False  # 進度已經夠了，把補給箱留到之後（不是真的沒有行動力可補）
        self._pace = False  # 平均分配到整個月時，用補給箱追上進度就停用
        self._until_ap_empty = False  # 不限時間與輪數，打到行動力用完
        self._interruptions = 0  # 自律被彈窗或其他頁面打斷、需要重新啟動的次數
        self._was_interrupted = False
        self._ap_exhausted: bool = False
        self._stuck_in_zone = False  # 困在還沒打完、離開就不能再進去的特殊海域
        self._locked_zones: int = 0  # 因周邊海域未壓制等原因進不去的次數
        self._ap_refill_error: bool = False  # 補充操作本身出錯（不是真的沒箱子）

    def _missions_out_of_time(self) -> bool:
        return self._time_exceeded() or time.time() > self._mission_deadline

    def _can_go_on(self) -> bool:
        return not (self._time_exceeded() or self._ap_exhausted or self._stuck_in_zone)

    def _time_exceeded(self) -> bool:
        return time.time() >= self._deadline

    def run(self) -> TaskResult:
        cfg: dict[str, Any] = self.config.get("opsi", {})
        if not cfg.get("enabled", True):
            return TaskResult(self.display_name, True, "設定已停用，略過大型作戰")

        max_minutes = int(cfg.get("max_runtime_minutes", 45))
        self._until_ap_empty = max_minutes <= 0
        # 不限時間時仍留 12 小時的保險，避免遇到沒見過的狀況而整天停不下來
        max_minutes = UNLIMITED_MINUTES if self._until_ap_empty else max(5, max_minutes)
        self._deadline = time.time() + max_minutes * 60
        until_claim = seconds_to_daily_reset() - RESET_MARGIN_SEC
        pause_at: float | None = None
        if self._until_ap_empty and until_claim > 600:  # 剩不到 10 分鐘就不中斷了，之前的獎勵引擎已經先領過
            self._deadline = pause_at = min(self._deadline, time.time() + until_claim)
        self._ap_exhausted = False
        self._stuck_in_zone = False
        self._locked_zones = 0
        self._ap_refill_error = False

        logger.info("開始執行【大型作戰（裝備研發素材優先模式）】，%s",
                    "打到行動力用完為止" if self._until_ap_empty else f"最長執行時間：{max_minutes} 分鐘")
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

        began = time.time()
        # 0. 若目前海域正在自律尋敵/計劃作戰中，先接手等待跑完
        self._clear_current_zone_if_active(cfg, stats)
        if not self._finish_special_zone(cfg, stats):
            self.nav.return_to_main()
            return TaskResult(
                self.display_name, False,
                "艦隊停在還沒打完的特殊海域（離開後不能再進去），請手動打完或自行退出後再執行",
            )

        self._recover_fleets(cfg, stats)

        # 1. 看清楚這個月的進度；月初先解除海域移動限制，再使用適性樣本（拉高適性避免高侵蝕翻車）
        ap_start, coins_start = self._read_resources()
        suppressed = None if self._time_exceeded() else self._read_suppressed()
        if suppressed is not None and suppressed < 10:
            shop = OpsiShopTask(self.nav, self.config)
            if not self.config.get("opsi_shop", {}).get("auto_buy_campaign_logger", False):
                logger.info("提醒：月初用 5000 石油換「戰役訊息記錄儀」並使用，計劃作戰才能一路壓制新海域（設定裡可開啟自動兌換）")
            elif not self._time_exceeded() and not shop.use_campaign_logger():  # 先用掉手上已有的
                shop.buy_campaign_logger()
        if cfg.get("auto_use_tuning_items", True) and not self._time_exceeded():
            stats["tuning_used"] = self._use_storage_tuning_items()

        # 2. 依進度決定日常任務之後先做什麼
        stages = plan_stages(suppressed, days_to_reset(), str(cfg.get("strategy", "auto")))
        logger.info("離重置還有 %d 天，日常任務之後的順序：%s", days_to_reset(), " → ".join(STAGE_NAMES[s] for s in stages))
        # 平均分到整個月：今天的進度夠了就把補給箱留著，只用自然恢復的行動力
        self._pace = bool(cfg.get("spread_over_month", True)) and cfg.get("auto_use_ap_box", True)
        if self._pace:
            cfg = self._pace_boxes(cfg, suppressed)
        # 任務會吃掉大半時間；還要壓制海域時，至少留一半以上的時間給它
        share = 0.5 if stages[0] == "suppress" else 0.6
        self._mission_deadline = time.time() + max(0.0, self._deadline - time.time()) * share

        # 3. 港口補給商店搶購裝備研發素材 ＋ 情報每日任務接取/領取/前往（每天都有，獎勵好又省行動力，一律先做）
        if cfg.get("port_missions", True) and not self._time_exceeded():
            port_acts, daily_done = self._run_port_missions_and_shop(cfg, stats)
            stats["port_actions"] = port_acts
            stats["daily_missions"] = daily_done

        # 4. 依進度安排其餘項目；行動力用完時，用黃幣買補給箱再接著打
        self._run_stages(stages, cfg, stats)
        if self._ap_exhausted and not self._stuck_in_zone and self._restock_ap(cfg, stats):
            self._run_stages(stages, cfg, stats)

        after = self._read_suppressed() if stats["strategic_loops"] and not self._stuck_in_zone else suppressed
        ap_end, coins_end = self._read_resources()
        append_history({
            "開始時間": f"{datetime.fromtimestamp(began):%Y-%m-%d %H:%M}", "分鐘": round((time.time() - began) / 60, 1),
            "壓制前": suppressed, "壓制後": after, "行動力前": ap_start, "行動力後": ap_end,
            "用掉補給箱": stats["ap_boxes_used"], "黃幣前": coins_start, "黃幣後": coins_end,
            "日常任務": stats["daily_missions"], "隱秘": stats["obscure_cleared"], "深淵": stats["abyssal_cleared"],
            "要塞": stats["stronghold_cleared"],
        })
        self.nav.return_to_main()
        total_actions = sum(stats.values())
        summary = (
            f"大型作戰完成：港口/商店 {stats['port_actions']}、每日任務 {stats['daily_missions']}、"
            f"隱秘 {stats['obscure_cleared']}、深淵 {stats['abyssal_cleared']}、"
            f"要塞 {stats['stronghold_cleared']}、計劃/安全刷圖 {stats['strategic_loops']} 輪"
        )
        if after is not None:
            summary += f"；{describe_unlock(after)}"
            if suppressed is not None and after > suppressed:
                summary += f"（這次多壓制 {after - suppressed} 個）"
        did_work = any(v for k, v in stats.items() if k != "ap_boxes_used")
        paused = pause_at is not None and self._time_exceeded() and not self._ap_exhausted and not self._stuck_in_zone
        if paused:
            summary += "（快換日了，先回去領任務獎勵再接著打）"
        ran_out = self._ap_exhausted and not self._ap_refill_error
        if ran_out:
            summary += "（今天的進度已達標，補給箱留著）" if self._saving_boxes else "（行動力已用完）"
        elif not did_work:
            summary = "大型作戰：這次沒有完成任何一項（不是行動力不足），請看日誌"
        if self._stuck_in_zone:
            summary += "（艦隊還停在沒打完的特殊海域，下次會先接著打）"
        logger.info(summary)
        return TaskResult(
            name=self.display_name,
            success=did_work or ran_out,
            summary=summary,
            actions=total_actions,
            details={**stats, "paused_for_reset": paused},
        )

    def _run_stages(self, stages: list[str], cfg: dict[str, Any], stats: dict[str, int]) -> None:
        for stage in stages:
            if not self._can_go_on():
                return
            if stage == "coordinates" and (cfg.get("clear_obscure_zones", True) or cfg.get("clear_abyssal_zones", True)):
                self._clear_coordinate_zones(cfg, stats)
            elif stage == "stronghold" and cfg.get("clear_stronghold", True):
                stats["stronghold_cleared"] += self._clear_strongholds(cfg, stats)
            elif stage == "suppress" and cfg.get("use_strategic_search", True):
                rounds = 0
                if self._ap_for_sweep(cfg, stats):
                    rounds = self._run_strategic_rounds(cfg, stats, ["普通海域"])
                stats["strategic_loops"] += rounds
                self._retry_locked_zones(rounds, cfg, stats)
            elif stage == "farm" and (cfg.get("use_strategic_search", True) or cfg.get("farm_safe_zone", True)):
                stats["strategic_loops"] += self._run_strategic_and_safe_farming(cfg, stats)

    def _retry_locked_zones(self, rounds: int, cfg: dict[str, Any], stats: dict[str, int]) -> None:
        """剛壓制了新的海域，先前被「周邊海域未壓制」擋住的任務與座標可能解鎖了，再試一次."""
        if not rounds or not self._locked_zones or not self._can_go_on():
            return
        logger.info("回頭檢查先前鎖定的 %d 個海域", self._locked_zones)
        self._locked_zones = 0
        self._mission_deadline = self._deadline
        if cfg.get("port_missions", True):
            claimed, done = self._run_daily_missions(cfg, stats)
            stats["port_actions"] += claimed
            stats["daily_missions"] += done
        if self._can_go_on():
            self._clear_coordinate_zones(cfg, stats)

    def _read_resources(self) -> tuple[int | None, int | None]:
        """地圖上的行動力與黃幣，只用來記錄."""
        if not self._ensure_opsi_hud():
            return None, None
        img, boxes, _ = self.nav.look()
        return self._read_ap(img), read_map_coins(boxes)

    def _pace_boxes(self, cfg: dict[str, Any], suppressed: int | None) -> dict[str, Any]:
        """依月進度決定今天能不能用補給箱，回傳這次要用的設定（不改玩家的設定檔）."""
        day, left = date.today().day, days_to_reset()
        allowed = boxes_allowed_today(suppressed, day, left)
        if suppressed is not None:
            logger.info(
                "每月平均進度：今天應壓制到 %d 個，目前 %d 個，補給箱%s",
                zones_due(day, left), suppressed, "可以使用" if allowed else "留著，只用自然恢復的行動力",
            )
        self._saving_boxes = not allowed
        return {**cfg, "auto_use_ap_box": allowed}

    def _read_suppressed(self) -> int | None:
        """打開「情報」看壓制統計；讀不到時回傳 None，照還沒全開處理."""
        if not self._open_from_hud("情報", Screen.OPSI_INFO):
            return None
        _, boxes, _ = self.nav.look()
        count = read_suppressed_zones(boxes)
        self._ensure_opsi_hud()
        logger.info("大世界進度：%s", describe_unlock(count) if count is not None else "讀不到壓制統計")
        return count

    def _restock_ap(self, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """
        行動力和補給箱都用完時，到港口用黃幣買能源補給箱（50 黃幣 = 1 點行動力），買到就能繼續壓制。
        只在玩家同意自動用箱、掃貨清單有勾補給箱、而且時間還夠時才去；一次執行最多補一次貨。
        """
        shop_cfg = self.config.get("opsi_shop", {})
        if self._saving_boxes or self._ap_refill_error or not cfg.get("auto_use_ap_box", True) or int(cfg.get("ap_box_min_reserve", 0)) > 0:
            return False
        if not wants_ap_boxes(shop_cfg) or self._deadline - time.time() < 600:
            return False
        logger.info("行動力用完了，到港口用黃幣買能源補給箱")
        self._ap_exhausted = False  # 前往港口不花行動力
        if not self._travel_to_port("利物浦", cfg, stats) and not self._travel_to_port("紐約", cfg, stats):
            self._ap_exhausted = True
            return False
        bought = OpsiShopTask(self.nav, self.config).buy_ap_boxes()
        self._boxes_empty = not bought
        stats["port_actions"] += bought
        self._ap_exhausted = not bought or not self._ensure_ap(MIN_USEFUL_AP, cfg, stats)
        return not self._ap_exhausted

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
        """確認目前是大世界地圖主 HUD（作戰總覽也有『作戰情報』字樣，不能只數關鍵字）."""
        scanned = boxes if boxes is not None else self.vision.ocr.scan(img)
        return classify_screen(scanned).screen is Screen.OPSI_MAP

    def _ensure_opsi_hud(self, max_steps: int = 6) -> bool:
        """確保從港口內部、儲物艙、情報或作戰總覽退回大世界地圖 HUD."""
        for _ in range(max_steps):
            img = self.nav.capture()
            boxes = self.vision.ocr.scan(img)
            if self._is_in_opsi_hud(img, boxes):
                return True
            # 戰鬥中左上角是自律開關、不是返回鍵，要等戰鬥結束再退
            if classify_screen(boxes).screen is Screen.BATTLE:
                self.nav.wait_out_battle(boxes)
                continue
            if any("LOADING" in b.text.upper() for b in boxes):
                self.device.sleep(2.0)
                continue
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
            if classify_screen(boxes).is_dialog and self.nav.cancel_dialog(img, boxes):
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
                # 最上方一列是貨幣，旁邊的「+」常被讀成 X，不能當關閉鈕
                if b.norm_text in ("x", "×", "✕") and b.cx >= 850 and 60 <= b.cy <= 220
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

        # 劇情選項：只認得「解除塞壬封鎖裝置」（深淵閘門）才選確認，其他一律選離開
        choices = read_story_choices(img, boxes)
        if choices:
            gate = any(text_matches(b.text, ("封鎖裝置",)) for b in boxes)
            pick = find_exact_button(choices, ("確認",) if gate else ("離開",))
            if pick is not None:
                self.device.tap(pick.cx, pick.cy, label="解除塞壬封鎖裝置" if gate else "離開劇情選項")
                self.device.sleep(1.5)
                return True
            logger.warning("大世界出現看不懂的選項：%s", "、".join(b.text for b in choices))

        # 行動力不足提示，或已經是行動力補充視窗
        if is_ap_refill_dialog(boxes) or self.vision.ocr.find_first(img, KW["ap_empty"], boxes=boxes) is not None:
            opsi_cfg = cfg if cfg is not None else self.config.get("opsi", {})
            if not opsi_cfg.get("auto_use_ap_box", True):
                logger.info("行動力不足且未開啟自動補箱，結束本次大世界循環")
                self._ap_exhausted = True
                self.nav.cancel_dialog(img, boxes)
                return True
            if not is_ap_refill_dialog(boxes):
                conf = find_confirm_button(boxes, ROI_REGIONS["dialog_buttons"])
                if conf is None:
                    self._ap_exhausted = True
                    self.nav.cancel_dialog(img, boxes)
                    return True
                self.device.tap(conf.cx, conf.cy, label="開啟行動力補充")
                self.device.sleep(1.3)
            if self._use_ap_box_in_dialog(opsi_cfg):
                if stats is not None:
                    stats["ap_boxes_used"] += 1
            else:
                self._ap_exhausted = True
            return True

        # 「座標數據已滿，是否立即解析？」按確定會離開大世界跳到 META 頁面，一律取消（META 由支援任務處理）
        if any(text_matches(b.text, ("座標數據", "進行解析")) for b in boxes) and self.nav.cancel_dialog(img, boxes):
            logger.info("META 座標數據已滿：先不解析，繼續大型作戰")
            self._was_interrupted = True
            return True

        # 探索事件/裝置/貓點/TB 確認對話框
        if self.vision.ocr.find_first(
            img,
            ("是否調查", "是否啟動", "啟動裝置", "離開當前海域", "異常海域", "搜救", "繼續探索"),
            boxes=boxes,
        ) is not None:
            conf = find_confirm_button(boxes, ROI_REGIONS["dialog_buttons"])
            if conf:
                self.device.tap(conf.cx, conf.cy, label="確認大世界事件")
                return True

        return False

    def _read_ap_box_count(self, img: np.ndarray, x: int, boxes: list[Any] | None = None) -> int | None:
        """讀補充視窗中某一格右下角的庫存數字：整頁辨識有讀到就用，否則放大重讀（換倍率再試）."""
        for b in boxes or []:
            if x - 20 <= b.cx <= x + 62 and 360 <= b.cy <= 392 and re.fullmatch(r"\d+", b.text.strip()):
                return int(b.text.strip())
        crop = img[362:392, x - 20:x + 58]
        # 直接放大常把「47」截成「4」；只留白色數字再放大，實機 28 張全對
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([180, 70, 255]))
        clean = cv2.cvtColor(cv2.bitwise_not(white), cv2.COLOR_GRAY2BGR)
        for scale in (4, 3):
            big = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            big = cv2.copyMakeBorder(big, 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for b in self.vision.ocr.scan(big, min_confidence=0.6):
                if re.fullmatch(r"\d+", b.text.strip()):
                    return int(b.text.strip())
        for scale in (4, 3, 2):
            big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            big = cv2.copyMakeBorder(big, 40, 40, 60, 60, cv2.BORDER_REPLICATE)
            for b in self.vision.ocr.scan(big, min_confidence=0.6):
                if re.fullmatch(r"\d+", b.text.strip()):
                    return int(b.text.strip())
        return None

    def _use_ap_box_in_dialog(self, cfg: dict[str, Any] | None = None, target: int = 0) -> int:
        """
        在行動力補充視窗使用能源補給箱（一箱；有 target 時在同一個視窗連續用到夠為止），回傳用掉的箱數。
        每用一箱都以行動力數字變多來確認真的補到。
        視窗第一格是石油：只有說明文字寫明「使用能源補給箱」時才按使用，絕不燒石油。
        """
        reserve = max(0, int((cfg or {}).get("ap_box_min_reserve", 0)))
        img, boxes, _ = self.nav.look()
        if not is_ap_refill_dialog(boxes):
            logger.warning("沒有出現行動力補充視窗，不進行補充")
            self._ap_refill_error = True
            return 0
        before = read_ap_in_dialog(boxes)
        if before is None:
            logger.warning("補充視窗讀不到目前行動力，不使用補給箱")
            self._ap_refill_error = True
            self.nav.cancel_dialog(img, boxes)
            return 0
        used = 0
        for x in [x for x in AP_BOX_SLOTS_X for _ in range(10)]:
            if used and before >= target:
                break
            count = self._read_ap_box_count(img, x, boxes)
            if count is None or count <= reserve:
                continue
            self.device.tap(x, 330, label="選擇能源補給箱")
            self.device.sleep(0.8)
            img, boxes, _ = self.nav.look()
            if detect_dialog_gem_danger(img, boxes, self.vision) is not None:
                break
            use_btn = next(
                (b for b in boxes if b.norm_text == "使用" and 640 <= b.cx <= 1000 and 500 <= b.cy <= 620), None
            )
            if use_btn is None or not ap_dialog_selected_box(boxes):
                logger.warning("行動力補充視窗選中的不是能源補給箱，不按使用")
                continue
            self.device.tap(use_btn.cx, use_btn.cy, label="使用能源補給箱")
            self.device.sleep(1.5)
            img, boxes, state = self.nav.look()
            if state.screen is Screen.REWARD:
                self.device.tap(*POS["safe_blank"], label="關閉補箱提示")
                self.device.sleep(1.0)
                img, boxes, _ = self.nav.look()
            after = read_ap_in_dialog(boxes) if is_ap_refill_dialog(boxes) else self._read_ap(img)
            if after is not None and after > before:
                logger.info("已使用能源補給箱：行動力 %d → %d（原有 %d 箱）", before, after, count)
                used += 1
                before = after
                if is_ap_refill_dialog(boxes):
                    continue
            else:
                logger.warning("按了使用能源補給箱，但行動力沒有增加（%s → %s）", before, after)
                self._ap_refill_error = not used
            break
        if not used and not self._ap_refill_error:
            logger.info("沒有可用的能源補給箱（保留 %d 箱）", reserve)
        img, boxes, _ = self.nav.look()
        if is_ap_refill_dialog(boxes):
            self.nav.cancel_dialog(img, boxes)
            self.device.sleep(1.0)
        return used

    def _read_ap(self, img: np.ndarray) -> int | None:
        """
        讀地圖上方的行動力。只接受整串都是數字的結果：曾把「191」讀成「19K」，
        若只取前面的數字會變成 19 而白白用掉補給箱。讀不準時回傳 None。
        """
        x1, y1, x2, y2 = ROI_REGIONS["opsi_ap_roi"]  # 不含右邊的「+」圖示，混進來就容易讀錯
        big = cv2.resize(img[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        big = cv2.copyMakeBorder(big, 20, 20, 40, 40, cv2.BORDER_REPLICATE)
        for b in self.vision.ocr.scan(big, min_confidence=0.4):
            m = re.fullmatch(r"(\d{1,4})\s*\+?", b.text.strip())
            if m:
                return int(m.group(1))
        return None

    def _ap_for_sweep(self, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """計劃作戰前一次補夠，讓遊戲連續打好幾個海域；沒有箱子可用時，夠打一個海域就照打."""
        if cfg.get("auto_use_ap_box", True) and not self._boxes_empty:
            if self._ensure_ap(SWEEP_MIN_AP, cfg, stats, SWEEP_TOP_UP_AP):
                return True
            if self._ap_exhausted:
                return False
            self._boxes_empty = True
        return self._ensure_ap(MIN_USEFUL_AP, cfg, stats)

    def _ensure_ap(self, min_needed: int, cfg: dict[str, Any], stats: dict[str, int], top_up: int = 0) -> bool:
        """確認行動力達到需求；不夠就用補給箱補到夠為止（top_up：既然要補，就順便補到這麼多）."""
        for _ in range(12):
            if not self._ensure_opsi_hud():
                logger.warning("無法回到大世界地圖，讀不到行動力")
                return False
            ap_val = self._read_ap(self.nav.capture())
            if ap_val is not None and ap_val >= min_needed:
                return True
            # 地圖上的數字很小、可能讀錯：動用補給箱前，一律以補充視窗裡的數字為準
            self.device.tap(*POS["opsi_ap_plus"], label="開啟行動力視窗核對")
            self.device.sleep(1.8)
            img, boxes, _ = self.nav.look()
            exact = read_ap_in_dialog(boxes) if is_ap_refill_dialog(boxes) else None
            if exact is None or exact >= min_needed or not cfg.get("auto_use_ap_box", True):
                if is_ap_refill_dialog(boxes):
                    self.nav.cancel_dialog(img, boxes)
                    self.device.sleep(1.0)
            if exact is None:
                logger.warning("讀不到目前行動力，不進行需要行動力的操作")
                return False
            if exact >= min_needed:
                return True
            ap_val = exact
            if not cfg.get("auto_use_ap_box", True):
                logger.info("行動力 %d 低於需求 %d，且停用自動補箱", ap_val, min_needed)
                self._ap_exhausted = ap_val < MIN_USEFUL_AP  # 不夠打要塞，不代表不能壓制海域
                return False
            logger.info("行動力不足（%d < %d），使用能源補給箱", ap_val, min_needed)
            used = self._use_ap_box_in_dialog(cfg, max(min_needed, top_up))
            if not used:
                self._ap_exhausted = ap_val < MIN_USEFUL_AP
                return False
            stats["ap_boxes_used"] += used
        return False

    def _clear_current_zone_if_active(self, cfg: dict[str, Any], stats: dict[str, int]) -> None:
        if is_opsi_auto_running(self.nav.capture()):
            logger.info("偵測到目前海域正在自律尋敵/計劃作戰中，接手等待完成...")
            self._wait_auto_search_complete(timeout_sec=360, cfg=cfg, stats=stats)

    # ------------------------------------------------------------------
    # 1. 儲物艙自動使用「適性樣本 / 戰役資訊記錄儀」
    # ------------------------------------------------------------------
    def _use_storage_tuning_items(self) -> int:
        logger.info("【大型作戰】檢查儲物艙適性樣本（拉高適性以穩刷高侵蝕素材）...")
        if not self._open_from_hud("儲物艙", Screen.OPSI_CARGO):
            return 0
        used = 0
        for _ in range(4):
            img, boxes, state = self.nav.look()
            if state.screen is not Screen.OPSI_CARGO:
                break
            item = self.vision.ocr.find_first(img, KW["opsi_tuning_item"], boxes=boxes)
            if item is None:
                break
            logger.info("查看儲物艙適性/資訊道具：%s", item.text)
            self.device.tap(item.cx, item.cy - 82, label="選取適性樣本")
            self.device.sleep(1.5)
            img, boxes, state = self.nav.look()
            use = find_exact_button(boxes, ("使用", "使用1個"), min_y=440)
            if not state.is_dialog or use is None or detect_dialog_gem_danger(img, boxes, self.vision) is not None:
                self.nav.cancel_dialog(img, boxes)
                break
            self.device.tap(use.cx, use.cy, label="使用適性樣本")
            self.device.sleep(1.5)
            used += 1
            img, boxes, state = self.nav.look()
            if state.screen is Screen.REWARD:
                self.device.tap(*POS["safe_blank"], label="關閉使用提示")
            elif state.is_dialog:
                self.nav.cancel_dialog(img, boxes)
            self.device.sleep(1.0)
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

            self._repair_in_port(cfg)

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
                    btn = find_exact_button(m_boxes, ("全部接取", "接取", "接受", "領取", "提交"))
                    if btn is None:
                        break
                    self.device.tap(btn.cx, btn.cy, label=f"港口任務-{btn.text}")
                    self.device.sleep(1.1)
                    self.device.tap(*POS["safe_blank"], label="關閉港口任務彈窗")
                    port_actions += 1
                self.device.tap(*POS["top_back"], label="返回港口主選單")
                self.device.sleep(1.2)

            # 港口補給商店：與「大世界裝備研發掃貨」共用同一套清單與購買確認
            shop_cfg = self.config.get("opsi_shop", {})
            if shop_cfg.get("enabled", True):
                port_actions += OpsiShopTask(self.nav, self.config).sweep_from_port_menu("目前港口", shop_cfg)

            # 關鍵修正：必定安全退出港口回到大世界地圖 HUD！
            self._ensure_opsi_hud()

        # Step B: 日常任務
        claimed, done = self._run_daily_missions(cfg, stats)
        return port_actions + claimed, daily_missions_done + done

    def _run_daily_missions(self, cfg: dict[str, Any], stats: dict[str, int]) -> tuple[int, int]:
        """
        日常任務板全部接受（免費），再從「情報」逐一檢視、前往完成；回傳 (接受與領取數, 完成數)。
        手上任務有上限，完成一批後要再回來接下一批。
        """
        actions = finished = 0
        for _ in range(3):
            actions += self._accept_daily_missions(cfg)
            claimed, done = self._run_info_missions(cfg, stats)
            actions += claimed
            finished += done
            if done == 0 or self._missions_out_of_time() or self._ap_exhausted:
                break
        return actions, finished

    def _open_from_hud(self, name: str, expected: Screen) -> bool:
        """從大世界地圖點底部按鈕並確認真的打開該頁（按鈕位置會隨海域改變，不用固定座標）."""
        if not self._ensure_opsi_hud():
            return False
        img, boxes, _ = self.nav.look()
        hit = self.vision.ocr.find_first(img, name, roi=ROI_REGIONS["opsi_bottom_menu"], boxes=boxes)
        if hit is None:
            logger.warning("大世界地圖上找不到「%s」按鈕", name)
            return False
        return self.nav.tap_and_expect((hit.cx, hit.cy), {expected}, label=f"開啟{name}") is not None

    def _accept_daily_missions(self, cfg: dict[str, Any]) -> int:
        """把日常任務板上能接的任務都接受；清單沒有變化就停止，不重複點."""
        if not self._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW):
            return 0
        img, boxes, _ = self.nav.look()
        board = self.vision.ocr.find_first(img, "日常任務板", roi=(1040, 640, 1280, 718), boxes=boxes)
        if board is None or self.nav.tap_and_expect((board.cx, board.cy), {Screen.OPSI_DAILY}, label="日常任務板") is None:
            self._ensure_opsi_hud()
            return 0
        accepted = 0
        for _ in range(12):
            img, boxes, state = self.nav.look()
            if state.screen is Screen.REWARD:
                self.device.tap(*POS["safe_blank"], label="關閉提示")
                self.device.sleep(1.0)
                continue
            if state.is_dialog:
                if self.nav.confirm_dialogs("接受任務") != "confirmed":
                    break
                continue
            if state.screen is not Screen.OPSI_DAILY:
                break
            buttons = sorted((b for b in boxes if b.cx >= 1000 and b.norm_text == "接受"), key=lambda b: b.cy)
            if not buttons:
                break
            before = read_board_missions(boxes)
            # 手上任務有上限：做不了的不接，獎勵好的先接
            doable = [i for i in range(min(len(buttons), len(before))) if is_mission_wanted(before[i], cfg)]
            if not doable:
                logger.info("任務板剩下的是設定不做、要交物資或需要手動的任務，不接")
                break
            best = min(doable, key=lambda i: (mission_rank(before[i], cfg), i))
            self.device.tap(buttons[best].cx, buttons[best].cy, label=f"接受日常任務-{before[best]}")
            self.device.sleep(1.8)
            _, boxes, state = self.nav.look()
            if any(text_matches(b.text, ("領取上限", "接受上限")) for b in boxes):
                logger.info("手上的任務已達上限，先完成現有任務再來接")
                break
            if state.screen is Screen.OPSI_DAILY and read_board_missions(boxes) == before:
                logger.warning("點了接受但任務板沒有變化，停止接任務")
                break
            accepted += 1
        logger.info("日常任務板：接受 %d 個任務", accepted)
        self._ensure_opsi_hud()
        return accepted

    def _run_info_missions(self, cfg: dict[str, Any], stats: dict[str, int]) -> tuple[int, int]:
        """「情報」清單：先領已完成的獎勵，再逐一檢視並前往完成；回傳 (領取數, 完成數)."""
        claimed = done = 0
        tried: set[str] = set()
        repeats: dict[str, int] = {}
        refused = 0  # 清單最上面有幾個「領取」要交東西而沒交，之後跳過它們
        while not self._missions_out_of_time() and not self._ap_exhausted and len(tried) < 12:
            if not self._open_from_hud("情報", Screen.OPSI_INFO):
                break
            for _ in range(14):
                img, boxes, state = self.nav.look()
                if state.screen is Screen.REWARD:
                    self.device.tap(*POS["safe_blank"], label="關閉獎勵")
                    self.device.sleep(1.0)
                    continue
                if state.is_dialog:
                    if not self._submit_mission_coins(img, boxes, cfg):
                        refused += 1
                        claimed -= 1
                    continue
                claims = sorted(
                    (b for b in boxes if b.cx >= 980 and b.norm_text in ("领取", "完成", "提交")), key=lambda b: b.cy
                )
                if state.screen is not Screen.OPSI_INFO or len(claims) <= refused:
                    break
                claim = claims[refused]
                self.device.tap(claim.cx, claim.cy, label="領取任務獎勵")
                self.device.sleep(1.5)
                claimed += 1
            else:
                _, boxes, _ = self.nav.look()
            target = self._pick_info_mission(boxes, tried, cfg)
            if target is None:
                break
            key, name, btn = target
            tried.add(key)
            logger.info("前往任務「%s」", name)
            # 艦隊已經在目標海域時，按檢視會直接回到地圖
            opened = self.nav.tap_and_expect(
                (btn.cx, btn.cy), {Screen.OPSI_OVERVIEW, Screen.OPSI_MAP}, label=f"檢視{name}"
            )
            if opened is None:
                continue
            if opened.screen is Screen.OPSI_OVERVIEW and not self._enter_zone_on_overview(name, cfg, stats):
                continue
            if self._run_auto_search_until_clear(zone_label=name, cfg=cfg, stats=stats, timeout_sec=480):
                done += 1
                repeats[key] = repeats.get(key, 0) + 1
                if repeats[key] < 2:
                    tried.discard(key)  # 完成後同名的下一個會遞補上來，最多再做一次
            # 檔案海域這類特殊海域要先退出，才去得了下一個任務
            if not self._leave_special_zone_if_needed():
                break
        self._ensure_opsi_hud()
        return claimed, done

    def _submit_mission_coins(self, img: np.ndarray, boxes: list[Any], cfg: dict[str, Any]) -> bool:
        """領獎前跳出「是否提交以下物品」：只交黃幣或紫幣、數量看得懂又沒超過玩家的上限才確定，其他一律取消."""
        amount = None
        kind = submitted_currency(boxes) if is_submit_dialog(boxes) else None
        coin_limit = int(cfg.get("max_coin_submission", 3000)) if cfg.get("submit_coin_missions", False) else 0
        limit = {"coin": coin_limit, "token": int(cfg.get("max_token_submission", 0))}.get(kind or "", 0)
        if limit > 0:
            big = cv2.resize(img[325:352, 384:467], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            big = cv2.copyMakeBorder(big, 40, 40, 60, 60, cv2.BORDER_REPLICATE)
            texts = [b.text.strip() for b in self.vision.ocr.scan(big, min_confidence=0.6)]
            amount = next((int(t) for t in texts if re.fullmatch(r"\d{3,6}" if kind == "coin" else r"\d{1,3}", t)), None)
        if not amount or amount > limit:
            logger.info("任務要交出物品才能領獎，不交，先做其他任務")
            self.nav.cancel_dialog(img, boxes)
            self.device.sleep(1.0)
            return False
        unit = "黃幣" if kind == "coin" else "特別兌換憑證"
        if self.nav.confirm_dialogs(f"提交{unit}") != "confirmed":
            return False
        logger.info("交出 %d %s完成任務", amount, unit)
        return True

    def _pick_info_mission(self, boxes: list[Any], tried: set[str], cfg: dict[str, Any]) -> tuple[str, str, Any] | None:
        """看完整份情報清單，回傳還沒試過、獎勵最好的任務（識別碼、名稱、檢視鍵）（清單會停在看得到它的位置）."""
        def candidates(rows: list[tuple[str, Any]]) -> list[tuple[str, str, Any]]:
            # 海域探索只要交憑證、沒有地方可去，按檢視不會有反應；湊夠憑證時由前面的「領取」處理
            return [
                m for m in key_missions(rows)
                if m[0] not in tried and mission_kind(m[1]) != "sea_explore" and is_mission_wanted(m[1], cfg)
            ]

        def scroll(up: bool) -> list[tuple[str, Any]]:
            y1, y2 = (540, 230) if up else (230, 540)
            self.device.swipe(820, y1, 820, y2, duration_ms=500)
            self.device.sleep(1.0)
            _, now, state = self.nav.look()
            return read_info_missions(now) if state.screen is Screen.OPSI_INFO else []

        pages = [read_info_missions(boxes)]
        while len(pages) < 5 and pages[-1]:
            rows = scroll(True)
            if not rows or [n for n, _ in rows] == [n for n, _ in pages[-1]]:
                break
            pages.append(rows)
        found = [m for rows in pages for m in candidates(rows)]
        if not found:
            return None
        best = min(found, key=lambda m: mission_rank(m[1], cfg))[0]  # 同分時取排在前面的
        rows = pages[-1]
        for _ in range(len(pages) + 1):
            hit = next((m for m in candidates(rows) if m[0] == best), None)
            if hit is not None:
                return hit
            rows = scroll(False)
        # 往回捲時沒再讀到同一個名字：改用目前看得到的，不要空手而回
        return next(iter(candidates(rows)), None)

    def _travel_to_port(self, port_name: str, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """作戰總覽 → 區域總覽 → 點港口；海域卡片寫著該港名才前往."""
        short = port_name.removesuffix("港")
        if short not in WORLD_PORTS or not self._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW):
            return False
        icon = None
        for _ in range(2):  # 剛打開總覽時，按鈕偶爾沒反應，地圖沒有縮放，再試一次
            img, boxes, _ = self.nav.look()
            region = self.vision.ocr.find_first(img, "區域總覽", roi=(520, 630, 760, 700), boxes=boxes)
            if region is None:
                break
            self.device.tap(region.cx, region.cy, label="切換到區域總覽")
            self.device.sleep(2.8)
            self.device.tap(*WORLD_PORTS[short], label=f"拉近到{port_name}")
            self.device.sleep(3.5)
            icon = find_port_icon(self.nav.capture())
            if icon is not None:
                break
        if icon is None:
            logger.info("%s附近找不到港口圖示", port_name)
            self._ensure_opsi_hud()
            return False
        self.device.tap(*icon, label=f"選擇{port_name}")
        self.device.sleep(2.5)
        _, boxes, _ = self.nav.look()
        if not any(text_matches(b.text, (short,)) and b.cx <= 760 and b.cy <= 420 for b in boxes):
            logger.warning("點了港口位置，但海域卡片不是「%s」", port_name)
            self.nav.save_debug_screenshot("opsi_port_card")
            self._ensure_opsi_hud()
            return False
        return self._enter_zone_on_overview(port_name, cfg, stats)

    def _enter_zone_on_overview(self, label: str, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """在作戰總覽的海域卡片上進入海域，確認真的到了大世界地圖才算成功."""
        taps = 0
        for _ in range(40):  # 每補一箱行動力都要重按一次進入，深淵要補好幾箱
            img, boxes, state = self.nav.look()
            if state.screen is Screen.OPSI_MAP:
                return True
            refills = stats.get("ap_boxes_used", 0)
            if self._handle_opsi_popups(img, boxes, cfg, stats):
                if self._ap_exhausted:
                    return False
                if stats.get("ap_boxes_used", 0) > refills:
                    taps = 0  # 剛補了行動力，那次進入不算失敗，要再按一次
            elif state.is_dialog:
                # 深淵海域確認後還會接著跳行動力補充視窗，那個要留給上面補箱子，不能當成危險彈窗取消
                if self.nav.confirm_dialogs(f"進入{label}", stop_when=is_ap_refill_dialog) != "confirmed":
                    return False
            elif state.screen is Screen.OPSI_OVERVIEW:
                lock = read_zone_lock(boxes)
                if lock:
                    logger.info("「%s」目前無法進入：%s", label, lock)
                    self._locked_zones += 1
                    return False
                btn = self.vision.ocr.find_first(img, ("進入海域", "返回海域"), roi=(200, 150, 1000, 640), boxes=boxes)
                if btn is None or taps >= 2:
                    logger.warning("總覽上沒有可進入「%s」的按鈕", label)
                    return False
                self.device.tap(btn.cx, btn.cy, label=f"進入海域-{label}")
                taps += 1
            self.device.sleep(2.0)
        return False

    # ------------------------------------------------------------------
    # 3 & 4. 清理隱秘海域 / 深淵海域（透過儲物艙使用座標記錄儀）
    # ------------------------------------------------------------------
    def _clear_coordinate_zones(self, cfg: dict[str, Any], stats: dict[str, int]) -> None:
        """
        使用儲物艙裡的「海域座標」道具，逐一前往隱秘/深淵海域清理。
        道具要先點開看說明，再按「查看」跳到總覽上的海域卡片；是隱秘還是深淵由卡片決定。
        現成的座標都處理完，才使用一個座標記錄儀解出新座標；用了卻沒有新座標就停。
        """
        allowed = {
            "隱秘海域": ("obscure_cleared", bool(cfg.get("clear_obscure_zones", True))),
            "深淵海域": ("abyssal_cleared", bool(cfg.get("clear_abyssal_zones", True))),
        }
        tried: set[str] = set()
        awaiting_new = False
        if not any(on for _, on in allowed.values()):
            return
        for _ in range(12):
            if self._time_exceeded() or self._ap_exhausted:
                return
            if not self._open_from_hud("儲物艙", Screen.OPSI_CARGO):
                return
            opened = False
            logger_slot: tuple[int, int] | None = None
            _, boxes, _ = self.nav.look()
            for x, y in find_coordinate_slots(boxes):
                self.device.tap(x, y, label="查看海域座標")
                self.device.sleep(1.6)
                img, dlg, state = self.nav.look()
                name = read_coordinate_name(dlg)
                view = next((b for b in dlg if b.norm_text == "查看" and b.cy >= 470), None)
                wanted = allowed["深淵海域" if is_siren_coordinate(dlg) else "隱秘海域"][1]
                if wanted and state.is_dialog and name and name not in tried and view is not None:
                    tried.add(name)
                    awaiting_new = False
                    logger.info("儲物艙海域座標「%s」，前往查看", name)
                    opened = self.nav.tap_and_expect(
                        (view.cx, view.cy), {Screen.OPSI_OVERVIEW}, label=f"查看{name}"
                    ) is not None
                    break
                if state.is_dialog:
                    if wanted and text_matches(name or "", ("記錄儀",)) and find_exact_button(dlg, ("使用1個", "使用"), 440):
                        logger_slot = (x, y)
                    self.nav.cancel_dialog(img, dlg)
                    self.device.sleep(1.0)
            else:
                if logger_slot and not awaiting_new and self._use_zone_logger(logger_slot):
                    awaiting_new = True
                    continue
                logger.info("儲物艙沒有其他可用的海域座標（已處理 %d 個）", len(tried))
                self._ensure_opsi_hud()
                return
            if not opened:
                continue
            self.device.sleep(1.5)
            _, card, _ = self.nav.look()
            kind = next((k for k in allowed if any(text_matches(b.text, (k,)) and b.cx <= 640 for b in card)), None)
            if kind is None or not allowed[kind][1]:
                logger.info("「%s」是%s，依設定略過", name, kind or "無法辨識的海域類型")
                self.nav.save_debug_screenshot("opsi_zone_kind")
                continue
            abyssal = kind == "深淵海域"
            level = read_zone_corrosion(card)
            if abyssal and (level is None or level > int(cfg.get("abyssal_max_corrosion", 4))):
                logger.info("深淵海域「%s」侵蝕等級 %s，超過設定的上限，先留著不打", name, level or "看不清")
                continue
            if self._enter_zone_on_overview(name, cfg, stats) and (
                self._clear_abyssal_by_hand(f"{kind} {name}", cfg, stats)
                if abyssal
                else self._run_auto_search_until_clear(
                    zone_label=f"{kind} {name}", cfg=cfg, stats=stats, timeout_sec=420
                )
            ):
                stats[allowed[kind][0]] += 1
                tried.discard(name)  # 同名座標可能有好幾個，下一個照樣去打
                logger.info("%s「%s」清理完成", kind, name)
            if not self._leave_special_zone_if_needed():
                return
            if abyssal:
                self._recover_fleets(cfg, stats)

    def _clear_abyssal_by_hand(
        self, zone_label: str, cfg: dict[str, Any], stats: dict[str, int], timeout_sec: int = 1200
    ) -> bool:
        """
        深淵海域沒有自律尋敵：看雷達一格一格走去找塞壬守衛，碰上就自動戰鬥，直到目標變成「離開」。
        點了走不到的格子遊戲會拒絕、艦隊不動，就換一格；戰鬥太多場或沒路可走時停下來，不退出。
        """
        logger.info("在【%s】手動走圖尋找塞壬守衛...", zone_label)
        end = time.time() + timeout_sec
        here, reach = (0, 0), 3
        blocked: set[Cell] = set()  # 走不通的格子（以出發點為原點）
        battles = lost = dead_ends = 0
        fighting = False
        used: set[str] = set()  # 已經上場過、打不動旗艦的艦隊
        while time.time() < end and not self._time_exceeded():
            img, boxes, state = self.nav.look()
            if state.screen is Screen.BATTLE:
                if not fighting:
                    battles += 1
                    logger.info("深淵海域第 %d 場戰鬥", battles)
                fighting = True
                self.nav.ensure_auto_battle(boxes)
                self.device.sleep(max(2.0, self.nav.low_cpu_sleep_sec))
                continue
            boss = find_boss_start(boxes)
            if boss is not None:
                if battles >= 12:
                    logger.warning("深淵海域打了 %d 場還沒清完，先停下來", battles)
                    return False
                logger.info("塞壬旗艦剩餘血量 %s%%，開始戰鬥", boss[1] if boss[1] is not None else "?")
                self.device.tap(boss[0].cx, boss[0].cy, label="塞壬旗艦-開始戰鬥")
                self.device.sleep(3.0)
                continue
            if state.screen is Screen.FORMATION:
                go = next((b for b in boxes if b.norm_text == "出击" and b.cx >= 1000 and b.cy >= 580), None)
                if go is not None and detect_dialog_gem_danger(img, boxes, self.vision) is None:
                    self.device.tap(go.cx, go.cy, label="塞壬旗艦-出擊")
                self.device.sleep(3.0)
                continue
            if special_zone_cleared(boxes):
                logger.info("【%s】的塞壬守衛已全部擊破", zone_label)
                return True
            if self._handle_opsi_popups(img, boxes, cfg, stats):
                blocked.clear()  # 啟動機關後閘門可能打開，重新找路
                self.device.sleep(1.0)
                continue
            if state.screen in (Screen.OPSI_OVERVIEW, Screen.OPSI_CARGO, Screen.OPSI_INFO):
                if not self._ensure_opsi_hud():
                    return False
                continue
            if state.screen is not Screen.OPSI_MAP:
                confirm = find_confirm_button(boxes)
                if state.screen is Screen.DIALOG:  # 看不懂的詢問一律不答應（例如問要不要離開海域）
                    logger.info("深淵海域的詢問看不懂，取消：%s", " ".join(b.text for b in boxes if 230 <= b.cy <= 450))
                    self.nav.cancel_dialog(img, boxes)
                elif confirm is not None and detect_dialog_gem_danger(img, boxes, self.vision) is None:
                    self.device.tap(confirm.cx, confirm.cy, label="深淵海域戰鬥/事件確認")
                self.device.sleep(1.5)
                continue
            if fighting:  # 打完一場回到地圖：地形可能變了，重新找路
                fighting, reach, dead_ends = False, 3, 0
                blocked.clear()
                if battles >= 12:
                    logger.warning("深淵海域打了 %d 場還沒清完，先停下來", battles)
                    return False
            retreat = find_retreat_button(boxes)
            if retreat is not None or is_fleet_wiped(img):
                if not cfg.get("abyssal_fleet_relay", True):
                    logger.warning("這支艦隊沒打倒塞壬旗艦，設定為不換其他艦隊，先停在這裡")
                    return False
                if retreat is not None:
                    self.device.tap(*retreat, label="脫離塞壬旗艦")
                    self.device.sleep(1.8)
                if not self._switch_to_fresh_fleet(used):
                    logger.warning("沒有可以接手的艦隊了，深淵海域先停在這裡（旗艦已扣的血量會保留）")
                    return False
                here, reach, lost, dead_ends = (0, 0), 3, 0, 0
                blocked.clear()
                continue
            targets = read_radar_targets(img)
            if not targets:
                lost += 1
                if lost >= 4:
                    logger.warning("深淵海域的雷達上找不到目標，先停在這裡")
                    return False
                self.device.sleep(1.5)
                continue
            lost = 0
            # 敵人優先；但要繞很遠時，多半是閘門關著，先去啟動「?」機關
            routes = []
            for kind, tx, ty in targets:
                path = find_path(here, (here[0] + tx, here[1] + ty), blocked)
                if path:
                    routes.append((len(path) + (0 if kind == "敵艦" else 4), kind, path))
            if not routes:
                dead_ends += 1
                if dead_ends >= 3:
                    logger.warning("深淵海域找不到能走的路，先停在這裡")
                    return False
                blocked.clear()  # 閘門打開後整張地圖會換掉，先忘掉舊的地形再找一次
                self.device.sleep(2.0)
                continue
            _, kind, path = min(routes, key=lambda r: r[0])
            dx, dy = step_on_path(here, path, reach)
            self.device.tap(
                640 + dx * (103 + 4 * dy), 360 + dy * 76, label=f"往{kind}走（右 {dx}、下 {dy}）", jitter=4
            )
            self.device.sleep(0.6)
            img, boxes, after = self.nav.look()
            stuck = any(text_matches(b.text, ("超出移動範圍", "無法到達", "無法移動")) for b in boxes)
            if after.screen is Screen.DIALOG and any(text_matches(b.text, ("邊界", "作戰總覽")) for b in boxes):
                stuck = True  # 點到地圖外面，遊戲問要不要離開
                self.nav.cancel_dialog(img, boxes)
                self.device.sleep(0.8)
            if not stuck:
                self.device.sleep(1.8)
                img, _, after = self.nav.look()
                if after.screen is not Screen.OPSI_MAP:
                    continue
                now = {k: (x, y) for k, x, y in reversed(read_radar_targets(img))}
                was = {k: (x, y) for k, x, y in reversed(targets)}
                same = next((k for k in ("敵艦", "未知事件", "補給箱") if k in now and k in was), None)
                shift = (was[same][0] - now[same][0], was[same][1] - now[same][1]) if same else (dx, dy)
                if shift != (0, 0):
                    here, reach = (here[0] + shift[0], here[1] + shift[1]), min(3, abs(dx) + abs(dy) + 1)
                    continue
            if abs(dx) + abs(dy) == 1:
                blocked.add((here[0] + dx, here[1] + dy))
            reach = max(1, abs(dx) + abs(dy) - 1)
        return False

    def _current_fleet(self, boxes: list[Any]) -> tuple[str, Any] | None:
        """地圖左下角顯示的目前艦隊 (名稱, 按鈕)."""
        for box in boxes:
            if box.cx <= 350 and box.cy >= 630:
                name = next((n for n in FLEET_NAMES if text_matches(box.text, (n,))), None)
                if name is not None:
                    return name, box
        return None

    def _select_fleet(self, wanted: tuple[str, ...]) -> str | None:
        """從地圖左下角的選單換成 wanted 裡第一支有的艦隊；回傳換到的名稱，換不了回傳 None."""
        _, boxes, state = self.nav.look()
        current = self._current_fleet(boxes) if state.screen is Screen.OPSI_MAP else None
        if current is None:
            return None
        if current[0] in wanted[:1]:
            return current[0]
        self.device.tap(current[1].cx, current[1].cy, label="開啟艦隊選單")
        self.device.sleep(1.5)
        _, boxes, _ = self.nav.look()
        menu = [b for b in boxes if b.cx <= 350 and 400 <= b.cy < 630]
        pick = next(((n, b) for n in wanted for b in menu if text_matches(b.text, (n,))), None)
        if pick is None:
            self.device.tap(current[1].cx, current[1].cy, label="收起艦隊選單")
            self.device.sleep(1.0)
            return None
        self.device.tap(pick[1].cx, pick[1].cy, label=f"換{pick[0]}")
        self.device.sleep(2.2)
        now = self._current_fleet(self.nav.look()[1])
        return pick[0] if now is not None and now[0] == pick[0] else None

    def _switch_to_fresh_fleet(self, used: set[str]) -> bool:
        """換下一支還沒上場、也沒有大破的艦隊；目前的艦隊會記進 used。沒有艦隊可換時回傳 False."""
        for _ in FLEET_NAMES:
            current = self._current_fleet(self.nav.look()[1])
            if current is None:
                return False
            self._home_fleet = self._home_fleet or current[0]
            used.add(current[0])
            name = self._select_fleet(tuple(n for n in FLEET_NAMES if n not in used))
            if name is None:
                return False
            used.add(name)
            if not is_fleet_wiped(self.nav.look()[0]):
                logger.info("換%s接手", name)
                return True
        return False

    def _recover_fleets(self, cfg: dict[str, Any], stats: dict[str, int]) -> None:
        """有艦隊被打掛或換過艦隊時：到港口修理，再換回原本的艦隊."""
        if not self._ensure_opsi_hud():
            return
        img, boxes, _ = self.nav.look()
        current = self._current_fleet(boxes)
        if self._home_fleet is None and not is_fleet_wiped(img):
            return
        home = self._home_fleet or (current[0] if current else FLEET_NAMES[0])
        if cfg.get("auto_repair_at_port", True) and int(cfg.get("repair_max_coins", 5000)) > 0:
            logger.info("有艦隊戰損，前往港口修理")
            if not any(self._travel_to_port(f"{port}港", cfg, stats) for port in WORLD_PORTS):
                logger.warning("到不了港口，這次沒有修理")
            else:
                img, boxes, _ = self.nav.look()
                enter = self.vision.ocr.find_first(img, KW["opsi_enter_port"], boxes=boxes)
                if enter is not None:
                    self.device.tap(enter.cx, enter.cy, label="進入港口")
                    self.device.sleep(2.5)
                    self._repair_in_port(cfg)
            if not self._ensure_opsi_hud():
                return
        if self._select_fleet((home,)) == home and not is_fleet_wiped(self.nav.look()[0]):
            logger.info("換回%s", home)
            self._home_fleet = None
        elif not self._switch_to_fresh_fleet(set()):
            logger.warning("沒有可以出擊的艦隊，請到港口修理")

    def _repair_in_port(self, cfg: dict[str, Any]) -> bool:
        """在港口選單進船塢按「全部修理」；花的是黃幣，超過 repair_max_coins 或看不懂費用就不修."""
        limit = int(cfg.get("repair_max_coins", 5000))
        if not cfg.get("auto_repair_at_port", True) or limit <= 0:
            return False
        _, boxes, _ = self.nav.look()
        dock = next((b for b in boxes if b.cx >= 1050 and b.cy >= 630 and text_matches(b.text, ("船塢",))), None)
        if dock is None:
            return False
        self.device.tap(dock.cx, dock.cy, label="港口船塢")
        self.device.sleep(2.5)
        _, boxes, _ = self.nav.look()
        button = next((b for b in boxes if b.cy >= 630 and text_matches(b.text, ("全部修理",))), None)
        done = False
        if button is not None:
            self.device.tap(button.cx, button.cy, label="全部修理")
            self.device.sleep(1.5)
            img, boxes, state = self.nav.look()
            cost = read_repair_cost(boxes) if state.screen is Screen.DIALOG else None
            if state.screen is not Screen.DIALOG:
                logger.info("沒有需要修理的艦船")
            elif cost is None or cost > limit:
                logger.warning("修理費用 %s 黃幣，超過上限 %d 或看不清楚，先不修", cost if cost is not None else "?", limit)
                self.nav.cancel_dialog(img, boxes)
            elif self.nav.confirm_dialogs("全部修理") == "confirmed":
                logger.info("已修理全部艦船，花費 %d 黃幣", cost)
                done = True
        self.device.sleep(1.0)
        self.device.tap(*POS["top_back"], label="返回港口主選單")
        self.device.sleep(1.5)
        return done

    def _use_zone_logger(self, slot: tuple[int, int]) -> bool:
        """使用一個海域／塞壬座標記錄儀；視窗內容或按鈕不對、或有鑽石時取消."""
        self.device.tap(*slot, label="選取座標記錄儀")
        self.device.sleep(1.6)
        img, boxes, state = self.nav.look()
        use = find_exact_button(boxes, ("使用1個", "使用"), 440)
        if not state.is_dialog or use is None or not text_matches(read_coordinate_name(boxes) or "", ("記錄儀",)) \
                or detect_dialog_gem_danger(img, boxes, self.vision) is not None:
            self.nav.cancel_dialog(img, boxes)
            return False
        self.device.tap(use.cx, use.cy, label="使用座標記錄儀")
        self.device.sleep(2.0)
        logger.info("使用 1 個座標記錄儀")
        img, boxes, state = self.nav.look()
        if state.screen is Screen.REWARD:
            self.device.tap(*POS["safe_blank"], label="關閉使用提示")
        elif state.is_dialog:
            self.nav.cancel_dialog(img, boxes)
        self.device.sleep(1.0)
        return True

    # ------------------------------------------------------------------
    # 5. 清理塞壬要塞（作戰總覽紅漩渦偵測 + 範本/文字雙重定位）
    # ------------------------------------------------------------------
    def _clear_strongholds(self, cfg: dict[str, Any], stats: dict[str, int]) -> int:
        logger.info("【大型作戰】開始搜尋並清理『塞壬要塞』...")
        cleared = 0
        for idx in range(3):
            if self._time_exceeded() or self._ap_exhausted:
                break
            if not self._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW):
                break
            if not self._select_stronghold():
                logger.info("作戰總覽上目前沒有找到塞壬要塞")
                self._ensure_opsi_hud()
                break
            # 確定有要塞才準備行動力，避免沒有目標卻先用掉補給箱
            if not self._ensure_ap(200, cfg, stats):
                logger.info("行動力不足 200，略過塞壬要塞")
                break
            if not self._open_from_hud("作戰總覽", Screen.OPSI_OVERVIEW) or not self._select_stronghold():
                break
            logger.info("進入第 %d 座塞壬要塞", idx + 1)
            if not self._enter_zone_on_overview("塞壬要塞", cfg, stats):
                self._ensure_opsi_hud()
                break
            if self._run_auto_search_until_clear(
                zone_label="塞壬要塞", cfg=cfg, stats=stats, timeout_sec=900, retry_on_boss_wipe=True
            ):
                cleared += 1
                logger.info("塞壬要塞第 %d 座清理完成！", cleared)
            if not self._leave_special_zone_if_needed():
                break
        return cleared

    def _select_stronghold(self) -> bool:
        """在總覽上選取塞壬要塞；紅漩渦只是線索，海域卡片寫著「要塞」才算數."""
        img, boxes, _ = self.nav.look()
        hit = self.vision.find_button(
            img, template_name="opsi_stronghold", keywords=KW["opsi_stronghold"], ocr_boxes=boxes
        )
        target = (hit.cx, hit.cy) if hit else self._find_red_vortex_on_overview(img)
        if target is None:
            return False
        self.device.tap(target[0], target[1], label="查看疑似塞壬要塞")
        self.device.sleep(1.8)
        _, card, _ = self.nav.look()
        return any(text_matches(b.text, ("要塞",)) and b.cx <= 640 for b in card)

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
        """官方「計劃作戰」連續清圖；無法啟動時才在目前海域跑一次自律尋敵。回傳實際完成的輪數."""
        if not self._ap_for_sweep(cfg, stats):
            return 0
        if cfg.get("use_strategic_search", True):
            rounds = self._run_strategic_rounds(cfg, stats)
            if rounds or self._time_exceeded() or self._ap_exhausted:
                return rounds

        if not cfg.get("farm_safe_zone", True):
            return 0
        logger.info("計劃作戰沒有啟動，改在目前海域執行自律尋敵")
        if not self._ensure_opsi_hud():
            return 0
        return int(self._run_auto_search_until_clear(zone_label="目前海域", cfg=cfg, stats=stats, timeout_sec=360))

    def _run_strategic_rounds(
        self, cfg: dict[str, Any], stats: dict[str, int], modes: list[str] | None = None
    ) -> int:
        """
        反覆啟動計劃作戰直到時間、行動力或輪數用完。遊戲每清完一段或遇到特殊裝置就會停下來，
        所以停了要再啟動；沒有開始時先往雷達上的目標靠近，仍不行才結束。
        """
        max_rounds = max(1, int(cfg.get("safe_zone_max_loops", 10))) - stats.get("strategic_loops", 0)
        if self._until_ap_empty:
            max_rounds = 10_000
        quick = 0  # 連續幾輪一開始就結束（沒有真的在打）
        # 先壓制普通海域（解鎖商店商品）；沒有海域可壓制時，才用剩下的行動力刷安全海域拿素材
        modes = list(modes or ["普通海域"] + (["安全海域"] if cfg.get("farm_safe_zone", True) else []))
        rounds = moves = 0
        if not self._leave_special_zone_if_needed():
            logger.warning("艦隊還在特殊海域裡，無法進行計劃作戰")
            return 0
        first_ap = self._read_ap(self.nav.capture()) if self._ensure_opsi_hud() else None
        while rounds < max_rounds and not self._time_exceeded() and not self._ap_exhausted:
            if not self._ap_for_sweep(cfg, stats) or not self._start_strategic_search(modes[0]):
                break
            remaining, began = int(self._deadline - time.time()), time.time()
            if self._wait_auto_search_complete(timeout_sec=min(1800, max(60, remaining)), cfg=cfg, stats=stats):
                rounds += 1
                moves = 0
                logger.info("計劃作戰第 %d 輪完成", rounds)
                quick = quick + 1 if time.time() - began < 30 else 0
                if quick >= 5:
                    logger.warning("計劃作戰連續 %d 輪一開始就結束，沒有可打的目標，停止", quick)
                    break
                if self._pace and cfg.get("auto_use_ap_box", True):
                    cfg = self._pace_boxes(cfg, self._read_suppressed())
                continue
            if self._ap_exhausted or self._time_exceeded():
                break
            if self._take_interruption():
                continue
            if moves < 4 and self._move_toward_target():
                moves += 1
                continue
            modes.pop(0)
            if not modes:
                break
            logger.info("普通海域沒有可繼續壓制的目標，改刷%s", modes[0])
            moves = 0
        last_ap = self._read_ap(self.nav.capture()) if self._ensure_opsi_hud() else None
        logger.info("計劃作戰共完成 %d 輪，行動力 %s → %s", rounds, first_ap, last_ap)
        return rounds

    def _move_toward_target(self, max_steps: int = 5) -> bool:
        """往目標走到它進入雷達範圍為止（任務目標貼在雷達邊緣代表還很遠，走一步不夠）."""
        moved = False
        for _ in range(max_steps):
            if self._time_exceeded() or not self._step_toward_target():
                break
            moved = True
            first = next(iter(read_radar_targets(self.nav.capture())), None)
            if first is None or first[0] != "任務目標" or np.hypot(first[1], first[2]) < 5.5:
                break
        return moved

    def _step_toward_target(self) -> bool:
        """
        「視野內無可自律事件」時，目標其實在視野外（雷達上看得到）：往目標走幾格，
        讓它進入視野後就能重新啟動自律。確認雷達位置有變才算成功。
        """
        if not self._ensure_opsi_hud():
            return False
        img = self.nav.capture()
        before = read_radar_targets(img)
        if not before:
            logger.info("雷達上沒有剩餘目標")
            return False
        for kind, dx, dy in before:
            tile = pick_step_toward(img, (dx, dy))
            if tile is None:
                continue
            logger.info("視野內沒有目標，往雷達上的%s（右 %d 格、下 %d 格）移動", kind, dx, dy)
            self.device.tap(*tile, label=f"艦隊往{kind}移動", jitter=4)
            self.device.sleep(4.0)
            img, boxes, state = self.nav.look()
            if state.is_dialog:
                self.nav.cancel_dialog(img, boxes)
                self.device.sleep(1.0)
                img = self.nav.capture()
            if read_radar_targets(img) != before:
                return True
            logger.info("點擊後艦隊沒有移動，改試下一個目標")
        return False

    def _start_strategic_search(self, mode: str) -> bool:
        """開啟計劃作戰面板、選好海域類型並按確定（mode 為面板上方的分頁名稱）."""
        if not self._ensure_opsi_hud():
            return False
        img, boxes, _ = self.nav.look()
        btn = self.vision.ocr.find_first(img, KW["opsi_strategic"], roi=ROI_REGIONS["opsi_bottom_right"], boxes=boxes)
        if btn is None:
            logger.info("畫面上沒有「計劃作戰」按鈕（可能尚未解鎖）")
            return False
        self.device.tap(btn.cx, btn.cy, label="開啟計劃作戰面板")
        self.device.sleep(1.8)
        img, boxes, _ = self.nav.look()
        if self.vision.ocr.find_first(img, "計劃作戰模式", roi=(300, 140, 700, 220), boxes=boxes) is None:
            logger.warning("沒有出現計劃作戰模式面板")
            return False
        want = normalize_text(mode)
        tab = next((b for b in boxes if b.norm_text == want and 220 <= b.cy <= 265), None)
        if tab is None:
            logger.warning("計劃作戰面板上找不到「%s」分頁", mode)
            self.nav.cancel_dialog(img, boxes)
            return False
        self.device.tap(tab.cx, tab.cy, label=f"計劃作戰-{mode}")
        self.device.sleep(0.8)
        if self.config.get("opsi", {}).get("tune_panel", True) and mode not in self._tuned_panels:
            self._tuned_panels.add(mode)  # 遊戲會記住選擇，每次執行每個分頁調一次就好
            self._tune_panel()
        if self.nav.confirm_dialogs("計劃作戰") != "confirmed":
            logger.warning("計劃作戰面板無法確定")
            return False
        logger.info("已啟動計劃作戰（%s），等待艦隊開始行動", mode)
        return True

    def _tune_panel(self) -> None:
        """把會讓計劃作戰中途停下的選項調好；調不了就照原本的設定跑."""
        todo = dict(PANEL_OPTIONS)
        for page in range(4):
            img, boxes, _ = self.nav.look()
            for title, (option, x) in list(todo.items()):
                hit = find_text(boxes, title, (380, 275, 700, 425))
                if hit is None:
                    continue
                y = int(hit.cy) + 35
                for _ in range(2):
                    if panel_option_checked(img, x, y):
                        todo.pop(title)
                        break
                    logger.info("計劃作戰面板：%s → %s", title, option)
                    self.device.tap(x, y, label=f"{title}-{option}", jitter=2)
                    self.device.sleep(0.7)
                    img = self.nav.capture()
                else:
                    if panel_option_checked(img, x, y):
                        todo.pop(title)
            if not todo or page == 3:
                break
            self.device.swipe(600, 440, 600, 340, duration_ms=500)
            self.device.sleep(0.9)
        if todo:
            logger.warning("計劃作戰面板有選項沒調成：%s", "、".join(todo))

    # ------------------------------------------------------------------
    # 共用：進圖確認、自律尋敵監控、艦隊休整與離開海域
    # ------------------------------------------------------------------
    def _run_auto_search_until_clear(
        self,
        *,
        zone_label: str,
        cfg: dict[str, Any],
        stats: dict[str, int],
        timeout_sec: int = 420,
        retry_on_boss_wipe: bool = False,
    ) -> bool:
        """在目前海域自律到清完；目標在視野外而無法開始時，先往雷達上的目標移動再試."""
        end = time.time() + timeout_sec * 3
        for _ in range(8):  # 任務目標可能在十格以外，要多走幾次
            if self._start_auto_search(zone_label) and self._wait_auto_search_complete(
                timeout_sec=max(30, min(timeout_sec, int(end - time.time()))),
                cfg=cfg,
                stats=stats,
                retry_on_boss_wipe=retry_on_boss_wipe,
            ):
                return True
            if self._ap_exhausted or self._time_exceeded() or time.time() > end:
                return False
            if not self._take_interruption() and not self._move_toward_target():
                return False
        return False

    def _take_interruption(self) -> bool:
        """上一次自律是被彈窗或其他頁面打斷的話，回傳 True 代表直接重新啟動即可（設上限避免無限循環）."""
        interrupted, self._was_interrupted = self._was_interrupted, False
        self._interruptions += interrupted
        return interrupted and self._interruptions <= 8 and self._ensure_opsi_hud()

    def _start_auto_search(self, zone_label: str) -> bool:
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

        self.device.sleep(1.5)
        _, boxes, _ = self.nav.look()
        if nothing_in_view(boxes):  # 提示只停留幾秒，要在按下後的第一張畫面就看
            logger.info("視野內沒有可自律的目標")
            return False
        return self.nav.confirm_dialogs("自律尋敵") != "blocked"

    def _wait_auto_search_complete(
        self,
        *,
        timeout_sec: int = 420,
        cfg: dict[str, Any] | None = None,
        stats: dict[str, int] | None = None,
        retry_on_boss_wipe: bool = False,
    ) -> bool:
        """
        等待自律尋敵/計劃作戰結束。用右側按鈕的顏色判斷是否仍在進行：
        進行中時按鈕文字與結束時完全相同，只看文字會太早判定完成。
        timeout_sec 到了但最近兩分鐘內還在交戰，就繼續等（敵人多的海域要十幾分鐘），最多三倍。
        """
        now = time.time()
        zone_end, hard_end = now + timeout_sec, now + timeout_sec * 3
        last_battle = 0.0
        start_limit = now + 60  # 這段時間內都沒看到開始進行，就是沒有啟動成功
        started = False
        self._was_interrupted = False
        idle_ticks = 0
        re_engage_count = 0
        stalled = 0

        def keep_waiting() -> bool:
            t = time.time()
            # 被總時間截短時，已經開打的就多等一下，免得白花行動力卻沒壓制成功
            if self._deadline and t >= self._deadline + (OVERRUN_GRACE_SEC if started else 0):
                return False
            return t < zone_end or (t < hard_end and t - last_battle < 120)

        while keep_waiting():
            self.device.sleep(max(2.0, self.nav.low_cpu_sleep_sec))
            img = self.nav.capture()
            if self.vision.is_screen_dark(img):
                continue
            boxes = self.vision.ocr.scan(img)
            state = classify_screen(boxes)

            if state.screen is Screen.BATTLE:
                started = True
                last_battle = time.time()
                idle_ticks = stalled = 0
                self.nav.ensure_auto_battle(boxes)
                continue
            leave = find_auto_summary_leave(boxes)
            if leave is not None:
                self.device.tap(leave.cx, leave.cy, label="關閉合計獲得獎勵")
                self.device.sleep(1.5)
                logger.info("自律/計劃作戰結束（遊戲顯示合計獲得獎勵）")
                return True
            # 自動作戰中，遊戲會自己跳過結算與獎勵；這時多點一下反而會中斷自動作戰。
            # 只有同一類畫面連續停留多次才介入（行動力補充與鑽石視窗除外，立即處理）
            if state.screen is Screen.OPSI_MAP:
                stalled = 0
            elif not (
                is_ap_refill_dialog(boxes)
                or self.vision.ocr.find_first(img, KW["ap_empty"], boxes=boxes) is not None
                or detect_dialog_gem_danger(img, boxes, self.vision) is not None
            ):
                stalled += 1
                if stalled < 4:
                    idle_ticks = 0
                    continue
                if stalled >= 12:
                    logger.warning("自律途中停在 %s 太久，退回大世界地圖後重新啟動", state)
                    self._was_interrupted = self._ensure_opsi_hud()
                    return False
            if self._handle_opsi_popups(img, boxes, cfg, stats):
                stalled = 0
                idle_ticks = 0
                if self._ap_exhausted:
                    return False
                continue
            if self.vision.ocr.find_first(
                img, ("自律尋敵已完成", "計劃作戰已完成", "計畫作戰已完成"), boxes=boxes
            ) is not None:
                logger.info("偵測到大世界自律/計劃作戰完成提示")
                return True
            confirm = find_confirm_button(boxes) if state.screen is not Screen.OPSI_MAP else None
            if (
                confirm is not None
                and self.vision.ocr.find_first(img, ("再次前往",), boxes=boxes) is None
                and detect_dialog_gem_danger(img, boxes, self.vision) is None
            ):
                self.device.tap(confirm.cx, confirm.cy, label="大世界戰鬥/事件確認")
                idle_ticks = 0
                continue
            if state.screen is not Screen.OPSI_MAP:
                idle_ticks = 0
                continue

            if not started and nothing_in_view(boxes):
                logger.info("視野內沒有可自律的目標")
                return False
            if is_opsi_auto_running(img):
                started = True
                idle_ticks = 0
                continue
            idle_ticks += 1
            if not started:
                # 地圖一直靜止就是沒啟動；讀取中不算在內
                if idle_ticks >= 5 or time.time() >= start_limit:
                    logger.warning("自律/計劃作戰沒有開始進行")
                    return False
                continue
            if retry_on_boss_wipe and idle_ticks == 2 and re_engage_count < 2:
                if cfg and cfg.get("auto_repair_at_port", True):
                    self._try_fleet_order_repair()
                re_engage_count += 1
                logger.info("深淵/要塞自律暫停，嘗試第 %d 次重新啟動自律尋敵...", re_engage_count)
                self.device.tap(*POS["opsi_auto_search"], label="重啟自律尋敵")
                self.device.sleep(2.0)
                continue
            if idle_ticks >= 3 and self._was_interrupted:
                logger.info("自律被彈窗打斷，重新啟動")
                return False
            if idle_ticks >= 3:
                logger.info("自律/計劃作戰已停止，本輪結束")
                return True

        self.nav.save_debug_screenshot("opsi_auto_search_timeout")
        if started:
            logger.warning("時間到了，自律/計劃作戰還沒打完，這次先停在這裡")
        else:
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
            if self.nav.confirm_dialogs("艦隊休整") == "confirmed":
                logger.info("已透過艦隊指令執行艦隊休整")
        self.device.tap(*POS["safe_blank"], label="關閉艦隊指令")

    def _leave_special_zone_if_needed(self) -> bool:
        """
        隱秘/深淵等特殊海域打完後要按右下「退出」，否則去不了其他海域。回傳 False 代表還留在裡面。
        遊戲提示離開後無法再返回，所以只有目標顯示已完成時才退出，還沒打完的不放棄。
        """
        if not self._ensure_opsi_hud():
            return False
        _, boxes, _ = self.nav.look()
        leave = find_zone_exit(boxes)
        if leave is None:
            return True
        if not special_zone_cleared(boxes):
            self._stuck_in_zone = True
            logger.warning("這個特殊海域還沒打完，離開後就不能再進來，先不退出")
            return False
        self.device.tap(leave.cx, leave.cy, label="退出特殊海域")
        self.device.sleep(1.5)
        img, dlg, state = self.nav.look()
        if not state.is_dialog or not any(text_matches(b.text, ("離開",)) for b in dlg):
            logger.warning("按了退出但沒有出現離開確認視窗")
            self._ensure_opsi_hud()
            return False
        if self.nav.confirm_dialogs("離開特殊海域") != "confirmed":
            return False
        self.device.sleep(3.0)
        self._ensure_opsi_hud()
        _, boxes, _ = self.nav.look()
        left = find_zone_exit(boxes) is None
        logger.info("已離開特殊海域" if left else "仍在特殊海域內，離開沒有成功")
        return left

    def _finish_special_zone(self, cfg: dict[str, Any], stats: dict[str, int]) -> bool:
        """艦隊若停在沒打完的特殊海域就先打完再離開；回傳 False 代表還被困在裡面，去不了其他海域."""
        if not self._ensure_opsi_hud():
            return False
        _, boxes, _ = self.nav.look()
        if find_zone_exit(boxes) is None:
            return True
        if not special_zone_cleared(boxes):
            logger.info("艦隊還在沒打完的特殊海域，先把它打完")
            if is_abyssal_map(boxes):
                cleared = self._clear_abyssal_by_hand("目前的深淵海域", cfg, stats)
            else:
                cleared = self._run_auto_search_until_clear(
                    zone_label="目前的特殊海域", cfg=cfg, stats=stats, timeout_sec=480, retry_on_boss_wipe=True
                )
            if cleared:
                stats["abyssal_cleared" if is_abyssal_map(boxes) else "obscure_cleared"] += 1
        return self._leave_special_zone_if_needed()
