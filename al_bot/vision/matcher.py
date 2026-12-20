"""統一畫面辨識層：結合自訂 PNG 範本比對、OCR 文字匹配與紅點/色彩特徵偵測."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from al_bot.config import TEMPLATES_DIR
from al_bot.logger import get_logger
from al_bot.vision.ocr import OCRBox, OCREngine, ROI

logger = get_logger("vision")


@dataclass(frozen=True)
class MatchResult:
    """統一的畫面元件命中結果（1280x720 邏輯座標）."""

    name: str
    cx: int
    cy: int
    score: float
    source: str  # "template" | "ocr" | "color"
    bbox: tuple[int, int, int, int]


class ScreenVision:
    """提供範本優先、OCR 輔助與紅點偵測的高階辨識介面."""

    def __init__(
        self,
        ocr_confidence: float = 0.55,
        template_threshold: float = 0.80,
        templates_dir: Path | None = None,
    ) -> None:
        self.ocr = OCREngine(min_confidence=ocr_confidence)
        self.template_threshold = template_threshold
        self.templates_dir = templates_dir or TEMPLATES_DIR
        self._template_cache: dict[str, tuple[float, np.ndarray]] = {}

    def _load_template(self, name: str) -> np.ndarray | None:
        """安全載入範本圖片（支援 Windows 中文路徑並自動快取與熱重載）."""
        filename = name if name.lower().endswith(".png") else f"{name}.png"
        path = self.templates_dir / filename
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        cached = self._template_cache.get(filename)
        if cached and cached[0] == mtime:
            return cached[1]
        raw = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("無法解碼範本圖片：%s", path)
            return None
        self._template_cache[filename] = (mtime, img)
        return img

    def list_templates(self) -> list[str]:
        if not self.templates_dir.exists():
            return []
        return sorted(p.stem for p in self.templates_dir.glob("*.png"))

    def save_template_crop(
        self,
        image: np.ndarray,
        name: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> Path:
        """將目前畫面中的指定邏輯區域裁切並存成自訂範本（供 Web 校準工具使用）."""
        safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("_", "-")).strip()
        if not safe_name:
            raise ValueError("範本名稱僅允許英數字、底線與連字號")
        h, w = image.shape[:2]
        xa, xb = sorted((max(0, min(w - 1, x1)), max(0, min(w, x2))))
        ya, yb = sorted((max(0, min(h - 1, y1)), max(0, min(h, y2))))
        if xb - xa < 6 or yb - ya < 6:
            raise ValueError("裁切區域過小，請框選至少 6x6 像素的區域")
        crop = image[ya:yb, xa:xb]
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.templates_dir / f"{safe_name}.png"
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError("範本編碼失敗")
        out_path.write_bytes(buf.tobytes())
        self._template_cache.pop(f"{safe_name}.png", None)
        logger.info("已儲存自訂按鈕範本：%s（%dx%d）", out_path.name, xb - xa, yb - ya)
        return out_path

    def match_template(
        self,
        image: np.ndarray,
        template_name: str,
        roi: ROI | None = None,
        threshold: float | None = None,
    ) -> MatchResult | None:
        tmpl = self._load_template(template_name)
        if tmpl is None:
            return None

        th = self.template_threshold if threshold is None else threshold
        ox, oy = 0, 0
        search = image
        if roi is not None:
            h, w = image.shape[:2]
            x1 = max(0, min(w - 1, int(roi[0])))
            y1 = max(0, min(h - 1, int(roi[1])))
            x2 = max(x1 + 1, min(w, int(roi[2])))
            y2 = max(y1 + 1, min(h, int(roi[3])))
            search = image[y1:y2, x1:x2]
            ox, oy = x1, y1

        th_h, th_w = tmpl.shape[:2]
        if search.shape[0] < th_h or search.shape[1] < th_w:
            return None

        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < th:
            return None

        x1 = max_loc[0] + ox
        y1 = max_loc[1] + oy
        x2 = x1 + th_w
        y2 = y1 + th_h
        return MatchResult(
            name=template_name,
            cx=(x1 + x2) // 2,
            cy=(y1 + y2) // 2,
            score=float(max_val),
            source="template",
            bbox=(x1, y1, x2, y2),
        )

    def find_button(
        self,
        image: np.ndarray,
        *,
        template_name: str | None = None,
        keywords: str | Iterable[str] | None = None,
        roi: ROI | None = None,
        ocr_boxes: list[OCRBox] | None = None,
    ) -> MatchResult | None:
        """優先比對自訂範本（若存在），否則改用 OCR 關鍵字精準定位按鈕."""
        if template_name:
            m = self.match_template(image, template_name, roi=roi)
            if m is not None:
                return m

        if keywords:
            box = self.ocr.find_first(image, keywords, roi=roi, boxes=ocr_boxes)
            if box is not None:
                return MatchResult(
                    name=box.text,
                    cx=box.cx,
                    cy=box.cy,
                    score=box.score,
                    source="ocr",
                    bbox=(box.x1, box.y1, box.x2, box.y2),
                )
        return None

    def has_red_dot(
        self,
        image: np.ndarray,
        roi: ROI,
        min_pixels: int = 18,
    ) -> bool:
        """偵測指定區域內是否存在介面通知小紅點（用於判斷委託/任務/大艦隊是否有紅點）."""
        h, w = image.shape[:2]
        x1 = max(0, min(w - 1, int(roi[0])))
        y1 = max(0, min(h - 1, int(roi[1])))
        x2 = max(x1 + 1, min(w, int(roi[2])))
        y2 = max(y1 + 1, min(h, int(roi[3])))
        crop = image[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 鮮紅色在 HSV 色相兩端（0~10 與 170~180），高飽和度與亮度
        mask1 = cv2.inRange(hsv, np.array([0, 140, 140]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 140, 140]), np.array([180, 255, 255]))
        red_pixels = int(cv2.countNonZero(mask1 | mask2))
        return red_pixels >= min_pixels

    def is_screen_dark(self, image: np.ndarray, threshold: float = 15.0) -> bool:
        """判斷是否處於過場黑屏載入畫面."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray)) < threshold

    def classify_rarity_color(self, image: np.ndarray, roi: ROI) -> str:
        """
        依 HSV 色彩分佈判斷圖示/卡片品質框色（適用於艦船、戰術學院教科書、軍部研究室科研項目）：
        回傳 "rainbow"（彩/UR） | "gold"（金/SSR） | "purple"（紫/SR） | "blue"（藍/R） | "unknown"
        """
        h, w = image.shape[:2]
        x1 = max(0, min(w - 1, int(roi[0])))
        y1 = max(0, min(h - 1, int(roi[1])))
        x2 = max(x1 + 1, min(w, int(roi[2])))
        y2 = max(y1 + 1, min(h, int(roi[3])))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return "unknown"

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total = max(1, crop.shape[0] * crop.shape[1])

        # 高飽和/高亮像素分佈判斷
        gold_mask = cv2.inRange(hsv, np.array([15, 95, 130]), np.array([36, 255, 255]))
        purple_mask = cv2.inRange(hsv, np.array([122, 65, 90]), np.array([162, 255, 255]))
        cyan_mask = cv2.inRange(hsv, np.array([80, 75, 120]), np.array([115, 255, 255]))
        pink_mask = cv2.inRange(hsv, np.array([150, 55, 140]), np.array([179, 255, 255]))
        green_mask = cv2.inRange(hsv, np.array([40, 70, 120]), np.array([79, 255, 255]))

        gold_ratio = cv2.countNonZero(gold_mask) / total
        purple_ratio = cv2.countNonZero(purple_mask) / total
        cyan_ratio = cv2.countNonZero(cyan_mask) / total
        pink_ratio = cv2.countNonZero(pink_mask) / total
        green_ratio = cv2.countNonZero(green_mask) / total

        # 彩虹/UR 框特色：同時呈現青綠/粉紫/金多段漸層色彩
        rainbow_channels = sum(
            1
            for r in (cyan_ratio, pink_ratio, green_ratio, gold_ratio, purple_ratio)
            if r >= 0.045
        )
        if rainbow_channels >= 3 and (cyan_ratio + pink_ratio + green_ratio) >= 0.14:
            return "rainbow"

        best = max(
            (("gold", gold_ratio), ("purple", purple_ratio), ("blue", cyan_ratio)),
            key=lambda x: x[1],
        )
        if best[1] >= 0.08:
            return best[0]
        return "unknown"
