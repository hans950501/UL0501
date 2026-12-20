"""RapidOCR 辨識封裝：延遲載入省記憶體、支援 ROI 區域裁切與繁簡關鍵字匹配."""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
from typing import Iterable

import numpy as np

from al_bot.logger import get_logger
from al_bot.vision.text_norm import normalize_text, text_matches

logger = get_logger("ocr")

ROI = tuple[int, int, int, int]  # (x1, y1, x2, y2) 於 1280x720 邏輯座標系


@dataclass(frozen=True)
class OCRBox:
    """單一 OCR 文字辨識框."""

    text: str
    norm_text: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def cy(self) -> int:
        return (self.y1 + self.y2) // 2

    @property
    def center(self) -> tuple[int, int]:
        return self.cx, self.cy


class OCREngine:
    """封裝 RapidOCR，提供延遲載入與低資源局部辨識."""

    def __init__(self, min_confidence: float = 0.55) -> None:
        self.min_confidence = min_confidence
        self._engine = None
        self._lock = threading.Lock()

    def _ensure_engine(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                logger.info("首次初始化 RapidOCR 文字辨識引擎（ONNX Runtime）...")
                from rapidocr import RapidOCR

                self._engine = RapidOCR()
                logger.info("RapidOCR 引擎初始化完成")
        return self._engine

    def scan(
        self,
        image: np.ndarray,
        roi: ROI | None = None,
        min_confidence: float | None = None,
    ) -> list[OCRBox]:
        """
        辨識整張圖或 ROI 區域內的所有文字框，座標自動還原為全圖 1280x720。
        注意：PP-OCRv6 在窄長條裁切圖（如 1280x75 底部列或 160x200 側邊欄）容易漏檢文字，
        因此當 ROI 過窄或長寬比極端時，自動掃描全圖並依 ROI 座標過濾，大幅提升命中率！
        """
        conf_threshold = self.min_confidence if min_confidence is None else min_confidence
        h, w = image.shape[:2]

        filter_roi: tuple[int, int, int, int] | None = None
        crop_for_det = False
        if roi is not None:
            x1 = max(0, min(w - 1, int(roi[0])))
            y1 = max(0, min(h - 1, int(roi[1])))
            x2 = max(x1 + 1, min(w, int(roi[2])))
            y2 = max(y1 + 1, min(h, int(roi[3])))
            filter_roi = (x1, y1, x2, y2)
            rw, rh = x2 - x1, y2 - y1
            aspect = max(rw / max(1, rh), rh / max(1, rw))
            # 僅當區域夠大且長寬比正常時才裁切送檢；否則全圖辨識再以座標過濾
            crop_for_det = rw >= 480 and rh >= 240 and aspect <= 3.5

        ox, oy = 0, 0
        target = image
        if crop_for_det and filter_roi is not None:
            x1, y1, x2, y2 = filter_roi
            target = image[y1:y2, x1:x2]
            ox, oy = x1, y1

        engine = self._ensure_engine()
        with self._lock:
            raw = engine(target)

        boxes: list[OCRBox] = []
        if raw is None:
            return boxes

        # 相容 RapidOCR v3（回傳物件含 boxes/txts/scores）與舊版 tuple 格式
        if hasattr(raw, "boxes") and hasattr(raw, "txts"):
            raw_boxes = raw.boxes if raw.boxes is not None else []
            raw_txts = raw.txts if raw.txts is not None else []
            raw_scores = raw.scores if raw.scores is not None else [1.0] * len(raw_txts)
            for poly, txt, score in zip(raw_boxes, raw_txts, raw_scores):
                sc = float(score)
                if sc < conf_threshold or not txt:
                    continue
                pts = np.asarray(poly, dtype=np.float32)
                bx1 = int(np.min(pts[:, 0])) + ox
                by1 = int(np.min(pts[:, 1])) + oy
                bx2 = int(np.max(pts[:, 0])) + ox
                by2 = int(np.max(pts[:, 1])) + oy
                boxes.append(
                    OCRBox(
                        text=str(txt),
                        norm_text=normalize_text(str(txt)),
                        score=sc,
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                    )
                )
        elif isinstance(raw, tuple) and raw[0]:
            for item in raw[0]:
                poly, txt, score = item[0], item[1], float(item[2])
                if score < conf_threshold or not txt:
                    continue
                pts = np.asarray(poly, dtype=np.float32)
                bx1 = int(np.min(pts[:, 0])) + ox
                by1 = int(np.min(pts[:, 1])) + oy
                bx2 = int(np.max(pts[:, 0])) + ox
                by2 = int(np.max(pts[:, 1])) + oy
                boxes.append(
                    OCRBox(
                        text=str(txt),
                        norm_text=normalize_text(str(txt)),
                        score=score,
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                    )
                )

        if filter_roi is not None and not crop_for_det:
            fx1, fy1, fx2, fy2 = filter_roi
            boxes = [b for b in boxes if fx1 <= b.cx <= fx2 and fy1 <= b.cy <= fy2]
        return boxes

    def find_all(
        self,
        image: np.ndarray,
        keywords: str | Iterable[str],
        roi: ROI | None = None,
        boxes: list[OCRBox] | None = None,
    ) -> list[OCRBox]:
        """找出符合任一關鍵字的所有文字框（若已傳入 boxes 則直接復用，避免重複 OCR）."""
        kw_list = [keywords] if isinstance(keywords, str) else list(keywords)
        scanned = boxes if boxes is not None else self.scan(image, roi=roi)
        matches = [b for b in scanned if text_matches(b.text, kw_list)]
        matches.sort(key=lambda b: b.score, reverse=True)
        return matches

    def find_first(
        self,
        image: np.ndarray,
        keywords: str | Iterable[str],
        roi: ROI | None = None,
        boxes: list[OCRBox] | None = None,
    ) -> OCRBox | None:
        found = self.find_all(image, keywords, roi=roi, boxes=boxes)
        return found[0] if found else None

    def read_ratio(
        self,
        image: np.ndarray,
        roi: ROI,
    ) -> tuple[int, int] | None:
        """從指定區域讀取形如 `3/3` 或 `120/200` 的比例數字."""
        boxes = self.scan(image, roi=roi, min_confidence=0.4)
        joined = " ".join(b.text for b in boxes)
        m = re.search(r"(\d+)\s*/\s*(\d+)", joined)
        if m:
            return int(m.group(1)), int(m.group(2))
        return None

    def read_int(self, image: np.ndarray, roi: ROI) -> int | None:
        """從指定區域讀取第一個整數（例如行動力、剩餘次數）."""
        boxes = self.scan(image, roi=roi, min_confidence=0.4)
        joined = " ".join(b.text for b in boxes)
        m = re.search(r"\d+", joined)
        return int(m.group(0)) if m else None
