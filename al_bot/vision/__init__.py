"""畫面辨識層：OCR 文字辨識、繁簡字正規化、範本圖片比對與紅點偵測."""

from al_bot.vision.matcher import MatchResult, ScreenVision
from al_bot.vision.ocr import OCRBox, OCREngine
from al_bot.vision.text_norm import normalize_text, text_matches

__all__ = [
    "MatchResult",
    "OCRBox",
    "OCREngine",
    "ScreenVision",
    "normalize_text",
    "text_matches",
]
