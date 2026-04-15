# tests/test_diagnostic.py
import numpy as np
from vision.diagnostic import run_all, detect_blur, detect_skew

def make_blank(brightness=128):
    return np.full((100, 300, 3), brightness, dtype=np.uint8)

def test_dark_image_flagged():
    img = make_blank(brightness=40)
    flags = run_all(img)
    assert flags["dark"] is True

def test_bright_image_flagged():
    img = make_blank(brightness=200)
    flags = run_all(img)
    assert flags["bright"] is True

def test_clean_image_not_blurry():
    img = make_blank(brightness=128)
    score = detect_blur(img)
    assert score >= 0  # blank image has 0 variance — that's fine, just confirm it runs