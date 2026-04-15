# vision/diagnostics.py
import cv2
import numpy as np

def detect_skew(image: np.ndarray) -> float:
    """Returns angle in degrees. > 0.5 means skewed."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = [np.degrees(np.arctan2(y2-y1, x2-x1))
              for x1,y1,x2,y2 in lines[:,0]]
    return float(np.median(angles))

def detect_blur(image: np.ndarray) -> float:
    """Returns Laplacian variance. < 100 means blurry."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def detect_exposure(image: np.ndarray) -> dict:
    """Returns mean brightness. < 70 = dark, > 185 = overexposed."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    return {"mean": mean, "dark": mean < 70, "bright": mean > 185}

def detect_noise(image: np.ndarray) -> float:
    """Returns noise estimate via high-frequency std dev."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    diff = cv2.absdiff(gray, blur)
    return float(diff.std())

def run_all(image: np.ndarray) -> dict:
    """Master diagnostic — returns full flags dict for the state."""
    angle = detect_skew(image)
    exposure = detect_exposure(image)
    return {
        "skewed":      abs(angle) > 0.5,
        "angle":       angle,
        "blurry":      detect_blur(image) < 100,
        "dark":        exposure["dark"],
        "bright":      exposure["bright"],
        "noisy":       detect_noise(image) > 8.0,
    }