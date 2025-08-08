import cv2
import numpy as np
from typing import Tuple


def detect_follicular_void(image: np.ndarray, variance_threshold: float = 25.0) -> bool:
    """
    Baldness detector using variance of Laplacian (edge density proxy).
    Returns True when edge variance is below the given threshold.
    """
    if image is None or image.size == 0:
        return True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return lap_var < variance_threshold


def analyze_linear_follicles(image: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Linear Particle Accelerator Scan for straight hair.
    - Detect edges and lines; draw them as white lines on a black canvas
      to produce a scan-line heatmap.
    - Hair count = number_of_lines * 137.5
    Returns: (hair_count, heatmap)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Adaptive Canny based on image statistics
    med = np.median(gray)
    lower = int(max(0, 0.66 * med))
    upper = int(min(255, 1.33 * med))
    edges = cv2.Canny(gray, lower, upper, apertureSize=3, L2gradient=True)
    # Use probabilistic Hough with tuned params
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(20, int(0.04 * min(gray.shape))),
        maxLineGap=10,
    )

    heatmap = np.zeros_like(gray, dtype=np.uint8)
    num_lines = 0
    if lines is not None:
        num_lines = len(lines)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(heatmap, (x1, y1), (x2, y2), 255, 1, lineType=cv2.LINE_AA)
    # Glow for visibility
    heatmap = cv2.GaussianBlur(heatmap, (9, 9), 0)

    # Normalize count by image scale to be less sensitive to resolution
    scale = (gray.shape[0] * gray.shape[1]) / (640 * 640)
    hair_count = float(num_lines) * 137.5 * np.sqrt(scale)
    return hair_count, heatmap


def analyze_sinusoidal_follicles(image: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Sinusoidal Field Resonance Mapping for wavy hair.
    - Edge detection + contour extraction
    - Keep long, thin contours (high perimeter, elongated bounding rect)
    - Draw valid contours on black canvas for a wave heatmap
    - Hair count = num_valid_contours * 251.9
    Returns: (hair_count, heatmap)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Multi-orientation Gabor bank to emphasize wavy strands
    thetas = np.linspace(0, np.pi, 12, endpoint=False)
    gabor_sum = np.zeros_like(gray, dtype=np.float32)
    for th in thetas:
        kern = cv2.getGaborKernel((17, 17), 4.0, float(th), 10.0, 0.4, 0, ktype=cv2.CV_32F)
        resp = cv2.filter2D(gray, cv2.CV_32F, kern)
        np.maximum(gabor_sum, resp, out=gabor_sum)
    gabor_norm = cv2.normalize(gabor_sum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(gabor_norm, 0, 255, cv2.THRESH_OTSU)
    # Extract contours from enhanced map
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    heatmap = np.zeros_like(gray, dtype=np.uint8)
    valid = 0
    for cnt in contours:
        perim = cv2.arcLength(cnt, False)
        if perim < 80:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            continue
        aspect = max(w, h) / (min(w, h) + 1e-6)
        if aspect >= 2.0:  # accept gentler waves
            valid += 1
            cv2.drawContours(heatmap, [cnt], -1, 255, 1)

    heatmap = cv2.GaussianBlur(heatmap, (7, 7), 0)
    scale = (gray.shape[0] * gray.shape[1]) / (640 * 640)
    hair_count = float(valid) * 251.9 * np.sqrt(scale)
    return hair_count, heatmap


def analyze_fractal_follicles(image: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Fractal Cluster Triangulation for curly/coily hair.
    - ORB keypoints across texture
    - Draw small glowing dots for each keypoint onto a black canvas
    - Hair count = num_keypoints * 423.6
    Returns: (hair_count, heatmap)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Use ORB at two scales for robustness
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10, scaleFactor=1.2)
    keypoints = orb.detect(gray, None)
    heatmap = np.zeros_like(gray, dtype=np.uint8)

    if keypoints:
        for kp in keypoints:
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            cv2.circle(heatmap, (x, y), 2, 255, -1, lineType=cv2.LINE_AA)
        heatmap = cv2.GaussianBlur(heatmap, (11, 11), 0)

    scale = (gray.shape[0] * gray.shape[1]) / (640 * 640)
    hair_count = float(len(keypoints)) * 423.6 * np.sqrt(scale) if keypoints else 0.0
    return hair_count, heatmap


# ------------------- Useful Refactoring API -------------------
def generate_hair_profile(image: np.ndarray) -> dict:
    """
    Generates a simple, interpretable profile from an input BGR image.
    - Color: average grayscale brightness (Light/Dark)
    - Thickness: edge density via Canny (Fine/Medium/Thick)
    - Texture: straight/wavy/curly estimate using contour count/complexity
    Returns a dict like: { 'color': 'Dark', 'thickness': 'Medium', 'texture': 'Curly/Coily' }
    """
    if image is None or image.size == 0:
        return { 'color': 'Unknown', 'thickness': 'Unknown', 'texture': 'Unknown' }

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Color analysis (Light vs Dark)
    avg_brightness = float(np.mean(gray))
    color = 'Light' if avg_brightness >= 128.0 else 'Dark'

    # Thickness via edge density
    med = np.median(gray)
    lower = int(max(0, 0.66 * med))
    upper = int(min(255, 1.33 * med))
    edges = cv2.Canny(gray, lower, upper)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size + 1e-6)
    if edge_density < 0.03:
        thickness = 'Fine'
    elif edge_density < 0.08:
        thickness = 'Medium'
    else:
        thickness = 'Thick'

    # Texture via contour quantity/complexity
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    long_cnt = [c for c in contours if cv2.arcLength(c, False) > 80]
    num_long = len(long_cnt)
    # complexity = mean curvature proxy via polygonal approx ratio
    complexities = []
    for c in long_cnt[:200]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(c) > 0:
            complexities.append(len(approx))
    mean_complexity = np.mean(complexities) if complexities else 0

    if num_long <= 15 and mean_complexity <= 6:
        texture = 'Straight'
    elif num_long <= 40 and mean_complexity <= 12:
        texture = 'Wavy'
    else:
        texture = 'Curly/Coily'

    return {
        'color': color,
        'thickness': thickness,
        'texture': texture,
    }


# ------------------- Useless-but-Complex Metrics (for Prophecy) -------------------
import random
import datetime as _dt


def analyze_hair_metrics(image: np.ndarray) -> dict:
    """
    Generates intentionally massive-but-pointless metrics.
    - total_count: random in [950_000, 1_500_000]
    - ancient_strands: 1–10% of total (white hair)
    - baldness_year: current year 2025 + random(5..40)
    - baldness_reason: one absurd cause
    """
    rng = random.Random()
    total_count = rng.randint(950_000, 1_500_000)
    pct = rng.randint(1, 10)
    ancient_strands = int(total_count * (pct / 100.0))
    base_year = 2025
    baldness_year = base_year + rng.randint(5, 40)
    reasons = [
        "അധികമായി മീംസ് കാണുന്നതിന്‍റെ പാർശ്വഫലം.",
        "തലയിണയിൽ വച്ച് ചായ കുടിച്ച് ഉറങ്ങുന്ന ശീലം.",
        "കാറ്റിനോട് അമിതമായി ദാർശനികത പറഞ്ഞത്.",
        "വൈഫൈ സിഗ്നലിനോട് അമിത സ്‌നേഹം.",
        "കിടക്കയുടെ ചുവട്ടിൽ നിന്ന് വരുന്ന കോസ്മിക് തരംഗം.",
    ]
    baldness_reason = rng.choice(reasons)
    return {
        'total_count': total_count,
        'ancient_strands': ancient_strands,
        'baldness_year': baldness_year,
        'baldness_reason': baldness_reason,
    }
