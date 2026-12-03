"""Image preprocessing (deskew, perspective, resize) before vision extraction.

Light-touch by design (PLAN §5.3): flatten a photographed page, straighten a skewed scan
and cap the long edge. No binarisation: the model reads greyscale detail better than we can
threshold it. Output is deterministic, so the same input always hits the same LLM cache.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAX_EDGE = 2576
"""Longest edge sent to the model; larger images are downscaled by the API anyway."""
MIN_PAGE_AREA = 0.3
"""A four-cornered outline smaller than this share of the image is not the page."""
MAX_SKEW = 15.0
MIN_SKEW = 0.2
VERSION = "1"
"""Bump when the processing changes, so cached readings of old output are not reused."""


@dataclass(frozen=True)
class PreparedImage:
    path: Path
    width: int
    height: int
    flattened: bool
    """A page outline was found and warped to a rectangle."""
    skew_degrees: float
    """Rotation removed after flattening (positive = was counter-clockwise)."""
    scale: float


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Top-left, top-right, bottom-right, bottom-left."""
    pts = points.reshape(4, 2).astype("float32")
    total, diff = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[total.argmin()], pts[diff.argmin()], pts[total.argmax()], pts[diff.argmax()]],
        dtype="float32",
    )


def page_corners(image: np.ndarray) -> np.ndarray | None:
    """Corners of a light page on a darker background, or None if the page fills the frame."""
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    area_share = cv2.contourArea(outline) / (image.shape[0] * image.shape[1])
    if not MIN_PAGE_AREA <= area_share <= 0.95:
        return None
    approx = cv2.approxPolyDP(outline, 0.02 * cv2.arcLength(outline, True), True)
    return _order_corners(approx) if len(approx) == 4 else None


def flatten(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], "float32")
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def skew_angle(image: np.ndarray) -> float:
    """Median angle of long near-horizontal lines (text baselines, table rules), in degrees."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 1800, threshold=100, minLineLength=image.shape[1] // 4, maxLineGap=20
    )
    if lines is None:
        return 0.0
    angles = [
        float(np.degrees(np.arctan2(y2 - y1, x2 - x1))) for x1, y1, x2, y2 in lines.reshape(-1, 4)
    ]
    near = [a for a in angles if abs(a) <= MAX_SKEW]
    return float(np.median(near)) if near else 0.0


def rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    return cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def resize(image: np.ndarray, max_edge: int = MAX_EDGE) -> tuple[np.ndarray, float]:
    longest = max(image.shape[:2])
    if longest <= max_edge:
        return image, 1.0
    scale = max_edge / longest
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def prepare(path: Path, out_dir: Path) -> PreparedImage:
    """Flatten, deskew and resize `path`; write the result to `out_dir` and describe it."""
    raw = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"not a readable image: {path}")

    corners = page_corners(image)
    if corners is not None:
        image = flatten(image, corners)
    angle = skew_angle(image)
    if MIN_SKEW <= abs(angle) <= MAX_SKEW:
        image = rotate(image, angle)
    else:
        angle = 0.0
    image, scale = resize(image)

    digest = hashlib.sha256(raw + VERSION.encode()).hexdigest()[:12]
    suffix = ".png" if path.suffix.lower() == ".png" else ".jpg"
    out = out_dir / f"{path.stem}-{digest}{suffix}"
    if not out.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        params = [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix == ".jpg" else []
        ok, encoded = cv2.imencode(suffix, image, params)
        if not ok:
            raise ValueError(f"could not encode {out.name}")
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(out)
    return PreparedImage(
        path=out,
        width=image.shape[1],
        height=image.shape[0],
        flattened=corners is not None,
        skew_degrees=round(angle, 2),
        scale=round(scale, 4),
    )
