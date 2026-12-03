"""Image preprocessing: find the page in a photo, straighten scans, cap the size."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from duco.config import REPO_ROOT
from duco.perception import preprocess as pp

PAGE = np.float32([[180, 260], [880, 300], [910, 1240], [140, 1200]])
UNDER = np.float32([[300, 60], [1000, 30], [1030, 900], [330, 950]])


def _page(width=760, height=980) -> np.ndarray:
    """A white page with ruled text lines and a table frame, like a printed form."""
    page = np.full((height, width, 3), 246, np.uint8)
    cv2.line(page, (30, 30), (width - 30, 30), (30, 30, 30), 4)  # letterhead rule
    cv2.rectangle(page, (40, 300), (width - 40, height - 200), (30, 30, 30), 2)
    for y in range(60, height - 60, 34):
        cv2.line(page, (50, y), (width - 60 - (y * 7) % 200, y), (25, 25, 25), 3)
    return page


def _photo() -> np.ndarray:
    """The page on a dark desk, over a slightly darker blank sheet, lit unevenly."""
    h, w = 1400, 1050
    desk = np.full((h, w, 3), (40, 60, 90), np.uint8)
    sheet = np.full((10, 10, 3), 222, np.uint8)
    for layer, quad in ((sheet, UNDER), (_page(), PAGE)):
        lh, lw = layer.shape[:2]
        src = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
        m = cv2.getPerspectiveTransform(src, quad)
        warped = cv2.warpPerspective(layer, m, (w, h))
        mask = cv2.warpPerspective(np.full((lh, lw), 255, np.uint8), m, (w, h)) > 0
        desk[mask] = warped[mask]
    ys, xs = np.mgrid[0:h, 0:w]
    light = 0.72 + 0.34 * np.exp(-((xs - 900) ** 2 + (ys - 100) ** 2) / (2 * 700**2))
    return np.clip(desk * light[..., None], 0, 255).astype(np.uint8)


def _scan(degrees: float) -> np.ndarray:
    page = _page(1000, 1300)
    return pp.rotate(page, degrees)


def test_page_corners_find_the_printed_page_not_the_paper_under_it():
    corners = pp.page_corners(_photo())
    assert corners is not None
    # The ink blob is padded, so corners sit a little outside the print, but
    # they must hug this page and not jump to the larger sheet underneath.
    assert np.abs(corners - PAGE).max() < 40
    assert np.linalg.norm(corners - UNDER, axis=1).min() > 150


def test_a_scan_has_no_corners_to_flatten():
    assert pp.page_corners(_scan(0.0)) is None


@pytest.mark.parametrize("degrees", [-2.5, 1.2])
def test_skew_angle_recovers_the_tilt(degrees):
    measured = pp.skew_angle(_scan(degrees))
    assert abs(abs(measured) - abs(degrees)) < 0.3
    straightened = pp.rotate(_scan(degrees), measured)
    assert abs(pp.skew_angle(straightened)) < 0.3


def test_resize_caps_the_long_edge():
    big = np.zeros((3000, 1500, 3), np.uint8)
    small, scale = pp.resize(big, 2576)
    assert max(small.shape[:2]) == 2576 and scale == pytest.approx(2576 / 3000)
    same, one = pp.resize(np.zeros((100, 50, 3), np.uint8))
    assert same.shape == (100, 50, 3) and one == 1.0


def test_prepare_flattens_a_photo_and_is_deterministic(tmp_path):
    src = tmp_path / "photo.jpg"
    cv2.imwrite(str(src), _photo())
    first = pp.prepare(src, tmp_path / "out")
    second = pp.prepare(src, tmp_path / "out")
    assert first == second and first.flattened
    assert first.path.exists() and first.path.parent == tmp_path / "out"
    assert abs(first.width / first.height - 760 / 980) < 0.08


def test_prepare_rejects_a_non_image(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not a readable image"):
        pp.prepare(bad, tmp_path)


@pytest.mark.parametrize(
    ("name", "flattened"), [("surgeon_estimate.jpg", True), ("pt_invoice.png", False)]
)
def test_real_inputs(tmp_path, name, flattened):
    prepared = pp.prepare(REPO_ROOT / "inputs" / name, tmp_path)
    assert prepared.flattened is flattened
    image = cv2.imread(str(prepared.path))
    assert abs(pp.skew_angle(image)) < pp.MIN_SKEW + 0.3
    if name == "pt_invoice.png":
        assert abs(prepared.skew_degrees) > 0.5  # the scan's tilt was removed
        assert Path(prepared.path).suffix == ".png"
