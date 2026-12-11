"""
OpenCV feature detection and descriptor matching for Part D.

Primary stack: SIFT + BFMatcher (knnMatch + Lowe ratio test).
Fallback: ORB when SIFT is unavailable.
"""

from __future__ import annotations

import cv2  # type: ignore
import numpy as np

from utils.user_messages import notify


RATIO_TEST = 0.75
SNAP_MAX_DIST = 15.0


def create_detector(prefer_sift: bool = True):
    """
    Return (detector, norm_type) for BFMatcher.
    Raises RuntimeError if no detector is available.
    """
    if prefer_sift:
        try:
            sift = cv2.SIFT_create()
            return sift, cv2.NORM_L2
        except (AttributeError, cv2.error) as exc:
            notify(f"[FeatureMatcher] SIFT unavailable: {exc}")

    try:
        orb = cv2.ORB_create(nfeatures=500)
        return orb, cv2.NORM_HAMMING
    except (AttributeError, cv2.error) as exc:
        notify(f"[FeatureMatcher] ORB unavailable: {exc}")

    try:
        sift = cv2.SIFT_create()
        return sift, cv2.NORM_L2
    except (AttributeError, cv2.error) as exc:
        raise RuntimeError(
            "No feature detector available (SIFT and ORB both failed)."
        ) from exc


def remap_pt2d(pt, src_wh, dst_wh) -> np.ndarray:
    """
    Move a pixel (OpenCV coords) from a ``src_wh`` viewport into ``dst_wh``.

    The camera has a fixed vertical FOV, so both axes scale with the height
    and x stays centred; scaling x by the width ratio would be wrong whenever
    the aspect ratio changes.  Unknown (zero) sizes return the point unchanged.
    """
    pt = np.asarray(pt, dtype=np.float64)
    (w0, h0), (w1, h1) = src_wh, dst_wh
    if min(w0, h0, w1, h1) <= 0:
        return pt.copy()
    s = h1 / h0
    return np.array([(pt[0] - w0 / 2.0) * s + w1 / 2.0, pt[1] * s])


def bgr_to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    if bgr.shape[2] == 4:
        bgr = bgr[:, :, :3]
    return cv2.cvtColor(bgr, cv2.COLOR_RGB2GRAY)


def detect_and_compute(detector, image_bgr: np.ndarray):
    """Detect keypoints and compute descriptors on an RGB or grayscale image."""
    gray = bgr_to_gray(image_bgr)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.zeros((0, 32), dtype=np.uint8)
    return keypoints or [], descriptors


def snap_to_nearest_keypoint(
    click_x: float,
    click_y: float,
    keypoints,
    max_dist: float = SNAP_MAX_DIST,
) -> tuple[int | None, tuple[float, float] | None]:
    """
    Return (keypoint_index, (x, y) OpenCV coords) for the nearest keypoint
    within max_dist pixels, or (None, None).
    """
    if not keypoints:
        return None, None

    best_idx = None
    best_dist = max_dist + 1.0
    best_pt = None

    for i, kp in enumerate(keypoints):
        dx = kp.pt[0] - click_x
        dy = kp.pt[1] - click_y
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_idx = i
            best_pt = (float(kp.pt[0]), float(kp.pt[1]))

    if best_idx is None or best_dist > max_dist:
        return None, None
    return best_idx, best_pt


def filter_matches_knn(
    knn_matches: list,
    ratio: float = RATIO_TEST,
) -> list:
    """Lowe ratio test on knnMatch results (k=2)."""
    good = []
    for pair in knn_matches:
        if len(pair) < 2:
            if len(pair) == 1:
                good.append(pair[0])
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def match_descriptors(
    query_desc: np.ndarray,
    train_desc: np.ndarray,
    norm_type: int,
    ratio: float = RATIO_TEST,
) -> list:
    """
    Match query descriptors against train descriptors using BF knnMatch + ratio test.
    Returns list of cv2.DMatch (queryIdx, trainIdx).
    """
    if query_desc.size == 0 or train_desc.size == 0:
        return []

    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = bf.knnMatch(query_desc, train_desc, k=2)
    return filter_matches_knn(knn, ratio=ratio)
