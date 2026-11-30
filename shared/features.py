"""Reusable handcrafted image descriptors for training and inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMAGE_SIZE = (128, 128)
GLCM_PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


def feature_names() -> list[str]:
    names = [f"hsv_{channel}_hist_{index}" for channel in "hsv" for index in range(8)]
    names += [f"rgb_{channel}_{stat}" for channel in "rgb" for stat in ("mean", "std")]
    names += [
        f"glcm_{prop}_d{distance}_a{angle}"
        for distance in (1, 2)
        for angle in range(4)
        for prop in GLCM_PROPERTIES
    ]
    names += [f"lbp_uniform_{index}" for index in range(10)]
    names += [
        "shape_area_ratio",
        "shape_perimeter_ratio",
        "shape_aspect_ratio",
        "shape_circularity",
        "shape_solidity",
    ]
    names += [f"shape_hu_{index}" for index in range(7)]
    return names


def extract_features(image: np.ndarray) -> np.ndarray:
    """Return one stable, finite descriptor vector from a BGR or grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image is empty or could not be decoded.")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Expected a grayscale, BGR, or BGRA image.")

    rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    values: list[float] = []
    for channel, upper in enumerate((180, 256, 256)):
        hist = cv2.calcHist([hsv], [channel], None, [8], [0, upper]).flatten()
        hist /= max(float(hist.sum()), 1.0)
        values.extend(hist.tolist())

    for channel in range(3):
        plane = rgb[:, :, channel].astype(np.float32)
        values.extend((float(plane.mean() / 255.0), float(plane.std() / 255.0)))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    quantized = (gray // 16).astype(np.uint8)
    matrix = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    for distance_index in range(2):
        for angle_index in range(4):
            for prop in GLCM_PROPERTIES:
                values.append(
                    float(
                        graycoprops(matrix, prop)[distance_index, angle_index]
                    )
                )

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 12), range=(0, 11))
    lbp_hist = lbp_hist.astype(np.float64)
    lbp_hist /= max(float(lbp_hist.sum()), 1.0)
    values.extend(lbp_hist[:10].tolist())

    threshold, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    del threshold
    foreground = binary if np.count_nonzero(binary) <= binary.size / 2 else cv2.bitwise_not(binary)
    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        x, y, width, height = cv2.boundingRect(contour)
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        moments = cv2.moments(foreground)
        hu = cv2.HuMoments(moments).flatten()
        hu = [
            float(-np.sign(item) * np.log10(abs(item))) if item else 0.0
            for item in hu
        ]
        values.extend(
            [
                area / foreground.size,
                perimeter / (2 * (foreground.shape[0] + foreground.shape[1])),
                width / max(float(height), 1.0),
                4 * np.pi * area / max(perimeter * perimeter, 1.0),
                area / max(hull_area, 1.0),
                *hu,
            ]
        )
    else:
        values.extend([0.0] * 12)

    result = np.asarray(values, dtype=np.float64)
    if result.size != len(feature_names()):
        raise RuntimeError(f"Descriptor size mismatch: {result.size}")
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features_from_path(path: str | Path) -> np.ndarray:
    """Decode a local image path, including paths containing non-ASCII characters."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return extract_features(image)
