"""Metrics with explicit definitions and independent orientation analysis."""

from __future__ import annotations

import numpy as np


def mse(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.mean((np.asarray(reference) - np.asarray(estimate)) ** 2))


def rmse(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(np.sqrt(mse(reference, estimate)))


def pearson_correlation(reference: np.ndarray, estimate: np.ndarray) -> float:
    first = np.asarray(reference).ravel()
    second = np.asarray(estimate).ravel()
    if np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def structural_similarity(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute the same local SSIM definition used in the notebooks."""

    try:
        from skimage.metrics import structural_similarity as skimage_ssim
    except ImportError as exc:
        raise RuntimeError(
            "SSIM requires the analysis extra: pip install -e \".[analysis]\""
        ) from exc
    reference = np.asarray(reference).squeeze()
    estimate = np.asarray(estimate).squeeze()
    data_range = float(max(reference.max(), estimate.max()) - min(reference.min(), estimate.min()))
    if data_range == 0:
        return 1.0 if np.array_equal(reference, estimate) else 0.0
    return float(skimage_ssim(reference, estimate, data_range=data_range))


def pairwise_distance_matrix(samples: np.ndarray, metric: str = "rmse") -> np.ndarray:
    """Vectorized pairwise MSE or RMSE between flattened samples."""

    matrix = np.asarray(samples, dtype=np.float64)
    if matrix.ndim < 2:
        raise ValueError("samples must have a sample dimension")
    matrix = matrix.reshape(matrix.shape[0], -1)
    squared_norms = np.sum(matrix * matrix, axis=1, keepdims=True)
    squared_distances = squared_norms + squared_norms.T - 2.0 * matrix @ matrix.T
    squared_distances = np.maximum(squared_distances, 0.0) / matrix.shape[1]
    if metric == "mse":
        return squared_distances
    if metric == "rmse":
        return np.sqrt(squared_distances)
    raise ValueError("metric must be 'mse' or 'rmse'")


def off_diagonal_mean(matrix: np.ndarray) -> float:
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if values.shape[0] < 2:
        return float("nan")
    return float((values.sum() - np.trace(values)) / (values.size - values.shape[0]))


def wrap_axial(angle: np.ndarray) -> np.ndarray:
    """Wrap orientation angles to [-pi/2, pi/2)."""

    return (np.asarray(angle) + np.pi / 2) % np.pi - np.pi / 2


def axial_angular_error(reference: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Absolute orientation error for axes with 180-degree equivalence."""

    difference = 0.5 * np.angle(
        np.exp(2j * (np.asarray(estimate) - np.asarray(reference)))
    )
    return np.abs(difference)


def structure_tensor_orientation(
    field: np.ndarray,
    *,
    gradient_sigma: float = 1.0,
    tensor_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local dip orientation and coherence without a learned proxy.

    The returned angle follows the dataset convention: zero is horizontal,
    positive falls left-to-right, and negative rises left-to-right. NumPy rows
    in the synthetic parent grid increase with elevation, so the conventional
    image-space tangent angle is negated before axial wrapping.
    """

    try:
        from scipy.ndimage import gaussian_filter
    except ImportError as exc:
        raise RuntimeError(
            "Structure-tensor metrics require the analysis extra: "
            "pip install -e \".[analysis]\""
        ) from exc

    image = np.asarray(field, dtype=np.float64).squeeze()
    smoothed = gaussian_filter(image, gradient_sigma)
    gradient_y, gradient_x = np.gradient(smoothed)
    j_xx = gaussian_filter(gradient_x * gradient_x, tensor_sigma)
    j_yy = gaussian_filter(gradient_y * gradient_y, tensor_sigma)
    j_xy = gaussian_filter(gradient_x * gradient_y, tensor_sigma)
    normal = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy)
    elevation_tangent = wrap_axial(normal + np.pi / 2)
    tangent = wrap_axial(-elevation_tangent)
    discriminant = np.sqrt((j_xx - j_yy) ** 2 + 4.0 * j_xy**2)
    coherence = discriminant / (j_xx + j_yy + 1e-12)
    return tangent.astype(np.float32), coherence.astype(np.float32)


def weighted_orientation_mae(
    reference_angle: np.ndarray,
    field: np.ndarray,
    *,
    minimum_coherence: float = 0.1,
) -> float:
    estimated, coherence = structure_tensor_orientation(field)
    errors = axial_angular_error(reference_angle, estimated)
    mask = coherence >= minimum_coherence
    if not np.any(mask):
        return float("nan")
    weights = coherence[mask]
    return float(np.average(errors[mask], weights=weights))
