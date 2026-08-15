"""Reference DSS-LA and local FFT-MA simulators."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def generalized_covariance(
    dx: np.ndarray,
    ddepth: np.ndarray,
    angle: float,
    range_major: float,
    range_minor: float,
    exponent_parameter: float = 1.0,
) -> np.ndarray:
    """Generalized anisotropic covariance in the frozen dip convention.

    ``dx`` increases from left to right and ``ddepth`` increases downward.
    Consequently, zero radians is horizontal, positive angles fall from left
    to right, and negative angles rise from left to right.
    """

    cosine = math.cos(float(angle))
    sine = math.sin(float(angle))
    x_rotated = dx * cosine + ddepth * sine
    y_rotated = -dx * sine + ddepth * cosine
    scaled = (x_rotated / range_major) ** 2 + (y_rotated / range_minor) ** 2
    exponent = scaled ** (1.0 / (1.0 + exponent_parameter))
    return np.exp(-exponent)


def dss_la_unconditional(
    angle_map: np.ndarray | torch.Tensor,
    *,
    range_major: float = 15.0,
    range_minor: float = 3.0,
    search_radius: int = 10,
    exponent_parameter: float = 1.0,
    max_neighbors: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Sequential Gaussian simulation with target-node local anisotropy.

    ``max_neighbors=None`` matches the recovered notebook. Supplying a limit can
    reduce runtime, but it changes the method and must be reported.
    """

    angles = np.asarray(angle_map, dtype=np.float64).squeeze()
    if angles.ndim != 2:
        raise ValueError("angle_map must be two-dimensional")
    height, width = angles.shape
    simulation = np.full((height, width), np.nan, dtype=np.float64)
    rng = np.random.default_rng(seed)
    path = rng.permutation(height * width)

    for flat_index in path:
        row, column = divmod(int(flat_index), width)
        row_min = max(row - search_radius, 0)
        row_max = min(row + search_radius + 1, height)
        col_min = max(column - search_radius, 0)
        col_max = min(column + search_radius + 1, width)

        local = simulation[row_min:row_max, col_min:col_max]
        known = np.argwhere(~np.isnan(local))
        if not known.size:
            simulation[row, column] = rng.normal()
            continue
        coordinates = known + np.array([row_min, col_min])
        values = simulation[coordinates[:, 0], coordinates[:, 1]]

        if max_neighbors is not None and values.size > max_neighbors:
            distances = np.sum((coordinates - np.array([row, column])) ** 2, axis=1)
            keep = np.argpartition(distances, max_neighbors - 1)[:max_neighbors]
            coordinates = coordinates[keep]
            values = values[keep]

        # Array rows increase with model elevation because the recovered fold
        # grid is z=-100..100. The frozen angle convention instead uses depth
        # positive downward, hence ddepth=-drow and dx=dcolumn.
        dx = coordinates[:, 1] - column
        ddepth = -(coordinates[:, 0] - row)
        angle = float(angles[row, column])
        covariance_vector = generalized_covariance(
            dx,
            ddepth,
            angle,
            range_major,
            range_minor,
            exponent_parameter,
        )
        dx_matrix = coordinates[:, 1, None] - coordinates[None, :, 1]
        ddepth_matrix = -(
            coordinates[:, 0, None] - coordinates[None, :, 0]
        )
        covariance_matrix = generalized_covariance(
            dx_matrix,
            ddepth_matrix,
            angle,
            range_major,
            range_minor,
            exponent_parameter,
        )
        try:
            weights = np.linalg.solve(
                covariance_matrix + 1e-5 * np.eye(values.size), covariance_vector
            )
            mean = float(weights @ values)
            variance = max(1.0 - float(weights @ covariance_vector), 1e-6)
        except np.linalg.LinAlgError:
            mean = float(values.mean())
            variance = 1.0
        simulation[row, column] = rng.normal(mean, math.sqrt(variance))

    return simulation.astype(np.float32)


class LocalFFTMA(nn.Module):
    """Memory-bounded local FFT-MA implementation.

    The recovered notebook unfolded every 91 x 91 window at once, which can
    require several gigabytes. This implementation processes output rows in
    blocks while retaining the same equations.
    """

    def __init__(
        self,
        range_major: float = 15.0,
        range_minor: float = 3.0,
        exponent_parameter: float = 1.0,
        window_radius: int = 45,
        row_block: int = 4,
    ) -> None:
        super().__init__()
        self.range_major = range_major
        self.range_minor = range_minor
        self.exponent_parameter = exponent_parameter
        self.window_radius = window_radius
        self.window_size = 2 * window_radius + 1
        self.row_block = row_block

        coordinates = torch.linspace(
            -window_radius, window_radius, self.window_size
        )
        row_grid, column_grid = torch.meshgrid(
            coordinates, coordinates, indexing="ij"
        )
        # Physical coordinates are x=column (rightward) and depth=-row
        # (downward). This explicit mapping is essential: treating the first
        # array dimension as x makes angle=0 appear vertical.
        self.register_buffer("x_grid", column_grid)
        self.register_buffer("depth_grid", -row_grid)

    def _autocorrelation(self, angles: torch.Tensor) -> torch.Tensor:
        cosine = torch.cos(angles)[:, None, None]
        sine = torch.sin(angles)[:, None, None]
        x_grid = self.x_grid[None, :, :]
        depth_grid = self.depth_grid[None, :, :]
        major = ((x_grid * cosine + depth_grid * sine) / self.range_major) ** 2
        minor = ((-x_grid * sine + depth_grid * cosine) / self.range_minor) ** 2
        exponent = (major + minor) ** (1.0 / (1.0 + self.exponent_parameter))
        return torch.exp(-exponent)

    def _filter_centers(
        self, patches: torch.Tensor, correlations: torch.Tensor
    ) -> torch.Tensor:
        white_fft = torch.fft.fft2(patches)
        correlation_fft = torch.fft.fft2(
            torch.fft.fftshift(correlations, dim=(-2, -1))
        )
        kernel = torch.sqrt(correlation_fft + 1e-8)
        filtered = torch.fft.ifft2(white_fft * kernel).real
        filtered = (filtered - filtered.mean((-2, -1), keepdim=True)) / (
            filtered.std((-2, -1), keepdim=True) + 1e-6
        )
        radius = self.window_radius
        return filtered[:, radius, radius]

    def _single(
        self,
        angle_map: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if angle_map.ndim != 2:
            raise ValueError("Each angle map must be two-dimensional")
        height, width = angle_map.shape
        radius = self.window_radius
        noise = torch.randn(
            height + 2 * radius,
            width + 2 * radius,
            device=angle_map.device,
            dtype=angle_map.dtype,
            generator=generator,
        )
        output = torch.empty_like(angle_map)
        for row_start in range(0, height, self.row_block):
            row_stop = min(row_start + self.row_block, height)
            noise_block = noise[row_start : row_stop + 2 * radius, :]
            patches = F.unfold(
                noise_block[None, None, :, :], kernel_size=self.window_size
            )
            patches = patches.squeeze(0).transpose(0, 1).reshape(
                (row_stop - row_start) * width,
                self.window_size,
                self.window_size,
            )
            angles = angle_map[row_start:row_stop].reshape(-1)
            correlations = self._autocorrelation(angles)
            values = self._filter_centers(patches, correlations)
            output[row_start:row_stop] = values.reshape(row_stop - row_start, width)
        return output

    def forward(
        self,
        angle_maps: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if angle_maps.ndim == 2:
            return self._single(angle_maps, generator)
        if angle_maps.ndim == 3:
            if angle_maps.shape[0] == 1:
                return self._single(angle_maps[0], generator)
            return torch.stack(
                [self._single(angle, generator) for angle in angle_maps], dim=0
            )
        if angle_maps.ndim == 4 and angle_maps.shape[1] == 1:
            return torch.stack(
                [self._single(angle[0], generator) for angle in angle_maps], dim=0
            )[:, None, :, :]
        raise ValueError("Expected [H,W], [1,H,W], [B,H,W], or [B,1,H,W]")


def timed_callable(
    function: Callable[[], object],
    *,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> np.ndarray:
    """Return synchronized per-call wall times after warm-up."""

    import time

    for _ in range(warmup):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return np.asarray(times, dtype=np.float64)
