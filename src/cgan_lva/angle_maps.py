"""Synthetic angle-map generation and sliding-window extraction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class FoldParameters:
    amplitude: float
    carrier_length_factor: float
    wavelength: float
    amplitude_modulation: float
    amplitude_modulation_wavelength: float
    thickness: float
    thickness_modulation: float
    thickness_modulation_wavelength: float
    fold_axial_plane_tilt_degrees: float
    fault_enabled: bool
    fault_center_x: float
    fault_throw: float
    fault_dip_degrees: float
    fault_dip_direction: str
    fault_type: str
    fault_influence_half_width: float
    fault_drag_fraction: float

    def to_dict(self) -> dict[str, float | bool | str]:
        return asdict(self)


FOLD_PARAMETER_RANGES: dict[str, tuple[float, float]] = {
    "carrier_length_factor": (5.0, 15.0),
    "amplitude": (10.0, 30.0),
    "amplitude_modulation": (0.5, 0.8),
    "amplitude_modulation_wavelength": (50.0, 200.0),
    "thickness_modulation": (0.7, 0.9),
    "thickness_modulation_wavelength": (50.0, 150.0),
    "fold_axial_plane_tilt_degrees": (-20.0, 20.0),
    "fault_center_x": (90.0, 210.0),
    "fault_throw_abs": (8.0, 24.0),
    "fault_dip_degrees": (30.0, 70.0),
    "fault_influence_half_width": (8.0, 20.0),
    "fault_drag_fraction": (0.15, 0.35),
}

# Axial dip in radians, measured from the horizontal with depth positive
# downward: 0 is horizontal, positive falls left-to-right, negative rises.
ANGLE_CONVENTION = "axial_radians_from_horizontal_depth_positive_down"


def dip_angle_from_elevation_slope(
    elevation_slope: np.ndarray,
) -> np.ndarray:
    """Convert dz/dx (elevation positive up) to the frozen dip angle."""

    return -np.arctan(np.asarray(elevation_slope))


def _sample_uniform(
    rng: np.random.Generator,
    name: str,
    ranges: Mapping[str, tuple[float, float]],
) -> float:
    low, high = ranges[name]
    if not np.isfinite((low, high)).all() or high < low:
        raise ValueError(f"Invalid range for {name}: {(low, high)}")
    return float(rng.uniform(low, high)) if high > low else float(low)


def signed_fault_dip_degrees(parameters: FoldParameters) -> float:
    """Return fault dip signed by down-dip direction in the section."""

    if not parameters.fault_enabled:
        return float("nan")
    if parameters.fault_dip_direction == "right":
        return float(parameters.fault_dip_degrees)
    if parameters.fault_dip_direction == "left":
        return -float(parameters.fault_dip_degrees)
    raise ValueError("fault_dip_direction must be 'left' or 'right'")


def fault_slip(parameters: FoldParameters) -> float:
    """Return signed rigid slip along the positive-x fault-line tangent."""

    if not parameters.fault_enabled:
        return 0.0
    signed_dip = np.deg2rad(signed_fault_dip_degrees(parameters))
    sine = np.sin(signed_dip)
    if not np.isfinite(sine) or abs(sine) < 1e-8:
        raise ValueError("fault_dip_degrees produces an invalid slip")
    return float(-parameters.fault_throw / sine)


def fault_heave(parameters: FoldParameters) -> float:
    """Return horizontal heave implied by vertical throw and fault dip."""

    if not parameters.fault_enabled:
        return 0.0
    tangent = np.tan(np.deg2rad(signed_fault_dip_degrees(parameters)))
    if not np.isfinite(tangent) or abs(tangent) < 1e-8:
        raise ValueError("fault_dip_degrees produces an invalid heave")
    return float(-parameters.fault_throw / tangent)


def fault_signed_distance(
    x_coordinates: np.ndarray,
    elevation_coordinates: np.ndarray,
    parameters: FoldParameters,
) -> np.ndarray:
    """Signed perpendicular distance; positive values are the hanging wall."""

    theta = np.deg2rad(signed_fault_dip_degrees(parameters))
    return (
        (np.asarray(x_coordinates) - parameters.fault_center_x) * np.sin(theta)
        + np.asarray(elevation_coordinates) * np.cos(theta)
    )


def fault_displacement_components(
    x_coordinates: np.ndarray,
    elevation_coordinates: np.ndarray,
    parameters: FoldParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return total x/z displacement, hanging-wall mask, and drag weight.

    The hanging wall receives the rigid signed slip ``s``. Within the compact
    influence zone, the footwall drag is ``+f*s*w`` while the hanging-wall
    drag relative to its rigid translation is ``-f*s*w``. The two walls are
    therefore dragged in opposite directions and retain a displacement jump
    of ``(1 - 2*f)*s`` at the fault trace. The quadratic-distance taper
    ``w=(1-|d|/W)^2`` makes the one-sided distributed drag-gradient magnitude
    maximal at the trace and zero at the influence-zone boundaries. Because
    every component is parallel to the fault plane, perpendicular distance is
    invariant and the inverse warp is exact.
    """

    if not parameters.fault_enabled:
        shape = np.broadcast_shapes(
            np.shape(x_coordinates), np.shape(elevation_coordinates)
        )
        zeros = np.zeros(shape, dtype=np.float64)
        return zeros, zeros.copy(), np.zeros(shape, dtype=bool), zeros.copy()
    if parameters.fault_type not in {"normal", "reverse"}:
        raise ValueError("fault_type must be 'normal' or 'reverse'")
    if parameters.fault_influence_half_width <= 0.0:
        raise ValueError("fault_influence_half_width must be positive")
    if not 0.0 <= parameters.fault_drag_fraction < 0.5:
        raise ValueError("fault_drag_fraction must be in [0, 0.5)")

    theta = np.deg2rad(signed_fault_dip_degrees(parameters))
    distance = fault_signed_distance(
        x_coordinates, elevation_coordinates, parameters
    )
    hanging_wall = distance >= 0.0
    normalized_distance = np.abs(distance) / parameters.fault_influence_half_width
    drag_weight = np.zeros_like(normalized_distance, dtype=np.float64)
    inside = normalized_distance < 1.0
    drag_weight[inside] = (1.0 - normalized_distance[inside]) ** 2

    rigid_slip = fault_slip(parameters)
    drag_direction = np.where(hanging_wall, -1.0, 1.0)
    total_slip = rigid_slip * (
        hanging_wall.astype(np.float64)
        + parameters.fault_drag_fraction * drag_weight * drag_direction
    )
    displacement_x = total_slip * np.cos(theta)
    displacement_z = -total_slip * np.sin(theta)
    return displacement_x, displacement_z, hanging_wall, drag_weight


def apply_fault_block_displacement(
    field: np.ndarray,
    parameters: FoldParameters,
    *,
    interpolation_order: int = 1,
    boundary_mode: str = "reflect",
    x_origin: float = 0.0,
    elevation_origin: float | None = None,
) -> np.ndarray:
    """Apply rigid slip plus compact, opposed two-wall fault drag."""

    values = np.asarray(field, dtype=np.float32).squeeze()
    if values.ndim != 2:
        raise ValueError("field must be two-dimensional")
    if not parameters.fault_enabled:
        return values.copy()
    if interpolation_order not in {0, 1, 2, 3}:
        raise ValueError("interpolation_order must be 0, 1, 2, or 3")
    try:
        from scipy.ndimage import map_coordinates
    except ImportError as exc:
        raise RuntimeError(
            "Fault displacement requires the analysis extra: "
            "pip install -e \".[analysis]\""
        ) from exc

    height, width = values.shape
    row_grid, column_grid = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    if elevation_origin is None:
        elevation_origin = -(height - 1) / 2.0
    elevation = row_grid + float(elevation_origin)
    x_coordinates = column_grid + float(x_origin)
    displacement_x, displacement_z, _, _ = fault_displacement_components(
        x_coordinates, elevation, parameters
    )
    source_rows = row_grid - displacement_z
    source_columns = column_grid - displacement_x
    displaced = map_coordinates(
        values,
        (source_rows, source_columns),
        order=interpolation_order,
        mode=boundary_mode,
        prefilter=interpolation_order > 1,
    )
    return np.asarray(displaced, dtype=np.float32)


def apply_fault_axial_angle_displacement(
    angle_map: np.ndarray,
    parameters: FoldParameters,
    *,
    interpolation_order: int = 1,
    boundary_mode: str = "nearest",
    x_origin: float = 0.0,
    elevation_origin: float | None = None,
) -> np.ndarray:
    """Displace an axial angle map without a ±90° wrap artifact.

    Axial directions are interpolated through their double-angle sine and
    cosine components. This preserves the equivalence of ``theta`` and
    ``theta + pi`` and avoids treating the two ends of the stored angle range
    as unrelated scalar values.
    """

    angles = np.asarray(angle_map, dtype=np.float32).squeeze()
    if angles.ndim != 2:
        raise ValueError("angle_map must be two-dimensional")
    if not parameters.fault_enabled:
        return angles.copy()
    displaced_sine = apply_fault_block_displacement(
        np.sin(2.0 * angles),
        parameters,
        interpolation_order=interpolation_order,
        boundary_mode=boundary_mode,
        x_origin=x_origin,
        elevation_origin=elevation_origin,
    )
    displaced_cosine = apply_fault_block_displacement(
        np.cos(2.0 * angles),
        parameters,
        interpolation_order=interpolation_order,
        boundary_mode=boundary_mode,
        x_origin=x_origin,
        elevation_origin=elevation_origin,
    )
    displaced = 0.5 * np.arctan2(displaced_sine, displaced_cosine)
    return np.asarray(displaced, dtype=np.float32)


def fold_layer_surfaces(
    parameters: FoldParameters,
    *,
    width: int = 301,
    layer_count: int = 101,
    x_origin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the unfaulted layer surfaces represented by parameters."""

    if width < 2:
        raise ValueError("width must be at least 2")
    if layer_count % 2 == 0:
        raise ValueError("layer_count must be odd")
    x = float(x_origin) + np.arange(width, dtype=np.float64)
    layers = np.zeros((layer_count, width), dtype=np.float64)
    middle = layer_count // 2
    carrier_wave_number = 2.0 * np.pi / parameters.wavelength
    amplitude_wave_number = (
        2.0 * np.pi / parameters.amplitude_modulation_wavelength
    )
    layers[middle] = (
        1.0
        + parameters.amplitude_modulation * np.cos(amplitude_wave_number * x)
    ) * parameters.amplitude * np.sin(carrier_wave_number * x)

    thickness_wave_number = (
        2.0 * np.pi / parameters.thickness_modulation_wavelength
    )

    def local_thickness(phase: float) -> np.ndarray:
        return parameters.thickness + parameters.thickness_modulation * np.sin(
            thickness_wave_number * x + phase
        )

    for layer in range(middle + 1, layer_count):
        phase = (layer - middle) * np.pi / 6.0
        layers[layer] = layers[layer - 1] + local_thickness(phase)
    for layer in range(middle - 1, -1, -1):
        phase = (middle - layer) * np.pi / 6.0
        layers[layer] = layers[layer + 1] - local_thickness(phase)
    return x, layers


def fold_layer_paths(
    parameters: FoldParameters,
    *,
    width: int = 301,
    layer_count: int = 101,
    x_origin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return parametric layer paths after applying the axial-plane shear."""

    base_x, elevations = fold_layer_surfaces(
        parameters,
        width=width,
        layer_count=layer_count,
        x_origin=x_origin,
    )
    shear = np.tan(np.deg2rad(parameters.fold_axial_plane_tilt_degrees))
    path_x = base_x[None, :] + elevations * shear
    return path_x, elevations


def faulted_fold_layer_branches(
    parameters: FoldParameters,
    *,
    width: int = 301,
    layer_count: int = 101,
    x_origin: float = 0.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return pre-fault paths and deformed footwall/hanging-wall branches."""

    if not parameters.fault_enabled:
        raise ValueError("faulted layer branches require fault_enabled=True")
    base_x, base_z = fold_layer_paths(
        parameters,
        width=width,
        layer_count=layer_count,
        x_origin=x_origin,
    )
    displacement_x, displacement_z, hanging_wall, _ = (
        fault_displacement_components(base_x, base_z, parameters)
    )
    deformed_x = base_x + displacement_x
    deformed_z = base_z + displacement_z
    footwall_x = np.where(~hanging_wall, deformed_x, np.nan)
    footwall_z = np.where(~hanging_wall, deformed_z, np.nan)
    hanging_x = np.where(hanging_wall, deformed_x, np.nan)
    hanging_z = np.where(hanging_wall, deformed_z, np.nan)
    return base_x, base_z, footwall_x, footwall_z, hanging_x, hanging_z


def generate_fold_angle_map(
    *,
    seed: int,
    width: int = 301,
    height: int = 201,
    layer_count: int = 101,
    include_fault: bool = False,
    parameter_ranges: Mapping[str, tuple[float, float]] | None = None,
    fault_type: str | None = None,
    fault_dip_direction: str | None = None,
    fault_angle_interpolation_order: int = 1,
    fault_boundary_mode: str = "nearest",
    x_origin: float = 0.0,
    elevation_origin: float = -100.0,
) -> tuple[np.ndarray, FoldParameters]:
    """Generate the folded-layer angle map used by the MATLAB Live Script.

    The default domain is x=0..300 m and z=-100..100 m, matching
    ``angle_map.mlx``. Linear scattered interpolation is filled by nearest
    neighbors outside the convex hull, as in MATLAB's ``scatteredInterpolant``.
    """

    if width < 2 or height < 2:
        raise ValueError("width and height must both be at least 2")
    if layer_count % 2 == 0:
        raise ValueError("layer_count must be odd")
    try:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    except ImportError as exc:
        raise RuntimeError(
            "Fold-map generation requires the analysis extra: "
            "pip install -e \".[analysis]\""
        ) from exc

    ranges = dict(FOLD_PARAMETER_RANGES)
    if parameter_ranges:
        unknown = sorted(set(parameter_ranges) - set(ranges))
        if unknown:
            raise ValueError(f"Unknown fold parameter ranges: {unknown}")
        ranges.update(parameter_ranges)

    if fault_type not in {None, "normal", "reverse"}:
        raise ValueError("fault_type must be 'normal', 'reverse', or None")
    if fault_dip_direction not in {None, "left", "right"}:
        raise ValueError(
            "fault_dip_direction must be 'left', 'right', or None"
        )

    rng = np.random.default_rng(seed)
    carrier_factor = _sample_uniform(rng, "carrier_length_factor", ranges)
    amplitude = _sample_uniform(rng, "amplitude", ranges)
    wavelength = carrier_factor * amplitude
    amplitude_modulation = _sample_uniform(rng, "amplitude_modulation", ranges)
    amplitude_modulation_wavelength = _sample_uniform(
        rng, "amplitude_modulation_wavelength", ranges
    )
    thickness = 4.0
    thickness_modulation = _sample_uniform(rng, "thickness_modulation", ranges)
    thickness_modulation_wavelength = _sample_uniform(
        rng, "thickness_modulation_wavelength", ranges
    )
    fold_axial_plane_tilt_degrees = _sample_uniform(
        rng, "fold_axial_plane_tilt_degrees", ranges
    )

    fault_center_x = float("nan")
    fault_throw = 0.0
    fault_dip_degrees = float("nan")
    sampled_fault_dip_direction = "none"
    sampled_fault_type = "none"
    fault_influence_half_width = 0.0
    fault_drag_fraction = 0.0
    if include_fault:
        fault_center_x = _sample_uniform(rng, "fault_center_x", ranges)
        throw_abs = _sample_uniform(rng, "fault_throw_abs", ranges)
        fault_dip_degrees = _sample_uniform(rng, "fault_dip_degrees", ranges)
        fault_influence_half_width = _sample_uniform(
            rng, "fault_influence_half_width", ranges
        )
        fault_drag_fraction = _sample_uniform(
            rng, "fault_drag_fraction", ranges
        )
        sampled_fault_type = fault_type or (
            "normal" if int(rng.integers(0, 2)) == 0 else "reverse"
        )
        sampled_fault_dip_direction = fault_dip_direction or (
            "left" if int(rng.integers(0, 2)) == 0 else "right"
        )
        fault_throw = (
            -float(throw_abs)
            if sampled_fault_type == "normal"
            else float(throw_abs)
        )

    parameters = FoldParameters(
        amplitude=amplitude,
        carrier_length_factor=carrier_factor,
        wavelength=wavelength,
        amplitude_modulation=amplitude_modulation,
        amplitude_modulation_wavelength=amplitude_modulation_wavelength,
        thickness=thickness,
        thickness_modulation=thickness_modulation,
        thickness_modulation_wavelength=thickness_modulation_wavelength,
        fold_axial_plane_tilt_degrees=fold_axial_plane_tilt_degrees,
        fault_enabled=include_fault,
        fault_center_x=fault_center_x,
        fault_throw=fault_throw,
        fault_dip_degrees=fault_dip_degrees,
        fault_dip_direction=sampled_fault_dip_direction,
        fault_type=sampled_fault_type,
        fault_influence_half_width=fault_influence_half_width,
        fault_drag_fraction=fault_drag_fraction,
    )
    elevation_min = float(elevation_origin)
    elevation_max = elevation_min + height - 1
    shear = np.tan(np.deg2rad(parameters.fold_axial_plane_tilt_degrees))
    axial_margin = int(
        np.ceil(max(abs(elevation_min), abs(elevation_max)) * abs(shear))
    ) + 4
    base_x, layers = fold_layer_surfaces(
        parameters,
        width=width + 2 * axial_margin,
        layer_count=layer_count,
        x_origin=x_origin - axial_margin,
    )

    point_blocks = []
    axial_sine_blocks = []
    axial_cosine_blocks = []
    for surface in layers:
        mask = (surface >= elevation_min) & (surface <= elevation_max)
        surface_x = base_x[mask]
        surface_z = surface[mask]
        if surface_x.size < 2:
            continue
        elevation_slopes = np.diff(surface_z) / np.diff(surface_x)
        base_mid_x = 0.5 * (surface_x[:-1] + surface_x[1:])
        mid_z = 0.5 * (surface_z[:-1] + surface_z[1:])
        transformed_mid_x = base_mid_x + mid_z * shear
        tangent_x = 1.0 + elevation_slopes * shear
        dip_angles = -np.arctan2(elevation_slopes, tangent_x)
        dip_angles = (dip_angles + np.pi / 2.0) % np.pi - np.pi / 2.0
        point_blocks.append(np.column_stack((transformed_mid_x, mid_z)))
        axial_sine_blocks.append(np.sin(2.0 * dip_angles))
        axial_cosine_blocks.append(np.cos(2.0 * dip_angles))

    if not point_blocks:
        raise RuntimeError("No fold-layer points intersect the requested domain")

    points = np.vstack(point_blocks)
    axial_sine = np.concatenate(axial_sine_blocks)
    axial_cosine = np.concatenate(axial_cosine_blocks)
    query_x, query_z = np.meshgrid(
        float(x_origin) + np.arange(width, dtype=np.float64),
        float(elevation_origin) + np.arange(height, dtype=np.float64),
    )
    interpolated_components = []
    for component in (axial_sine, axial_cosine):
        linear = LinearNDInterpolator(points, component, fill_value=np.nan)
        component_grid = linear(query_x, query_z)
        missing = np.isnan(component_grid)
        if np.any(missing):
            nearest = NearestNDInterpolator(points, component)
            component_grid[missing] = nearest(
                query_x[missing], query_z[missing]
            )
        interpolated_components.append(component_grid)

    angle_map = 0.5 * np.arctan2(
        interpolated_components[0], interpolated_components[1]
    )
    angle_map = (
        (angle_map + np.pi / 2.0) % np.pi - np.pi / 2.0
    ).astype(np.float32)
    if include_fault:
        angle_map = apply_fault_axial_angle_displacement(
            angle_map,
            parameters,
            interpolation_order=fault_angle_interpolation_order,
            boundary_mode=fault_boundary_mode,
            x_origin=x_origin,
            elevation_origin=elevation_origin,
        )
    return angle_map, parameters


def fault_influence_mask(
    parameters: FoldParameters,
    *,
    width: int = 301,
    height: int = 201,
    x_origin: float = 0.0,
    elevation_origin: float = -100.0,
) -> np.ndarray:
    """Return the physical fault-influence zone on a regular grid."""

    if not parameters.fault_enabled:
        return np.zeros((height, width), dtype=bool)
    z = float(elevation_origin) + np.arange(height, dtype=np.float64)[:, None]
    x = float(x_origin) + np.arange(width, dtype=np.float64)[None, :]
    distance = fault_signed_distance(x, z, parameters)
    return np.abs(distance) <= parameters.fault_influence_half_width


def fault_line_columns(
    parameters: FoldParameters,
    z_coordinates: np.ndarray,
) -> np.ndarray:
    """Return fault-line x coordinates for plotting and provenance checks."""

    if not parameters.fault_enabled:
        return np.full_like(np.asarray(z_coordinates, dtype=np.float64), np.nan)
    tangent = np.tan(np.deg2rad(signed_fault_dip_degrees(parameters)))
    return parameters.fault_center_x - np.asarray(z_coordinates) / tangent


def fault_zone_boundary_columns(
    parameters: FoldParameters,
    z_coordinates: np.ndarray,
    *,
    side: int,
) -> np.ndarray:
    """Return one constant-distance boundary of the influence zone."""

    if side not in {-1, 1}:
        raise ValueError("side must be -1 or 1")
    if not parameters.fault_enabled:
        return np.full_like(np.asarray(z_coordinates, dtype=np.float64), np.nan)
    theta = np.deg2rad(signed_fault_dip_degrees(parameters))
    distance = side * parameters.fault_influence_half_width
    z = np.asarray(z_coordinates, dtype=np.float64)
    return parameters.fault_center_x + (
        distance - z * np.cos(theta)
    ) / np.sin(theta)


def generate_meandering_angle_map(
    *,
    seed: int,
    width: int = 121,
    height: int = 121,
) -> np.ndarray:
    """Generate an out-of-distribution streambed/channel orientation field."""

    rng = np.random.default_rng(seed)
    x = np.arange(width, dtype=np.float64)
    amplitude = rng.uniform(0.12, 0.24) * height
    wavelength = rng.uniform(0.65, 1.25) * width
    phase = rng.uniform(0.0, 2.0 * np.pi)
    secondary_amplitude = rng.uniform(0.02, 0.06) * height
    secondary_wavelength = rng.uniform(0.25, 0.55) * width
    centerline = (
        0.5 * (height - 1)
        + amplitude * np.sin(2.0 * np.pi * x / wavelength + phase)
        + secondary_amplitude
        * np.sin(2.0 * np.pi * x / secondary_wavelength + 0.5 * phase)
    )
    slope = np.gradient(centerline, x)
    tangent = np.arctan(slope)

    y = np.arange(height, dtype=np.float64)[:, None]
    distance = y - centerline[None, :]
    bank_curvature = 0.15 * np.sin(
        2.0 * np.pi * distance / max(height * 0.6, 1.0)
    )
    angle = tangent[None, :] + bank_curvature
    return ((angle + np.pi / 2) % np.pi - np.pi / 2).astype(np.float32)


def iter_patches(
    array: np.ndarray,
    *,
    patch_size: int = 121,
    stride: int = 20,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield row, column, and a view for every complete sliding-window patch."""

    height, width = np.asarray(array).shape[-2:]
    if patch_size > height or patch_size > width:
        raise ValueError("patch_size is larger than the source array")
    for row in range(0, height - patch_size + 1, stride):
        for column in range(0, width - patch_size + 1, stride):
            yield row, column, array[row : row + patch_size, column : column + patch_size]
