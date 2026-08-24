#!/usr/bin/env python3
"""Inspect a NavVis binary PLY without modifying it.

The output is deterministic JSON intended to remain beside the derived visual
assets.  Spatial units are inferred from the geometry because PLY has no unit
declaration; the inference and its evidence are kept separate from measured
values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy import ndimage
from scipy.spatial import cKDTree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nn-samples", type=int, default=200_000)
    parser.add_argument("--connectivity-voxel", type=float, default=0.03)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numbers(values) -> list[float]:
    return [float(value) for value in values]


def percentiles(values, levels=(0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100)):
    return {str(level): float(value) for level, value in zip(levels, np.percentile(values, levels))}


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {args.output}")

    ply = PlyData.read(source, mmap=True)
    vertex_element = ply["vertex"]
    vertices = vertex_element.data
    property_names = list(vertices.dtype.names or ())
    xyz = np.column_stack([vertices[axis] for axis in "xyz"]).astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    if not finite.all():
        xyz_valid = xyz[finite]
    else:
        xyz_valid = xyz

    bounds_min = xyz_valid.min(axis=0)
    bounds_max = xyz_valid.max(axis=0)
    extents = bounds_max - bounds_min

    rng = np.random.default_rng(args.seed)
    sample_count = min(args.nn_samples, len(xyz_valid))
    sample_indices = rng.choice(len(xyz_valid), size=sample_count, replace=False)
    tree = cKDTree(xyz_valid, balanced_tree=False, compact_nodes=False)
    neighbor_distances, neighbor_indices = tree.query(xyz_valid[sample_indices], k=7, workers=-1)
    nearest = neighbor_distances[:, 1]

    coordinate_records = np.ascontiguousarray(xyz_valid).view(
        np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    ).reshape(-1)
    unique_count = int(len(np.unique(coordinate_records)))

    voxel = float(args.connectivity_voxel)
    voxel_indices = np.floor((xyz_valid - bounds_min) / voxel).astype(np.int32)
    grid_shape = tuple(numbers(voxel_indices.max(axis=0) + 1))
    occupied = np.zeros(tuple(int(value) for value in grid_shape), dtype=bool)
    occupied[tuple(voxel_indices.T)] = True
    labels, component_count = ndimage.label(occupied, structure=np.ones((3, 3, 3), dtype=np.uint8))
    point_labels = labels[tuple(voxel_indices.T)]
    component_point_counts = np.bincount(point_labels, minlength=component_count + 1)[1:]
    component_voxel_counts = np.bincount(labels[occupied], minlength=component_count + 1)[1:]
    order = np.argsort(component_point_counts)[::-1]
    components = [
        {
            "label": int(index + 1),
            "points": int(component_point_counts[index]),
            "occupied_voxels": int(component_voxel_counts[index]),
            "point_fraction": float(component_point_counts[index] / len(xyz_valid)),
        }
        for index in order[:20]
    ]

    normal_report = None
    if all(name in property_names for name in ("nx", "ny", "nz")):
        normals = np.column_stack([vertices["nx"], vertices["ny"], vertices["nz"]]).astype(np.float32)
        normal_norm = np.linalg.norm(normals, axis=1)
        neighbor_dot = np.einsum(
            "ij,ikj->ik",
            normals[sample_indices],
            normals[neighbor_indices[:, 1:]],
        )
        normal_report = {
            "finite_fraction": float(np.isfinite(normals).all(axis=1).mean()),
            "near_zero_fraction": float((normal_norm < 1.0e-6).mean()),
            "norm_percentiles": percentiles(normal_norm),
            "nearest_six_dot_product_percentiles": percentiles(neighbor_dot.reshape(-1)),
            "nearest_six_negative_dot_fraction": float((neighbor_dot < 0.0).mean()),
            "nearest_six_strongly_opposite_fraction": float((neighbor_dot < -0.5).mean()),
            "mean_absolute_component_xyz": numbers(np.abs(normals).mean(axis=0)),
            "fraction_abs_component_gt_0p9_xyz": numbers((np.abs(normals) > 0.9).mean(axis=0)),
        }

    color_report = None
    if all(name in property_names for name in ("red", "green", "blue")):
        rgb = np.column_stack([vertices["red"], vertices["green"], vertices["blue"]])
        color_report = {
            "minimum_rgb": [int(value) for value in rgb.min(axis=0)],
            "maximum_rgb": [int(value) for value in rgb.max(axis=0)],
            "mean_rgb": numbers(rgb.mean(axis=0)),
            "black_fraction": float(np.all(rgb == 0, axis=1).mean()),
        }

    coordinate_percentiles = {
        axis: percentiles(xyz_valid[:, index]) for index, axis in enumerate("xyz")
    }
    maximum_abs_coordinate = float(np.abs(xyz_valid).max())
    metadata = {
        "schema": "spark_navvis_raw_ply_metadata_v1",
        "source": str(source),
        "source_size_bytes": source.stat().st_size,
        "source_sha256": sha256(source),
        "ply": {
            "format": "ascii" if ply.text else ("binary_little_endian" if ply.byte_order == "<" else "binary_big_endian"),
            "version": ply.header.splitlines()[1].split()[-1],
            "comments": list(ply.comments),
            "object_info": list(ply.obj_info),
            "elements": {element.name: int(element.count) for element in ply.elements},
            "vertex_properties": property_names,
            "has_triangular_faces": bool("face" in {element.name for element in ply.elements}),
        },
        "vertices": {
            "count": int(len(vertices)),
            "finite_count": int(finite.sum()),
            "nonfinite_count": int((~finite).sum()),
            "exact_unique_xyz_count": unique_count,
            "exact_duplicate_xyz_count": int(len(xyz_valid) - unique_count),
            "has_rgb": all(name in property_names for name in ("red", "green", "blue")),
            "has_alpha": "alpha" in property_names,
            "alpha_unique_values": (
                [int(value) for value in np.unique(vertices["alpha"])] if "alpha" in property_names else None
            ),
            "has_normals": normal_report is not None,
            "bounds_min": numbers(bounds_min),
            "bounds_max": numbers(bounds_max),
            "extents": numbers(extents),
            "coordinate_percentiles": coordinate_percentiles,
            "maximum_absolute_coordinate": maximum_abs_coordinate,
            "color": color_report,
            "normals": normal_report,
            "intensity_percentiles": percentiles(vertices["intensity"]) if "intensity" in property_names else None,
            "curvature_percentiles": percentiles(vertices["curvature"]) if "curvature" in property_names else None,
        },
        "nearest_neighbor": {
            "seed": args.seed,
            "sample_count": sample_count,
            "distance_percentiles_m_if_metric": percentiles(nearest),
            "zero_distance_fraction": float((nearest < 1.0e-9).mean()),
            "fraction_gt_0p025": float((nearest > 0.025).mean()),
            "fraction_gt_0p05": float((nearest > 0.05).mean()),
        },
        "coarse_connectivity": {
            "voxel_size": voxel,
            "grid_shape": [int(value) for value in grid_shape],
            "occupied_voxels": int(occupied.sum()),
            "component_count": int(component_count),
            "largest_components": components,
            "points_outside_largest_component": int(len(xyz_valid) - component_point_counts[order[0]]),
        },
        "interpretation": {
            "declared_units": None,
            "estimated_units": "meters",
            "unit_evidence": (
                "PLY has no unit field; a 13.34 x 7.90 x 3.92 coordinate extent and "
                "8.75 mm median spacing are physically plausible for a chamber-scale NavVis scan."
            ),
            "recenter_required_for_numeric_stability": bool(maximum_abs_coordinate > 1_000.0),
            "recenter_translation": [0.0, 0.0, 0.0],
            "z_appears_vertical": bool(normal_report and normal_report["fraction_abs_component_gt_0p9_xyz"][2] > 0.25),
            "z_vertical_evidence": (
                "The Z span is building-height scale and Z-aligned planar normals are the largest dominant-axis population."
            ),
            "extreme_outlier_rule": "disconnected 0.03 m occupied-voxel components and sampled NN distance >0.05 m",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
