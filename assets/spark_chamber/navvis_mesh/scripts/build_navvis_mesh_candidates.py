#!/usr/bin/env python3
"""Build deterministic colored visual-mesh candidates from the NavVis PLY.

This script creates visual geometry only.  It never authors collision, rigid
body, or mass data.  The three profiles deliberately use different point
spacing and Poisson depths; all retain source-supported openings by pruning
low-density and spatially unsupported Poisson vertices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import psutil
from scipy import ndimage
from scipy.spatial import cKDTree


PROFILES = {
    "light": {
        "voxel_m": 0.025,
        "normal_neighbors": 20,
        "poisson_depth": 9,
        "density_quantile": 0.020,
        "support_distance_m": 0.050,
        "target_triangles": 500_000,
    },
    "balanced": {
        "voxel_m": 0.015,
        "normal_neighbors": 24,
        "poisson_depth": 10,
        "density_quantile": 0.015,
        "support_distance_m": 0.030,
        "target_triangles": 1_200_000,
    },
    "detail": {
        "voxel_m": 0.010,
        "normal_neighbors": 30,
        "poisson_depth": 11,
        "density_quantile": 0.010,
        "support_distance_m": 0.020,
        "target_triangles": 2_500_000,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="navvis_mesh output root")
    parser.add_argument("--candidate", choices=tuple(PROFILES) + ("all",), default="all")
    parser.add_argument("--component-voxel", type=float, default=0.03)
    parser.add_argument("--minimum-component-points", type=int, default=30)
    parser.add_argument("--poisson-scale", type=float, default=1.05)
    parser.add_argument("--color-neighbors", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--index-only", action="store_true", help="Rebuild the aggregate index from existing reports.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vector(values) -> list[float]:
    return [float(value) for value in values]


def select_component_supported_points(
    points: np.ndarray, voxel: float, minimum_points: int
) -> tuple[np.ndarray, dict]:
    bounds_min = points.min(axis=0)
    indices = np.floor((points - bounds_min) / voxel).astype(np.int32)
    shape = tuple(int(value) for value in indices.max(axis=0) + 1)
    occupied = np.zeros(shape, dtype=bool)
    occupied[tuple(indices.T)] = True
    labels, component_count = ndimage.label(occupied, structure=np.ones((3, 3, 3), dtype=np.uint8))
    point_labels = labels[tuple(indices.T)]
    counts = np.bincount(point_labels, minlength=component_count + 1)
    keep_labels = counts >= minimum_points
    keep_labels[0] = False
    keep = keep_labels[point_labels]
    return keep, {
        "voxel_m": voxel,
        "minimum_component_points": minimum_points,
        "component_count": int(component_count),
        "kept_components": int(keep_labels.sum()),
        "removed_components": int(component_count - keep_labels.sum()),
        "kept_points": int(keep.sum()),
        "removed_points": int((~keep).sum()),
    }


def nearest_distance(tree: cKDTree, query: np.ndarray, chunk_size: int = 250_000) -> np.ndarray:
    output = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), chunk_size):
        stop = min(start + chunk_size, len(query))
        output[start:stop] = tree.query(query[start:stop], k=1, workers=-1)[0]
    return output


def interpolate_colors(
    tree: cKDTree,
    source_colors: np.ndarray,
    query: np.ndarray,
    neighbors: int,
    chunk_size: int = 200_000,
) -> np.ndarray:
    output = np.empty((len(query), 3), dtype=np.float64)
    for start in range(0, len(query), chunk_size):
        stop = min(start + chunk_size, len(query))
        distances, indices = tree.query(query[start:stop], k=neighbors, workers=-1)
        if neighbors == 1:
            output[start:stop] = source_colors[indices]
            continue
        weights = 1.0 / np.maximum(distances, 1.0e-5) ** 2
        weights /= weights.sum(axis=1, keepdims=True)
        output[start:stop] = np.einsum("ij,ijk->ik", weights, source_colors[indices])
    return np.clip(output, 0.0, 1.0)


def remove_tiny_components(mesh: o3d.geometry.TriangleMesh) -> tuple[o3d.geometry.TriangleMesh, dict]:
    cluster_ids, triangle_counts, surface_areas = mesh.cluster_connected_triangles()
    cluster_ids = np.asarray(cluster_ids)
    triangle_counts = np.asarray(triangle_counts)
    surface_areas = np.asarray(surface_areas)
    tiny_clusters = (triangle_counts < 100) & (surface_areas < 0.0025)
    remove = tiny_clusters[cluster_ids] if len(cluster_ids) else np.zeros(0, dtype=bool)
    before = len(mesh.triangles)
    if remove.any():
        mesh.remove_triangles_by_mask(remove)
        mesh.remove_unreferenced_vertices()
    return mesh, {
        "component_count_before": int(len(triangle_counts)),
        "tiny_components_removed": int(tiny_clusters.sum()),
        "triangles_removed": int(before - len(mesh.triangles)),
        "largest_component_triangles": int(triangle_counts.max(initial=0)),
        "largest_component_area_m2": float(surface_areas.max(initial=0.0)),
    }


def topology_report(mesh: o3d.geometry.TriangleMesh) -> dict:
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if not len(triangles):
        return {"degenerate_triangles": 0, "duplicate_triangles": 0, "boundary_edges": 0, "nonmanifold_edges": 0}
    repeated = (
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 2] == triangles[:, 0])
    )
    cross = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]], vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    degenerate = repeated | (np.einsum("ij,ij->i", cross, cross) < 1.0e-20)
    sorted_triangles = np.sort(triangles, axis=1)
    duplicate_triangles = int(len(sorted_triangles) - len(np.unique(sorted_triangles, axis=0)))
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]), axis=0
    )
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "degenerate_triangles": int(degenerate.sum()),
        "duplicate_triangles": duplicate_triangles,
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        "watertight": bool((counts == 2).all()),
        "vertex_manifold": bool(mesh.is_vertex_manifold()),
        "orientable": bool(mesh.is_orientable()),
    }


def remove_orientation_independent_duplicate_triangles(mesh: o3d.geometry.TriangleMesh) -> int:
    """Remove coincident triangles even when their winding order differs."""
    triangles = np.asarray(mesh.triangles)
    if not len(triangles):
        return 0
    _, first_indices = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    keep = np.sort(first_indices)
    removed = int(len(triangles) - len(keep))
    if removed:
        mesh.triangles = o3d.utility.Vector3iVector(triangles[keep])
        mesh.remove_unreferenced_vertices()
    return removed


def prepare_source(source: Path, component_voxel: float, minimum_component_points: int):
    cloud = o3d.io.read_point_cloud(str(source), remove_nan_points=True, remove_infinite_points=True)
    if not cloud.has_colors() or not cloud.has_normals():
        raise RuntimeError("Source must contain RGB and normals")
    points = np.asarray(cloud.points)
    if len(points) == 0:
        raise RuntimeError("Source point cloud is empty")
    keep, component_report = select_component_supported_points(points, component_voxel, minimum_component_points)
    cleaned = cloud.select_by_index(np.flatnonzero(keep).tolist())
    cleaned.normalize_normals()
    return cleaned, component_report


def build_candidate(
    name: str,
    profile: dict,
    source_cloud: o3d.geometry.PointCloud,
    source_tree: cKDTree,
    source_colors: np.ndarray,
    root: Path,
    args: argparse.Namespace,
    common_report: dict,
) -> dict:
    started = time.perf_counter()
    processed_path = root / "processed" / f"sparkchamber_{name}_points_v001.ply"
    mesh_path = root / "candidates" / f"SPARK_NavVis_chamber_{name}_v001.ply"
    report_path = root / "reports" / f"SPARK_NavVis_chamber_{name}_v001.json"
    for output in (processed_path, mesh_path, report_path):
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output}")

    cloud = source_cloud.voxel_down_sample(profile["voxel_m"])
    cloud.normalize_normals()
    authored_normals = np.asarray(cloud.normals).copy()
    orientation_started = time.perf_counter()
    cloud.orient_normals_consistent_tangent_plane(profile["normal_neighbors"])
    oriented_normals = np.asarray(cloud.normals)
    dot = np.einsum("ij,ij->i", authored_normals, oriented_normals)
    global_flip = bool(np.median(dot) < 0.0)
    if global_flip:
        oriented_normals *= -1.0
    orientation_seconds = time.perf_counter() - orientation_started
    local_flip_fraction = float((np.einsum("ij,ij->i", authored_normals, oriented_normals) < 0.0).mean())

    if not o3d.io.write_point_cloud(str(processed_path), cloud, write_ascii=False, compressed=False):
        raise RuntimeError(f"Could not write {processed_path}")

    poisson_started = time.perf_counter()
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud,
        depth=profile["poisson_depth"],
        scale=args.poisson_scale,
        linear_fit=True,
        n_threads=-1,
    )
    poisson_seconds = time.perf_counter() - poisson_started
    raw_poisson_vertices = len(mesh.vertices)
    raw_poisson_triangles = len(mesh.triangles)

    density_values = np.asarray(densities)
    density_threshold = float(np.quantile(density_values, profile["density_quantile"]))
    low_density_mask = density_values < density_threshold
    low_density_removed = int(low_density_mask.sum())
    if low_density_mask.any():
        mesh.remove_vertices_by_mask(low_density_mask)
        mesh.remove_unreferenced_vertices()
    after_density_vertices = len(mesh.vertices)
    after_density_triangles = len(mesh.triangles)

    source_points = np.asarray(source_cloud.points)
    bounds_min = source_points.min(axis=0)
    bounds_max = source_points.max(axis=0)
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(bounds_min, bounds_max))
    after_bounds_vertices = len(mesh.vertices)
    after_bounds_triangles = len(mesh.triangles)

    candidate_vertices = np.asarray(mesh.vertices)
    candidate_tree = cKDTree(np.asarray(cloud.points), balanced_tree=False, compact_nodes=False)
    support_distance = nearest_distance(candidate_tree, candidate_vertices)
    support_mask = support_distance > profile["support_distance_m"]
    support_removed = int(support_mask.sum())
    if support_mask.any():
        mesh.remove_vertices_by_mask(support_mask)
        mesh.remove_unreferenced_vertices()

    mesh, component_cleanup = remove_tiny_components(mesh)
    before_decimation_triangles = len(mesh.triangles)
    if before_decimation_triangles > profile["target_triangles"]:
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=profile["target_triangles"],
            maximum_error=float("inf"),
            boundary_weight=2.0,
        )
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    orientation_independent_duplicates_removed = remove_orientation_independent_duplicate_triangles(mesh)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals(normalized=True)

    mesh_vertices = np.asarray(mesh.vertices)
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        interpolate_colors(source_tree, source_colors, mesh_vertices, args.color_neighbors)
    )
    final_topology = topology_report(mesh)
    if not o3d.io.write_triangle_mesh(
        str(mesh_path), mesh, write_ascii=False, compressed=False, write_vertex_normals=True, write_vertex_colors=True
    ):
        raise RuntimeError(f"Could not write {mesh_path}")

    report = {
        "schema": "spark_navvis_mesh_candidate_v1",
        "name": name,
        "source": str(args.source.expanduser().resolve()),
        "source_sha256": common_report["source_sha256"],
        "visual_only": True,
        "collision_authored": False,
        "parameters": {
            **profile,
            "poisson_scale": args.poisson_scale,
            "color_neighbors": args.color_neighbors,
            "tiny_component_rule": "remove only if both <100 triangles and <0.0025 m2",
            "bounds_crop": "exact cleaned-source axis-aligned bounds",
        },
        "preprocessing": {
            **common_report["component_filter"],
            "source_points_after_component_filter": len(source_cloud.points),
            "downsampled_points": len(cloud.points),
            "authored_normals_normalized": True,
            "consistent_tangent_plane_neighbors": profile["normal_neighbors"],
            "global_normal_flip_to_match_authored_majority": global_flip,
            "local_normal_flip_fraction": local_flip_fraction,
            "orientation_seconds": orientation_seconds,
            "recenter_translation": [0.0, 0.0, 0.0],
        },
        "reconstruction": {
            "raw_poisson_vertices": raw_poisson_vertices,
            "raw_poisson_triangles": raw_poisson_triangles,
            "poisson_seconds": poisson_seconds,
            "density_quantile": profile["density_quantile"],
            "raw_density_threshold": density_threshold,
            "low_density_vertices_removed": low_density_removed,
            "after_density_prune_vertices": after_density_vertices,
            "after_density_prune_triangles": after_density_triangles,
            "after_bounds_crop_vertices": after_bounds_vertices,
            "after_bounds_crop_triangles": after_bounds_triangles,
            "unsupported_vertices_removed": support_removed,
            "component_cleanup": component_cleanup,
            "triangles_before_decimation": before_decimation_triangles,
            "orientation_independent_duplicate_triangles_removed": orientation_independent_duplicates_removed,
        },
        "output": {
            "processed_point_cloud": str(processed_path.resolve()),
            "processed_point_cloud_size_bytes": processed_path.stat().st_size,
            "mesh": str(mesh_path.resolve()),
            "mesh_size_bytes": mesh_path.stat().st_size,
            "mesh_sha256": sha256(mesh_path),
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "bounds_min": vector(mesh.get_min_bound()),
            "bounds_max": vector(mesh.get_max_bound()),
            "extents": vector(mesh.get_max_bound() - mesh.get_min_bound()),
            "has_vertex_colors": mesh.has_vertex_colors(),
            "has_vertex_normals": mesh.has_vertex_normals(),
            "topology": final_topology,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "peak_process_rss_note": "not sampled continuously",
        "final_process_rss_bytes": psutil.Process().memory_info().rss,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def main() -> None:
    args = parse_args()
    args.source = args.source.expanduser().resolve()
    root = args.root.expanduser().resolve()
    for folder in ("processed", "candidates", "reports"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    selected = tuple(PROFILES) if args.candidate == "all" else (args.candidate,)

    common_report = {
        "source_sha256": sha256(args.source),
    }
    if not args.index_only:
        source_cloud, component_report = prepare_source(
            args.source, args.component_voxel, args.minimum_component_points
        )
        source_points = np.asarray(source_cloud.points)
        source_colors = np.asarray(source_cloud.colors)
        source_tree = cKDTree(source_points, balanced_tree=False, compact_nodes=False)
        common_report["component_filter"] = component_report
        for name in selected:
            build_candidate(
                name,
                PROFILES[name],
                source_cloud,
                source_tree,
                source_colors,
                root,
                args,
                common_report,
            )

    reports = []
    for name in PROFILES:
        report_path = root / "reports" / f"SPARK_NavVis_chamber_{name}_v001.json"
        if report_path.is_file():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    aggregate_path = root / "reports" / "mesh_candidates_v001.json"
    aggregate = {
        "schema": "spark_navvis_mesh_candidates_v1",
        "source": str(args.source),
        "source_sha256": common_report["source_sha256"],
        "candidate_reports": [report["output"] | {"name": report["name"], "parameters": report["parameters"]} for report in reports],
    }
    if aggregate_path.exists() and not args.overwrite and args.candidate == "all" and not args.index_only:
        raise FileExistsError(f"Refusing to overwrite {aggregate_path}")
    # A partial run updates only the aggregate index; individual candidate
    # artifacts remain protected unless --overwrite is explicitly supplied.
    aggregate_path.write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(aggregate_path)


if __name__ == "__main__":
    main()
