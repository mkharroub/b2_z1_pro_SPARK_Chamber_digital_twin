#!/usr/bin/env python3
"""Validate a visual-only NavVis v003 SPARK composition inside Isaac Sim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stages", nargs="+", type=Path)
parser.add_argument("--report", type=Path)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom  # noqa: E402


def vector(value) -> list[float]:
    return [float(item) for item in value]


def validate(stage_path: Path) -> dict:
    stage_path = stage_path.expanduser().resolve()
    stage = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Could not open {stage_path}")

    navvis = stage.GetPrimAtPath("/World/NavVisVisual")
    legacy = stage.GetPrimAtPath("/World/SPARKSource/scanverse1clean")
    stair_collision = stage.GetPrimAtPath("/World/SPARKSource/StairsCollision")
    if not navvis or not legacy or not stair_collision:
        raise RuntimeError(
            f"Required prim missing in {stage_path}: "
            f"navvis={bool(navvis)} legacy={bool(legacy)} stairs={bool(stair_collision)}"
        )

    mesh_prims = []
    forbidden_physics = []
    for prim in stage.TraverseAll():
        prim_path = str(prim.GetPath())
        if not prim_path.startswith("/World/NavVisVisual"):
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh_prims.append(prim_path)
        schemas = list(prim.GetAppliedSchemas())
        physics_properties = [
            prop.GetName()
            for prop in prim.GetProperties()
            if prop.GetName().startswith("physics:") or prop.GetName().startswith("physx")
        ]
        physics_schemas = [
            schema
            for schema in schemas
            if any(label in schema for label in ("Collision", "RigidBody", "Mass"))
        ]
        if physics_schemas or physics_properties:
            forbidden_physics.append(
                {
                    "prim": prim_path,
                    "schemas": physics_schemas,
                    "properties": physics_properties,
                }
            )

    imageable = UsdGeom.Imageable(navvis)
    legacy_imageable = UsdGeom.Imageable(legacy)
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    bounds = bbox_cache.ComputeWorldBound(navvis).ComputeAlignedRange()
    report = {
        "stage": str(stage_path),
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "navvis_visibility": str(imageable.ComputeVisibility()),
        "legacy_scan_visibility": str(legacy_imageable.ComputeVisibility()),
        "navvis_bounds_min": vector(bounds.GetMin()),
        "navvis_bounds_max": vector(bounds.GetMax()),
        "navvis_mesh_prims": mesh_prims,
        "navvis_forbidden_physics": forbidden_physics,
        "stair_collision_valid": bool(stair_collision),
        "source_b2_active": bool(stage.GetPrimAtPath("/World/SPARKSource/b2").IsActive()),
        "used_layers": sorted(
            str(Path(layer.realPath).resolve()) if layer.realPath else layer.identifier
            for layer in stage.GetUsedLayers()
        ),
    }
    errors = []
    if report["default_prim"] != "/World":
        errors.append("default prim is not /World")
    if report["up_axis"] != "Z" or abs(report["meters_per_unit"] - 1.0) > 1.0e-12:
        errors.append("stage is not metre-authored Z-up")
    if report["navvis_visibility"] != "inherited":
        errors.append("new NavVis visual is not visible")
    if report["legacy_scan_visibility"] != "invisible":
        errors.append("legacy scan is not hidden")
    if not mesh_prims:
        errors.append("new NavVis visual contains no composed mesh")
    if forbidden_physics:
        errors.append("new NavVis visual contains physics schemas/properties")
    if report["source_b2_active"]:
        errors.append("source-scene B2 is active")
    report["errors"] = errors
    if errors:
        raise RuntimeError(f"Validation failed for {stage_path}: {errors}")
    return report


def main() -> None:
    results = [validate(path) for path in args_cli.stages]
    payload = {"schema": "spark_navvis_v003_scene_validation_v1", "results": results}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args_cli.report:
        report = args_cli.report.expanduser().resolve()
        if report.exists():
            raise FileExistsError(f"Refusing to overwrite {report}")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
