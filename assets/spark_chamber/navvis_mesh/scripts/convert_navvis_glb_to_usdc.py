#!/usr/bin/env python3
"""Convert a standard Y-up NavVis GLB to a visual-only Z-up Isaac USDC.

The conversion uses Isaac Lab's MeshConverter, which wraps the native
``omni.kit.asset_converter`` extension.  A +90 degree X rotation maps glTF
coordinates (x, z, -y) back to the original source (x, y, z).  All physics
APIs and properties are removed and asserted absent before export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--candidate-report", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.sim.converters import MeshConverter, MeshConverterCfg  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def values(vector) -> list[float]:
    return [float(item) for item in vector]


def strip_physics(stage: Usd.Stage) -> list[str]:
    stripped = []
    for prim in stage.TraverseAll():
        for api in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
                stripped.append(f"{prim.GetPath()}:{api.__name__}")
        for prop in list(prim.GetProperties()):
            name = prop.GetName()
            if name.startswith("physics:") or name.startswith("physx"):
                prim.RemoveProperty(name)
                stripped.append(f"{prim.GetPath()}.{name}")
    return stripped


def inspect(stage: Usd.Stage) -> dict:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    world_range = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    meshes = []
    forbidden = []
    for prim in stage.TraverseAll():
        schemas = list(prim.GetAppliedSchemas())
        physics_schemas = [
            schema for schema in schemas if any(token in schema for token in ("Collision", "RigidBody", "Mass"))
        ]
        physics_properties = [
            prop.GetName()
            for prop in prim.GetProperties()
            if prop.GetName().startswith("physics:") or prop.GetName().startswith("physx")
        ]
        if physics_schemas or physics_properties:
            forbidden.append(
                {"prim": str(prim.GetPath()), "schemas": physics_schemas, "properties": physics_properties}
            )
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            primvars = UsdGeom.PrimvarsAPI(prim).GetPrimvars()
            meshes.append(
                {
                    "prim": str(prim.GetPath()),
                    "vertices": len(mesh.GetPointsAttr().Get() or []),
                    "faces": len(mesh.GetFaceVertexCountsAttr().Get() or []),
                    "primvars": [
                        {
                            "name": str(item.GetPrimvarName()),
                            "type": str(item.GetTypeName()),
                            "interpolation": str(item.GetInterpolation()),
                        }
                        for item in primvars
                    ],
                    "applied_schemas": list(prim.GetAppliedSchemas()),
                }
            )
    return {
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "bounds_min": values(world_range.GetMin()),
        "bounds_max": values(world_range.GetMax()),
        "meshes": meshes,
        "forbidden_physics": forbidden,
    }


def main() -> None:
    source = args_cli.input.expanduser().resolve()
    output = args_cli.output.expanduser().resolve()
    candidate_report_path = args_cli.candidate_report.expanduser().resolve()
    report_path = args_cli.report.expanduser().resolve()
    if output.suffix.lower() != ".usdc":
        raise ValueError("Output must use the .usdc extension")
    for path in (output, report_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    candidate_report = json.loads(candidate_report_path.read_text(encoding="utf-8"))
    expected_min = candidate_report["output"]["bounds_min"]
    expected_max = candidate_report["output"]["bounds_max"]
    quarter_turn = math.sqrt(0.5)
    print(f"[navvis-usdc] converting {source} -> {output}", flush=True)
    with tempfile.TemporaryDirectory(prefix="spark_navvis_usd_convert_") as temporary:
        cfg = MeshConverterCfg(
            asset_path=str(source),
            force_usd_conversion=True,
            usd_dir=temporary,
            usd_file_name="converted_navvis",
            make_instanceable=False,
            collision_props=None,
            mesh_collision_props=None,
            mass_props=None,
            rigid_props=None,
            translation=(0.0, 0.0, 0.0),
            rotation=(quarter_turn, quarter_turn, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
        )
        converter = MeshConverter(cfg)
        print(f"[navvis-usdc] native intermediate: {converter.usd_path}", flush=True)
        stage = Usd.Stage.Open(converter.usd_path)
        if stage is None:
            raise RuntimeError(f"Could not open converted stage {converter.usd_path}")
        root = stage.GetDefaultPrim()
        root.SetCustomDataByKey("visualOnly", True)
        root.SetCustomDataByKey("collisionAuthored", False)
        root.SetCustomDataByKey("sourceGlb", str(source))
        root.SetCustomDataByKey("sourceRecenterTranslation", "0 0 0 metres")
        stripped = strip_physics(stage)
        stage.GetRootLayer().Save()
        interim = inspect(stage)
        print(f"[navvis-usdc] interim validation: {interim}", flush=True)
        if interim["forbidden_physics"]:
            raise RuntimeError(f"Physics remained after stripping: {interim['forbidden_physics']}")
        if interim["up_axis"] != "Z" or abs(interim["meters_per_unit"] - 1.0) > 1.0e-12:
            raise RuntimeError(f"Wrong stage convention: {interim['up_axis']=} {interim['meters_per_unit']=}")
        tolerance = 0.002
        for actual, expected in zip(interim["bounds_min"] + interim["bounds_max"], expected_min + expected_max):
            if abs(actual - expected) > tolerance:
                raise RuntimeError(
                    f"Converted bounds disagree with source by >{tolerance} m: "
                    f"actual={interim['bounds_min'], interim['bounds_max']} expected={expected_min, expected_max}"
                )
        if not interim["meshes"] or not any(
            primvar["name"] == "displayColor"
            for mesh in interim["meshes"]
            for primvar in mesh["primvars"]
        ):
            raise RuntimeError("Converted mesh has no displayColor primvar")
        if not stage.GetRootLayer().Export(str(output)):
            raise RuntimeError(f"Could not export {output}")
        print(f"[navvis-usdc] exported {output}", flush=True)

    final_stage = Usd.Stage.Open(str(output))
    final = inspect(final_stage)
    if final["forbidden_physics"]:
        raise RuntimeError(f"Final USDC contains physics: {final['forbidden_physics']}")
    report = {
        "schema": "spark_navvis_native_usdc_conversion_v1",
        "input_glb": str(source),
        "input_sha256": sha256(source),
        "output_usdc": str(output),
        "output_sha256": sha256(output),
        "output_size_bytes": output.stat().st_size,
        "native_converter": "Isaac Lab MeshConverter / omni.kit.asset_converter",
        "glb_to_z_up_rotation_quaternion_wxyz": [quarter_turn, quarter_turn, 0.0, 0.0],
        "recenter_translation": [0.0, 0.0, 0.0],
        "stripped_physics_entries": stripped,
        "candidate_report": str(candidate_report_path),
        "expected_bounds_min": expected_min,
        "expected_bounds_max": expected_max,
        "validation": final,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
