#!/usr/bin/env python3
"""Finish a colored candidate in Blender and export editable BLEND plus GLB.

This script is visual-only.  It creates no rigid body, collision, or mass data.
The GLB follows the glTF Y-up convention; the native Isaac conversion is
validated separately in composed Z-up stage coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--blend", type=Path, required=True)
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--object-name", default="SPARK_NavVis_chamber_visual_v001")
    parser.add_argument("--merge-distance", type=float, default=1.0e-5)
    return parser.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bounds(obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return (
        [min(float(point[index]) for point in points) for index in range(3)],
        [max(float(point[index]) for point in points) for index in range(3)],
    )


def create_material(mesh: bpy.types.Mesh) -> tuple[bpy.types.Material, str]:
    if not mesh.color_attributes:
        raise RuntimeError("PLY vertex colors were not imported")
    color_attribute = mesh.color_attributes.active_color or mesh.color_attributes[0]
    mesh.color_attributes.active_color = color_attribute
    mesh.color_attributes.active = color_attribute
    material = bpy.data.materials.new("SPARK_NavVis_VertexColor")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    vertex_color = nodes.new("ShaderNodeVertexColor")
    vertex_color.layer_name = color_attribute.name
    shader.inputs["Roughness"].default_value = 0.92
    shader.inputs["Metallic"].default_value = 0.0
    if "IOR Level" in shader.inputs:
        shader.inputs["IOR Level"].default_value = 0.20
    links.new(vertex_color.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material, color_attribute.name


def main() -> None:
    args = arguments()
    source = args.input.expanduser().resolve()
    blend_path = args.blend.expanduser().resolve()
    glb_path = args.glb.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    for output in (blend_path, glb_path, report_path):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "BLENDER_EEVEE"

    started = time.perf_counter()
    bpy.ops.wm.ply_import(
        filepath=str(source),
        forward_axis="Y",
        up_axis="Z",
        merge_verts=False,
        import_colors="SRGB",
        import_attributes=True,
    )
    obj = bpy.context.active_object
    obj.name = args.object_name
    mesh = obj.data
    mesh.name = f"{args.object_name}_Mesh"
    before_vertices = len(mesh.vertices)
    before_triangles = len(mesh.polygons)
    before_bounds = bounds(obj)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh_vertices_before_merge = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=args.merge_distance)
    merged_vertices = bmesh_vertices_before_merge - len(bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update(calc_edges=True)

    material, color_name = create_material(mesh)
    mesh.materials.clear()
    mesh.materials.append(material)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj["visualOnly"] = True
    obj["collisionAuthored"] = False
    obj["sourceCandidate"] = str(source)
    obj["sourceCoordinateUnits"] = "metres inferred and numerically validated"
    obj["sourceRecenterTranslation"] = [0.0, 0.0, 0.0]

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_normals=True,
        export_materials="EXPORT",
        export_vertex_color="MATERIAL",
        export_all_vertex_colors=True,
        export_active_vertex_color_when_no_material=True,
        export_attributes=True,
        export_cameras=False,
        export_lights=False,
        export_animations=False,
    )

    after_bounds = bounds(obj)
    report = {
        "schema": "spark_navvis_blender_finish_v1",
        "input": str(source),
        "input_sha256": sha256(source),
        "object_name": obj.name,
        "visual_only": True,
        "collision_authored": False,
        "scene_units": "metres",
        "input_bounds_min": before_bounds[0],
        "input_bounds_max": before_bounds[1],
        "output_bounds_min": after_bounds[0],
        "output_bounds_max": after_bounds[1],
        "vertices_before": before_vertices,
        "vertices_after": len(mesh.vertices),
        "triangles_before": before_triangles,
        "triangles_after": len(mesh.polygons),
        "merge_distance_m": args.merge_distance,
        "merged_vertices": merged_vertices,
        "normals_recalculated": True,
        "disconnected_fragment_policy": (
            "No Blender removal: source pipeline already removed only components with both <100 triangles and <0.0025 m2."
        ),
        "vertex_color_attribute": color_name,
        "material": {"roughness": 0.92, "metallic": 0.0, "vertex_color_driven": True},
        "glb_coordinate_convention": "standard glTF Y-up; Isaac conversion validated in composed Z-up coordinates",
        "blend": str(blend_path),
        "blend_size_bytes": blend_path.stat().st_size,
        "blend_sha256": sha256(blend_path),
        "glb": str(glb_path),
        "glb_size_bytes": glb_path.stat().st_size,
        "glb_sha256": sha256(glb_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
