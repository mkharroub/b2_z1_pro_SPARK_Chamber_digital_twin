#!/usr/bin/env python3
"""Render consistent visual-quality views of one colored NavVis mesh.

Run with Blender in background mode, for example:

  blender --background --python blender_render_navvis_candidate.py -- \
    --input candidate.ply --label light --output-dir previews/light
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector


VIEWS = {
    "overall_chamber": {
        "location": (7.5, -8.5, 6.5),
        "target": (8.0, 3.0, 0.35),
        "lens": 46.0,
    },
    "staircase_area": {
        "location": (8.3, -1.8, 1.55),
        "target": (11.7, 2.9, 0.25),
        "lens": 48.0,
    },
    "pipe_equipment_area": {
        "location": (8.0, 0.0, 1.8),
        "target": (12.1, 4.6, 0.45),
        "lens": 52.0,
    },
    "floor_wall_intersection": {
        "location": (1.6, -0.7, 0.20),
        "target": (3.1, 5.4, -0.65),
        "lens": 50.0,
    },
    "oblique_close": {
        "location": (6.0, -2.7, 2.7),
        "target": (10.3, 2.4, 0.20),
        "lens": 52.0,
    },
}


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution-x", type=int, default=1000)
    parser.add_argument("--resolution-y", type=int, default=700)
    return parser.parse_args(argv)


def look_at(camera: bpy.types.Object, target) -> None:
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def vertex_color_material(mesh: bpy.types.Mesh) -> tuple[bpy.types.Material, str]:
    if not mesh.color_attributes:
        raise RuntimeError("Imported PLY has no color attribute")
    color_name = mesh.color_attributes.active_color.name if mesh.color_attributes.active_color else mesh.color_attributes[0].name
    material = bpy.data.materials.new("NavVis_VertexColor_Material")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = color_name
    shader.inputs["Roughness"].default_value = 0.92
    shader.inputs["Metallic"].default_value = 0.0
    if "IOR Level" in shader.inputs:
        shader.inputs["IOR Level"].default_value = 0.20
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    links.new(output.inputs["Surface"], shader.outputs["BSDF"])
    return material, color_name


def add_lighting() -> None:
    world = bpy.data.worlds.new("NavVisWorld") if not bpy.data.worlds else bpy.data.worlds[0]
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.055, 0.065, 0.080, 1.0)
    background.inputs["Strength"].default_value = 0.45

    sun_data = bpy.data.lights.new("PreviewSun", type="SUN")
    sun_data.energy = 2.0
    sun_data.angle = math.radians(18.0)
    sun = bpy.data.objects.new("PreviewSun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(35), math.radians(-20), math.radians(-35))

    area_data = bpy.data.lights.new("PreviewArea", type="AREA")
    area_data.energy = 1400.0
    area_data.shape = "DISK"
    area_data.size = 6.0
    area = bpy.data.objects.new("PreviewArea", area_data)
    bpy.context.collection.objects.link(area)
    area.location = (7.5, 1.5, 7.5)


def main() -> None:
    args = arguments()
    source = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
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
    obj.name = f"SPARK_NavVis_{args.label}"
    material, color_name = vertex_color_material(obj.data)
    obj.data.materials.clear()
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True

    add_lighting()
    camera_data = bpy.data.cameras.new("PreviewCamera")
    camera = bpy.data.objects.new("PreviewCamera", camera_data)
    bpy.context.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    camera.data.clip_start = 0.02
    camera.data.clip_end = 1000.0

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.resolution_x
    scene.render.resolution_y = args.resolution_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.look = "AgX - Medium High Contrast"

    render_times = {}
    outputs = []
    for name, view in VIEWS.items():
        camera.location = view["location"]
        camera.data.lens = view["lens"]
        look_at(camera, view["target"])
        output = output_dir / f"{args.label}_{name}.png"
        scene.render.filepath = str(output)
        view_started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        render_times[name] = time.perf_counter() - view_started
        outputs.append(str(output))

    dimensions = [float(value) for value in obj.dimensions]
    bounds = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    bounds_min = [min(float(point[index]) for point in bounds) for index in range(3)]
    bounds_max = [max(float(point[index]) for point in bounds) for index in range(3)]
    report = {
        "schema": "spark_navvis_blender_preview_v1",
        "input": str(source),
        "label": args.label,
        "vertices": len(obj.data.vertices),
        "triangles": len(obj.data.polygons),
        "dimensions": dimensions,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "color_attribute": color_name,
        "material": {
            "metallic": 0.0,
            "roughness": 0.92,
            "vertex_color_driven": True,
        },
        "views": VIEWS,
        "outputs": outputs,
        "render_seconds": render_times,
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path = output_dir / f"{args.label}_preview_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
