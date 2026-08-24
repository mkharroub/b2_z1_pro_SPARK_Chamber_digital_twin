#!/usr/bin/env python3
"""Measure cold stage load and forced RGB rendering for one SPARK stage."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", type=Path)
parser.add_argument("--label", required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--warmup-frames", type=int, default=30)
parser.add_argument("--measure-frames", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def gpu_memory() -> dict:
    total_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
    used, total = [int(value.strip()) for value in total_query.split(",")]
    process_rows = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.splitlines()
    own_memory = None
    for row in process_rows:
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 2 and fields[0] == str(os.getpid()):
            try:
                own_memory = int(fields[1])
            except ValueError:
                pass
    return {"gpu_used_mib": used, "gpu_total_mib": total, "process_gpu_mib": own_memory}


def main() -> None:
    stage_path = args_cli.stage.expanduser().resolve()
    report_path = args_cli.report.expanduser().resolve()
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite {report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    memory_before = gpu_memory()
    started = time.perf_counter()
    if not sim_utils.open_stage(str(stage_path)):
        raise RuntimeError(f"Could not open {stage_path}")
    while sim_utils.is_stage_loading():
        simulation_app.update()
    # Include one application update so the composition is usable by Kit.
    simulation_app.update()
    load_seconds = time.perf_counter() - started
    memory_loaded = gpu_memory()

    camera = rep.create.camera(position=(17.5, -9.0, 8.0), look_at=(7.5, 2.5, 0.8))
    render_product = rep.create.render_product(camera, (args_cli.width, args_cli.height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach([render_product])
    rep.orchestrator.preview()

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(args_cli.warmup_frames):
        simulation_app.update()
    memory_warm = gpu_memory()

    started = time.perf_counter()
    for _ in range(args_cli.measure_frames):
        simulation_app.update()
    render_seconds = time.perf_counter() - started
    memory_end = gpu_memory()

    payload = {
        "schema": "spark_navvis_stage_benchmark_v1",
        "label": args_cli.label,
        "stage": str(stage_path),
        "stage_size_bytes": stage_path.stat().st_size,
        "resolution": [args_cli.width, args_cli.height],
        "load_seconds": load_seconds,
        "warmup_frames": args_cli.warmup_frames,
        "measure_frames": args_cli.measure_frames,
        "rgb_render_product_active": True,
        "render_seconds": render_seconds,
        "application_update_fps_with_rgb_product": args_cli.measure_frames / render_seconds,
        "memory_before": memory_before,
        "memory_after_stage_load": memory_loaded,
        "memory_after_render_warmup": memory_warm,
        "memory_after_measurement": memory_end,
    }
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    timeline.stop()
    annotator.detach([render_product])


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
