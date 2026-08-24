#!/usr/bin/env python3
"""Quantitatively evaluate pretrained Unitree B2 policies in RobotLab.

This is deliberately separate from ``play_b2_onnx.py``.  It configures one
deterministic environment, asserts the complete 45-observation/12-action
contract, records simulator-time telemetry, and supports both the StepIt ONNX
actor and the rl_sar v2.3 TorchScript actor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


ROBOT_LAB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STEPIT_POLICY = Path.home() / "stepit_zoo" / "unitree_b2_robot_lab_rough" / "actor.onnx"
DEFAULT_RLSAR_POLICY = Path.home() / "rl_sar" / "src" / "rl_sar" / "models" / "b2" / "robot_lab" / "policy.pt"
DEFAULT_RESULTS_DIR = ROBOT_LAB_ROOT / "results" / "b2_policy_eval"
DEFAULT_TASK = "RobotLab-Isaac-Velocity-Rough-Unitree-B2-v0"
SPARK_PROJECT_ROOT = Path.home() / "isaac_projects" / "b2_z1_pro_SPARK_Chamber_digital_twin"
DEFAULT_SPARK_SCENE = SPARK_PROJECT_ROOT / "isaac" / "scenes" / "spark_b2_locomotion_eval_v002.usda"
SPARK_OPEN_STAIR_COLLISION_V001 = (
    SPARK_PROJECT_ROOT / "assets" / "spark_chamber" / "collisions" / "stairs_collision_v001.usda"
)
SPARK_OPEN_STAIR_COLLISION_V002 = (
    SPARK_PROJECT_ROOT / "assets" / "spark_chamber" / "collisions" / "stairs_collision_v002.usda"
)
SPARK_OPEN_STAIR_VISUAL_V001 = (
    SPARK_PROJECT_ROOT / "assets" / "spark_chamber" / "usd" / "stairs_v001_base.usd"
)
SPARK_OPEN_STAIR_VISUAL_V002 = SPARK_PROJECT_ROOT / "assets" / "spark_chamber" / "CAD" / "StairsV1.usd"

EXPECTED_JOINT_NAMES = [
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
]
EXPECTED_DEFAULT_JOINT_POS = [0.0, 0.8, -1.5] * 4
EXPECTED_ACTION_SCALE = [0.125, 0.25, 0.25] * 4
EXPECTED_JOINT_STIFFNESS = [160.0] * 12
EXPECTED_JOINT_DAMPING = [5.0] * 12
EXPECTED_FOOT_NAMES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
EXPECTED_OBSERVATION_DIM = 45
EXPECTED_ACTION_DIM = 12
EXPECTED_OBSERVATION_TERMS = [
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos",
    "joint_vel",
    "actions",
]
EXPECTED_OBSERVATION_TERM_DIMS = [(3,), (3,), (3,), (12,), (12,), (12,)]
EXPECTED_PHYSICS_DT = 0.005
EXPECTED_DECIMATION = 4
EXPECTED_STEP_DT = 0.020
SPARK_STAIR_RISER_M = 0.20
SPARK_STAIR_TREAD_M = 0.35
SPARK_STAIR_WIDTH_M = 1.18
SPARK_STAIR_RISERS = 7
SPARK_STAIR_LANDING_M = 1.20
SPARK_STAIR_APPROACH_M = 1.50
SPARK_STAIR_COMPLETION_MARGIN_M = 0.45
SPARK_STAIR_BOUNDARY_MARGIN_M = 3.50
SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V001_M = [0.10, 0.30, 0.50, 0.70, 0.90, 1.10, 1.40]
SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V002_M = [0.20, 0.40, 0.60, 0.80, 1.00, 1.20, 1.40]
SPARK_OPEN_TREAD_THICKNESS_M = 0.09
SPARK_SCENE_STAIR_DIRECTION_XY = (0.05038076032310765, 0.9987300831502309)
SPARK_SCENE_STAIR_ENTRY_CENTER_XY = (2.1621939771063996, -0.6369106410341507)
SPARK_SCENE_STAIR_HEADING_RAD = 1.5203942291739452
SPARK_SCENE_FLOOR_START_XY = (-4.4221218315654305, -0.8355430728251696)
SPARK_SCENE_FLOOR_START_YAW_RAD = 0.046593850573539


def _bounded_float(lower: float, upper: float):
    def parse(value: str) -> float:
        parsed = float(value)
        if not lower <= parsed <= upper:
            raise argparse.ArgumentTypeError(f"expected a value in [{lower}, {upper}], got {parsed}")
        return parsed

    return parse


parser = argparse.ArgumentParser(description="Controlled Unitree B2 pretrained-policy evaluator.")
parser.add_argument("--task", default=DEFAULT_TASK, help="Registered RobotLab task.")
parser.add_argument("--policy", choices=("stepit", "rlsar", "auto"), default="stepit")
parser.add_argument("--policy-path", type=Path, default=None, help="Optional override for the selected policy artifact.")
parser.add_argument("--stepit-policy-path", type=Path, default=None, help="StepIt artifact override for auto mode.")
parser.add_argument("--rlsar-policy-path", type=Path, default=None, help="rl_sar artifact override for auto mode.")
parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"), required=True)
parser.add_argument(
    "--terrain",
    choices=(
        "plane",
        "pyramid_stairs",
        "pyramid_stairs_inv",
        "boxes",
        "rough",
        "slopes",
        "all",
        "spark_stairs",
        "spark_stairs_open",
        "spark_stairs_open_v001",
        "spark_stairs_open_v002",
        "spark_scene",
    ),
    default="plane",
)
parser.add_argument("--scene", type=Path, default=DEFAULT_SPARK_SCENE, help="Derived SPARK scene for spark_scene mode.")
parser.add_argument(
    "--start",
    choices=("floor", "stair"),
    default="floor",
    help="Robot start preset for spark_scene mode.",
)
parser.add_argument("--keyboard", action="store_true", help="Drive the manager command with Isaac Lab Se2Keyboard.")
parser.add_argument(
    "--demo-script",
    action="store_true",
    help="Run the physically simulated StepIt-floor to rl_sar-stair SPARK route state machine.",
)
parser.add_argument(
    "--transition-mode",
    choices=("instant", "smooth"),
    default="instant",
    help="Actor handoff used by auto/demo mode; instant preserves the historical v002 baseline.",
)
parser.add_argument(
    "--demo-floor-speed",
    type=float,
    default=0.50,
    help="Maximum StepIt speed in the scripted route; --command VX remains the rl_sar stair speed.",
)
parser.add_argument(
    "--transition-blend-duration",
    type=_bounded_float(0.5, 1.0),
    default=0.75,
    help="Simulator-time smoothstep blend duration for --transition-mode smooth.",
)
parser.add_argument(
    "--transition-stable-duration",
    type=float,
    default=0.50,
    help="Continuous low-speed/four-foot-contact dwell required before blending.",
)
parser.add_argument(
    "--transition-settle-timeout",
    type=float,
    default=5.0,
    help="Maximum stopped settling time; timeout terminates instead of forcing an unsafe switch.",
)
parser.add_argument("--transition-max-linear-speed", type=float, default=0.08)
parser.add_argument("--transition-max-yaw-rate", type=float, default=0.15)
parser.add_argument(
    "--transition-command-ramp-duration",
    type=float,
    default=1.0,
    help="Simulator-time smoothstep ramp from zero to stair-forward command after blending.",
)
parser.add_argument(
    "--transition-max-action-rate",
    type=float,
    default=25.0,
    help="Per-component raw-action rate limit (policy units/s) during blend and command ramp.",
)
parser.add_argument(
    "--transition-max-joint-target-rate",
    type=float,
    default=5.0,
    help="Per-joint processed-target rate limit (rad/s) during blend and command ramp.",
)
parser.add_argument("--output", type=Path, default=None, help="Optional additional JSON summary output path.")
parser.add_argument("--terrain-difficulty", type=_bounded_float(0.0, 1.0), default=0.0)
parser.add_argument("--terrain-seed", type=int, default=42)
parser.add_argument("--stair-riser", type=float, default=None, help="Exact stair riser height in metres.")
parser.add_argument("--stair-tread", type=float, default=None, help="Exact stair tread depth in metres.")
parser.add_argument("--stair-risers", type=int, default=SPARK_STAIR_RISERS, help="Riser count for spark_stairs.")
parser.add_argument("--stair-width", type=float, default=SPARK_STAIR_WIDTH_M, help="Clear stair width for spark_stairs.")
parser.add_argument(
    "--stair-landing", type=float, default=SPARK_STAIR_LANDING_M, help="Upper landing length for spark_stairs."
)
parser.add_argument("--duration", type=float, default=15.0, help="Requested simulator-time duration in seconds.")
parser.add_argument(
    "--stop-after",
    type=float,
    default=None,
    help="For a controlled transition test, replace the requested command with zero after this simulated time.",
)
parser.add_argument("--steady-state-start", type=float, default=2.0)
parser.add_argument("--report-interval", type=float, default=0.5, help="Console reporting period in simulator seconds.")
parser.add_argument("--seed", type=int, default=42, help="RobotLab environment seed.")
parser.add_argument("--training-randomization", action="store_true", help="Retain training noise/domain randomization.")
parser.add_argument("--follow-robot", action="store_true", help="Track the live robot root in visual mode.")
parser.add_argument(
    "--camera-mode",
    choices=("side", "stair_side", "chase", "overhead", "free"),
    default="free",
    help="Viewer/capture preset. side and chase follow the live asset root; stair_side is fixed in world space.",
)
parser.add_argument("--camera-distance", type=float, default=None)
parser.add_argument("--camera-height", type=float, default=None)
parser.add_argument("--camera-target-height", type=float, default=None)
parser.add_argument("--camera-lateral-offset", type=float, default=None)
parser.add_argument(
    "--camera-show-occluders",
    action="store_true",
    help="In full-SPARK stair_side mode, retain the visual-only scan/compressor instead of the default analysis cutaway.",
)
parser.add_argument("--video", action="store_true", help="Record the configured camera using Gym RecordVideo.")
parser.add_argument("--video-dir", type=Path, default=DEFAULT_RESULTS_DIR / "videos")
parser.add_argument("--stair-assist", action="store_true", help="Apply conservative pose-based outer-loop stair alignment.")
parser.add_argument("--stair-assist-lateral-gain", type=float, default=0.60)
parser.add_argument("--stair-assist-heading-gain", type=float, default=1.20)
parser.add_argument("--stair-assist-max-vy", type=float, default=0.15)
parser.add_argument("--stair-assist-max-wz", type=float, default=0.35)
parser.add_argument(
    "--stair-start-lateral-offset",
    type=float,
    default=0.0,
    help="Initial offset in metres toward the staircase's positive lateral normal.",
)
parser.add_argument(
    "--stair-start-heading-offset",
    type=float,
    default=0.0,
    help="Initial heading offset in radians, positive counter-clockwise from ascent.",
)
parser.add_argument(
    "--stair-start-approach-offset",
    type=float,
    default=0.0,
    help="Extra initial approach distance in metres; positive starts farther from the first tread.",
)
parser.add_argument(
    "--allow-competing-gpu-process",
    action="store_true",
    help="Continue after reporting a >=1 GiB competing compute process; results retain the process list.",
)
parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

if args_cli.duration <= 0.0:
    parser.error("--duration must be positive")
if args_cli.stop_after is not None and not 0.0 < args_cli.stop_after < args_cli.duration:
    parser.error("--stop-after must be greater than zero and less than --duration")
if args_cli.steady_state_start < 0.0:
    parser.error("--steady-state-start must be non-negative")
if args_cli.report_interval <= 0.0:
    parser.error("--report-interval must be positive")
if args_cli.stair_riser is not None and args_cli.stair_riser <= 0.0:
    parser.error("--stair-riser must be positive")
if args_cli.stair_tread is not None and args_cli.stair_tread <= 0.0:
    parser.error("--stair-tread must be positive")
if args_cli.stair_risers < 2:
    parser.error("--stair-risers must be at least 2")
if args_cli.stair_width <= 0.0:
    parser.error("--stair-width must be positive")
if args_cli.stair_landing <= 0.0:
    parser.error("--stair-landing must be positive")
if (args_cli.stair_riser is not None or args_cli.stair_tread is not None) and args_cli.terrain not in (
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "spark_stairs",
):
    parser.error("--stair-riser/--stair-tread require a stair terrain")
if args_cli.terrain in ("spark_stairs_open", "spark_stairs_open_v001", "spark_stairs_open_v002") and (
    args_cli.stair_riser is not None or args_cli.stair_tread is not None
):
    parser.error("STEP-derived open-stair modes use exact CAD dimensions and do not accept geometry overrides")
if args_cli.stair_assist and args_cli.terrain not in (
    "spark_stairs",
    "spark_stairs_open",
    "spark_stairs_open_v001",
    "spark_stairs_open_v002",
):
    if args_cli.terrain != "spark_scene":
        parser.error("--stair-assist requires spark_stairs, spark_stairs_open, or spark_scene")
if args_cli.terrain != "spark_scene" and args_cli.start != "floor":
    parser.error("--start stair requires --terrain spark_scene")
if (
    args_cli.terrain == "spark_scene"
    and args_cli.stair_assist
    and args_cli.start != "stair"
    and not args_cli.demo_script
    and not (args_cli.policy == "auto" and args_cli.keyboard)
):
    parser.error(
        "--stair-assist in spark_scene mode requires --start stair, --demo-script, "
        "or interactive --policy auto"
    )
if args_cli.stair_start_approach_offset <= -SPARK_STAIR_APPROACH_M + 0.25:
    parser.error("--stair-start-approach-offset leaves less than 0.25 m of approach")
if args_cli.keyboard and args_cli.headless:
    parser.error("--keyboard requires visual mode (omit --headless)")
if args_cli.demo_script and (args_cli.policy != "auto" or args_cli.terrain != "spark_scene" or args_cli.start != "floor"):
    parser.error("--demo-script requires --policy auto --terrain spark_scene --start floor")
if args_cli.demo_script and args_cli.keyboard:
    parser.error("--demo-script and --keyboard are separate control modes")
if args_cli.transition_mode == "smooth" and args_cli.policy != "auto":
    parser.error("--transition-mode smooth requires --policy auto")
for option_name in (
    "transition_stable_duration",
    "transition_settle_timeout",
    "transition_max_linear_speed",
    "transition_max_yaw_rate",
    "transition_command_ramp_duration",
    "transition_max_action_rate",
    "transition_max_joint_target_rate",
):
    if getattr(args_cli, option_name) <= 0.0:
        parser.error(f"--{option_name.replace('_', '-')} must be positive")
if args_cli.transition_settle_timeout < args_cli.transition_stable_duration:
    parser.error("--transition-settle-timeout must be at least --transition-stable-duration")
if args_cli.demo_floor_speed <= 0.0:
    parser.error("--demo-floor-speed must be positive")
if args_cli.policy != "auto" and (args_cli.stepit_policy_path is not None or args_cli.rlsar_policy_path is not None):
    parser.error("--stepit-policy-path/--rlsar-policy-path require --policy auto")
if args_cli.policy == "auto" and args_cli.policy_path is not None:
    parser.error("--policy-path is ambiguous in auto mode; use the actor-specific path options")
if args_cli.follow_robot and args_cli.headless and not args_cli.video:
    parser.error("--follow-robot requires visual mode (omit --headless)")
for option_name in ("camera_distance", "camera_height"):
    value = getattr(args_cli, option_name)
    if value is not None and value <= 0.0:
        parser.error(f"--{option_name.replace('_', '-')} must be positive")
for option_name in (
    "stair_assist_lateral_gain",
    "stair_assist_heading_gain",
    "stair_assist_max_vy",
    "stair_assist_max_wz",
):
    if getattr(args_cli, option_name) < 0.0:
        parser.error(f"--{option_name.replace('_', '-')} must be non-negative")


def gpu_preflight() -> dict[str, Any]:
    """Verify host GPU availability before Kit starts."""
    query = [
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,compute_mode",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(query, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"GPU preflight failed before Isaac Sim launch: {exc}") from exc

    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("GPU preflight returned no NVIDIA GPUs")
    fields = [part.strip() for part in rows[0].split(",")]
    if len(fields) != 8:
        raise RuntimeError(f"Unexpected nvidia-smi output: {rows[0]!r}")
    gpu = {
        "index": int(fields[0]),
        "name": fields[1],
        "driver_version": fields[2],
        "memory_total_mib": float(fields[3]),
        "memory_used_mib": float(fields[4]),
        "memory_free_mib": float(fields[5]),
        "utilization_percent": float(fields[6]),
        "compute_mode": fields[7],
    }
    if "RTX 5090" not in gpu["name"]:
        raise RuntimeError(f"Expected RTX 5090, detected {gpu['name']!r}")
    if gpu["memory_free_mib"] < 4096.0:
        raise RuntimeError(f"Only {gpu['memory_free_mib']:.0f} MiB GPU memory is free")

    process_query = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    processes = subprocess.run(process_query, check=True, capture_output=True, text=True, timeout=15)
    gpu["compute_processes"] = [line.strip() for line in processes.stdout.splitlines() if line.strip()]
    major_processes = []
    for line in gpu["compute_processes"]:
        try:
            used_mib = float(line.rsplit(",", 1)[1].strip())
        except (ValueError, IndexError):
            continue
        if used_mib >= 1024.0:
            major_processes.append(line)
    gpu["major_compute_processes"] = major_processes
    if major_processes and not args_cli.allow_competing_gpu_process:
        raise RuntimeError(f"Major competing GPU compute process(es) detected: {major_processes}")
    if major_processes:
        print(f"[PREFLIGHT] WARNING: continuing with explicitly allowed competing process(es): {major_processes}")

    print(
        "[PREFLIGHT] "
        f"GPU={gpu['name']} driver={gpu['driver_version']} free={gpu['memory_free_mib']:.0f} MiB "
        f"utilization={gpu['utilization_percent']:.0f}% compute_processes={gpu['compute_processes']}"
    )
    return gpu


GPU_PREFLIGHT = gpu_preflight()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Isaac Sim / Isaac Lab imports must happen after AppLauncher starts Kit.
import gymnasium as gym
import numpy as np
import onnxruntime as ort
import torch
import trimesh

import isaaclab.envs.mdp as isaaclab_mdp
import isaaclab_tasks  # noqa: F401
import omni.usd
import robot_lab.tasks  # noqa: F401
from pxr import UsdGeom
from isaaclab.assets import AssetBaseCfg
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import math as math_utils
from isaaclab.utils import configclass
from isaaclab_tasks.utils import parse_env_cfg


def spark_stairs_terrain(
    difficulty: float, cfg: "SparkStairsTerrainCfg"
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate one straight SPARK-matched flight with simple watertight collision boxes."""
    del difficulty
    meshes: list[trimesh.Trimesh] = []
    ground_height = 0.10
    ground_center = (cfg.size[0] / 2.0, cfg.size[1] / 2.0, -ground_height / 2.0)
    meshes.append(
        trimesh.creation.box(
            (cfg.size[0], cfg.size[1], ground_height),
            trimesh.transformations.translation_matrix(ground_center),
        )
    )

    stair_start_x = cfg.spawn_x + cfg.approach_distance
    stair_center_y = cfg.size[1] / 2.0
    # Six treads lead to the seventh (landing) riser for the measured SPARK flight.
    for riser_index in range(1, cfg.num_risers):
        height = riser_index * cfg.riser_height
        center = (
            stair_start_x + (riser_index - 0.5) * cfg.tread_depth,
            stair_center_y,
            height / 2.0,
        )
        meshes.append(
            trimesh.creation.box(
                (cfg.tread_depth, cfg.stair_width, height),
                trimesh.transformations.translation_matrix(center),
            )
        )

    landing_height = cfg.num_risers * cfg.riser_height
    landing_start_x = stair_start_x + (cfg.num_risers - 1) * cfg.tread_depth
    landing_center = (landing_start_x + cfg.landing_length / 2.0, stair_center_y, landing_height / 2.0)
    meshes.append(
        trimesh.creation.box(
            (cfg.landing_length, cfg.stair_width, landing_height),
            trimesh.transformations.translation_matrix(landing_center),
        )
    )

    # TerrainGenerator recenters both the mesh and this deliberately selected robot spawn point.
    origin = np.array((cfg.spawn_x, stair_center_y, 0.0), dtype=np.float64)
    return meshes, origin


@configclass
class SparkStairsTerrainCfg(SubTerrainBaseCfg):
    """Configuration for the isolated scan-validated SPARK staircase."""

    function = spark_stairs_terrain
    riser_height: float = SPARK_STAIR_RISER_M
    tread_depth: float = SPARK_STAIR_TREAD_M
    stair_width: float = SPARK_STAIR_WIDTH_M
    num_risers: int = SPARK_STAIR_RISERS
    landing_length: float = SPARK_STAIR_LANDING_M
    approach_distance: float = SPARK_STAIR_APPROACH_M
    spawn_x: float = SPARK_STAIR_BOUNDARY_MARGIN_M


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_none_if_present(obj: object | None, name: str) -> None:
    if obj is not None and hasattr(obj, name):
        setattr(obj, name, None)


def configure_deterministic_events(env_cfg) -> None:
    """Remove stochastic dynamics while retaining a known fixed contact material."""
    events = getattr(env_cfg, "events", None)
    if events is None:
        return

    material = getattr(events, "randomize_rigid_body_material", None)
    if material is not None:
        material.params["static_friction_range"] = (0.8, 0.8)
        material.params["dynamic_friction_range"] = (0.8, 0.8)
        material.params["restitution_range"] = (0.0, 0.0)
        material.params["num_buckets"] = 1

    for name in (
        "randomize_rigid_body_mass_base",
        "randomize_rigid_body_mass_others",
        "randomize_com_positions",
        "randomize_apply_external_force_torque",
        "randomize_actuator_gains",
        "randomize_push_robot",
        "push_robot",
    ):
        set_none_if_present(events, name)

    reset_joints = getattr(events, "randomize_reset_joints", None)
    if reset_joints is not None:
        reset_joints.params["position_range"] = (1.0, 1.0)
        reset_joints.params["velocity_range"] = (0.0, 0.0)

    reset_base = getattr(events, "randomize_reset_base", None)
    if reset_base is not None:
        reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


def configure_command(env_cfg, command: tuple[float, float, float]) -> None:
    """Configure a resampling-safe, exact body-frame command."""
    command_cfg = env_cfg.commands.base_velocity
    # The base class has no RobotLab 0.2 m/s threshold or pit-specific override.
    command_cfg.class_type = isaaclab_mdp.UniformVelocityCommand
    command_cfg.heading_command = False
    command_cfg.rel_heading_envs = 0.0
    command_cfg.rel_standing_envs = 0.0
    command_cfg.resampling_time_range = (10.0, 10.0)
    command_cfg.ranges.lin_vel_x = (command[0], command[0])
    command_cfg.ranges.lin_vel_y = (command[1], command[1])
    command_cfg.ranges.ang_vel_z = (command[2], command[2])
    command_cfg.ranges.heading = None
    command_cfg.debug_vis = False


def configure_camera(env_cfg, terrain_metadata: dict[str, Any]) -> dict[str, Any]:
    """Apply a reproducible viewer/capture preset."""
    mode = args_cli.camera_mode
    if args_cli.follow_robot and mode == "free":
        mode = "chase"
    metadata = {
        "camera_mode": mode,
        "camera_follows_live_robot": mode in ("side", "chase", "overhead"),
        "camera_distance_m": None,
        "camera_height_m": None,
        "camera_target_height_m": None,
        "camera_lateral_offset_m": None,
        "camera_visual_cutaway": False,
        "camera_cutaway_hidden_prims": [],
    }
    if mode == "free":
        return metadata

    defaults = {
        "side": (3.2, 0.95, 0.45, 0.0),
        "stair_side": (5.5, 1.8, 0.75, 0.0),
        "chase": (3.2, 1.5, 0.45, 1.1),
        "overhead": (6.0, 6.0, 0.0, 0.0),
    }
    distance, height, target_height, lateral = defaults[mode]
    distance = float(args_cli.camera_distance if args_cli.camera_distance is not None else distance)
    height = float(args_cli.camera_height if args_cli.camera_height is not None else height)
    target_height = float(
        args_cli.camera_target_height if args_cli.camera_target_height is not None else target_height
    )
    lateral = float(args_cli.camera_lateral_offset if args_cli.camera_lateral_offset is not None else lateral)

    if mode == "stair_side":
        approach = float(terrain_metadata.get("stair_approach_distance_m") or SPARK_STAIR_APPROACH_M)
        stair_run = float(terrain_metadata.get("stair_run_m") or 6 * SPARK_STAIR_TREAD_M)
        landing = float(terrain_metadata.get("stair_landing_length_m") or SPARK_STAIR_LANDING_M)
        direction = np.asarray(terrain_metadata.get("stair_ascent_direction_xy") or (1.0, 0.0), dtype=np.float64)
        centerline_origin = np.asarray(
            terrain_metadata.get("stair_centerline_origin_xy") or (approach, 0.0), dtype=np.float64
        )
        flight_center = centerline_origin + direction * (0.5 * (stair_run + landing))
        side_normal = np.asarray((-direction[1], direction[0]), dtype=np.float64)
        # The full SPARK scan occludes the +X side of this stair. View that
        # composed scene from the opposite side while preserving the clear
        # isolated-stair viewpoint.
        side_sign = 1.0 if terrain_metadata.get("terrain") == "spark_scene" else -1.0
        eye_xy = flight_center + side_sign * distance * side_normal + lateral * direction
        look_xy = flight_center + lateral * direction
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.eye = (float(eye_xy[0]), float(eye_xy[1]), height)
        env_cfg.viewer.lookat = (float(look_xy[0]), float(look_xy[1]), target_height)
    else:
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        if mode == "side":
            env_cfg.viewer.eye = (0.0, -distance, height)
            env_cfg.viewer.lookat = (0.0, lateral, target_height)
        elif mode == "chase":
            env_cfg.viewer.eye = (-distance, -lateral, height)
            env_cfg.viewer.lookat = (0.0, 0.0, target_height)
        elif mode == "overhead":
            env_cfg.viewer.eye = (-0.2 * distance, lateral, height)
            env_cfg.viewer.lookat = (0.0, 0.0, target_height)

    metadata.update(
        {
            "camera_distance_m": distance,
            "camera_height_m": height,
            "camera_target_height_m": target_height,
            "camera_lateral_offset_m": lateral,
        }
    )
    return metadata


def apply_camera_visual_cutaway(camera_metadata: dict[str, Any], terrain_metadata: dict[str, Any]) -> None:
    """Hide visual-only SPARK occluders for the fixed staircase analysis view."""
    if (
        camera_metadata["camera_mode"] != "stair_side"
        or terrain_metadata.get("terrain") != "spark_scene"
        or args_cli.camera_show_occluders
    ):
        return

    stage = omni.usd.get_context().get_stage()
    hidden: list[str] = []
    for path in (
        "/World/envs/env_0/SPARKScene/SPARKSource/scanverse1clean",
        "/World/envs/env_0/SPARKScene/SPARKSource/LAIKA_gas_compressor_v3",
    ):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"Expected SPARK visual occluder is missing: {path}")
        UsdGeom.Imageable(prim).MakeInvisible()
        hidden.append(path)
    camera_metadata["camera_visual_cutaway"] = True
    camera_metadata["camera_cutaway_hidden_prims"] = hidden
    print(f"[CAMERA] stair_side analysis cutaway hid visual-only prims: {hidden}")


def wrap_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def compute_stair_assist_command(
    nominal_command: tuple[float, float, float], lateral_error: float, heading_error: float
) -> tuple[float, float, float]:
    """Return a bounded body-frame command without changing the low-level actor."""
    vy = float(
        np.clip(
            -args_cli.stair_assist_lateral_gain * lateral_error,
            -args_cli.stair_assist_max_vy,
            args_cli.stair_assist_max_vy,
        )
    )
    wz = float(
        np.clip(
            -args_cli.stair_assist_heading_gain * heading_error - 0.35 * lateral_error,
            -args_cli.stair_assist_max_wz,
            args_cli.stair_assist_max_wz,
        )
    )
    return float(nominal_command[0]), vy, wz


def set_manager_command(env, command: tuple[float, float, float]) -> None:
    term = env.command_manager.get_term("base_velocity")
    expected = torch.tensor(command, dtype=term.vel_command_b.dtype, device=term.vel_command_b.device)
    term.vel_command_b[0].copy_(expected)


def configure_terrain(env_cfg) -> dict[str, Any]:
    terrain_name = args_cli.terrain
    difficulty = float(args_cli.terrain_difficulty)
    metadata: dict[str, Any] = {
        "terrain": terrain_name,
        "terrain_difficulty": difficulty,
        "terrain_seed": int(args_cli.terrain_seed),
        "terrain_subtype": None,
        "geometry_version": None,
        "stair_riser_m": None,
        "stair_tread_m": None,
        "stair_transitions": None,
        "stair_total_rise_m": None,
        "stair_width_m": None,
        "stair_landing_length_m": None,
        "stair_approach_distance_m": None,
        "stair_run_m": None,
        "stair_completion_distance_m": None,
        "stair_geometry_source": None,
        "stair_surface_heights_m": None,
        "stair_tread_thickness_m": None,
        "stair_collision_asset": None,
        "stair_ascent_direction_xy": None,
        "stair_centerline_origin_xy": None,
        "stair_heading_rad": None,
        "scene_path": None,
        "start_preset": None,
        "stair_start_lateral_offset_m": float(args_cli.stair_start_lateral_offset),
        "stair_start_heading_offset_rad": float(args_cli.stair_start_heading_offset),
        "stair_start_approach_offset_m": float(args_cli.stair_start_approach_offset),
    }

    terrain_cfg = env_cfg.scene.terrain
    set_none_if_present(env_cfg.curriculum, "terrain_levels")
    if terrain_name == "plane":
        terrain_cfg.terrain_type = "plane"
        terrain_cfg.terrain_generator = None
        terrain_cfg.max_init_terrain_level = None
        env_cfg.scene.height_scanner = None
        env_cfg.observations.policy.height_scan = None
        env_cfg.observations.critic.height_scan = None
        return metadata

    if terrain_name == "spark_scene":
        scene_path = args_cli.scene.expanduser().resolve()
        if not scene_path.is_file():
            raise FileNotFoundError(f"Missing derived SPARK scene: {scene_path}")
        # The derived layer deactivates the source scene's ground. Keep
        # RobotLab's plane so ray-caster sensors retain their configured
        # /World/ground target while composing the rest of the SPARK scene.
        terrain_cfg.terrain_type = "plane"
        terrain_cfg.terrain_generator = None
        terrain_cfg.max_init_terrain_level = None
        env_cfg.scene.height_scanner = None
        env_cfg.observations.policy.height_scan = None
        env_cfg.observations.critic.height_scan = None
        set_none_if_present(env_cfg.terminations, "terrain_out_of_bounds")
        env_cfg.scene.spark_scene = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/SPARKScene",
            spawn=sim_utils.UsdFileCfg(usd_path=str(scene_path)),
        )

        # Derived visual-only scene revisions (for example NavVis v003) may
        # inherit the corrected v002 locomotion/collision layer without
        # carrying "v002" in their own filename.  Inspect the lightweight
        # USDA composition text as well as the stem so telemetry describes
        # the collision that is actually composed.  This affects metadata
        # only; the stage and controller pipeline remain untouched.
        scene_layer_text = ""
        if scene_path.suffix.lower() in (".usda", ".usd"):
            try:
                scene_layer_text = scene_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                scene_layer_text = ""
        scene_is_v002 = "v002" in scene_path.stem.lower() or any(
            marker in scene_layer_text
            for marker in (
                "spark_b2_locomotion_eval_v002.usda",
                "stairs_collision_v002.usda",
                "v002_corrected_cad_20260811",
            )
        )
        surface_heights = (
            SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V002_M
            if scene_is_v002
            else SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V001_M
        )
        collision_asset = SPARK_OPEN_STAIR_COLLISION_V002 if scene_is_v002 else SPARK_OPEN_STAIR_COLLISION_V001
        geometry_version = "v002_corrected_cad_20260811" if scene_is_v002 else "v001_incorrect_cad_historical"
        direction = np.asarray(SPARK_SCENE_STAIR_DIRECTION_XY, dtype=np.float64)
        normal = np.asarray((-direction[1], direction[0]), dtype=np.float64)
        entry = np.asarray(SPARK_SCENE_STAIR_ENTRY_CENTER_XY, dtype=np.float64)
        if args_cli.start == "stair":
            actual_approach = SPARK_STAIR_APPROACH_M + float(args_cli.stair_start_approach_offset)
            start_xy = (
                entry
                - actual_approach * direction
                + float(args_cli.stair_start_lateral_offset) * normal
            )
            start_yaw = SPARK_SCENE_STAIR_HEADING_RAD + float(args_cli.stair_start_heading_offset)
        else:
            actual_approach = SPARK_STAIR_APPROACH_M if args_cli.demo_script else None
            start_xy = np.asarray(SPARK_SCENE_FLOOR_START_XY, dtype=np.float64)
            start_yaw = SPARK_SCENE_FLOOR_START_YAW_RAD
        default_z = float(env_cfg.scene.robot.init_state.pos[2])
        env_cfg.scene.robot.init_state.pos = (float(start_xy[0]), float(start_xy[1]), default_z)
        env_cfg.scene.robot.init_state.rot = (
            math.cos(0.5 * start_yaw),
            0.0,
            0.0,
            math.sin(0.5 * start_yaw),
        )

        metadata.update(
            {
                "terrain_subtype": (
                    "derived_finalscenenew_step_collision_v002_corrected"
                    if scene_is_v002
                    else "derived_finalscenenew_step_collision_v001_historical"
                ),
                "geometry_version": geometry_version,
                "stair_riser_m": SPARK_STAIR_RISER_M,
                "stair_tread_m": SPARK_STAIR_TREAD_M,
                "stair_transitions": SPARK_STAIR_RISERS,
                "stair_total_rise_m": surface_heights[-1],
                "stair_width_m": SPARK_STAIR_WIDTH_M,
                "stair_landing_length_m": SPARK_STAIR_LANDING_M,
                "stair_approach_distance_m": actual_approach,
                "stair_run_m": 6 * SPARK_STAIR_TREAD_M,
                "stair_completion_distance_m": (
                    actual_approach + 6 * SPARK_STAIR_TREAD_M + SPARK_STAIR_COMPLETION_MARGIN_M
                    if actual_approach is not None
                    else None
                ),
                "stair_geometry_source": (
                    "corrected 2026-08-11 STEP/GLB/USD plus primitive collision v002"
                    if scene_is_v002
                    else "historical incorrect CAD plus primitive collision v001"
                ),
                "stair_surface_heights_m": list(surface_heights),
                "stair_tread_thickness_m": SPARK_OPEN_TREAD_THICKNESS_M,
                "stair_collision_asset": str(collision_asset),
                "stair_ascent_direction_xy": list(SPARK_SCENE_STAIR_DIRECTION_XY),
                "stair_centerline_origin_xy": list(SPARK_SCENE_STAIR_ENTRY_CENTER_XY),
                "stair_heading_rad": SPARK_SCENE_STAIR_HEADING_RAD,
                "scene_path": str(scene_path),
                "start_preset": args_cli.start,
            }
        )
        return metadata

    if terrain_name in ("spark_stairs_open", "spark_stairs_open_v001", "spark_stairs_open_v002"):
        is_v002 = terrain_name == "spark_stairs_open_v002"
        collision_asset = SPARK_OPEN_STAIR_COLLISION_V002 if is_v002 else SPARK_OPEN_STAIR_COLLISION_V001
        visual_asset = SPARK_OPEN_STAIR_VISUAL_V002 if is_v002 else SPARK_OPEN_STAIR_VISUAL_V001
        visual_scale = (1.0, 1.0, 1.0) if is_v002 else (0.01, 0.01, 0.01)
        surface_heights = (
            SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V002_M
            if is_v002
            else SPARK_OPEN_TREAD_SURFACE_HEIGHTS_V001_M
        )
        geometry_version = "v002_corrected_cad_20260811" if is_v002 else "v001_incorrect_cad_historical"
        if not collision_asset.is_file():
            raise FileNotFoundError(f"Missing STEP-faithful stair collision: {collision_asset}")
        if not visual_asset.is_file():
            raise FileNotFoundError(f"Missing STEP-faithful stair visual: {visual_asset}")
        terrain_cfg.terrain_type = "plane"
        terrain_cfg.terrain_generator = None
        terrain_cfg.max_init_terrain_level = None
        env_cfg.scene.height_scanner = None
        env_cfg.observations.policy.height_scan = None
        env_cfg.observations.critic.height_scan = None
        set_none_if_present(env_cfg.terminations, "terrain_out_of_bounds")

        # Rotate STEP-local ascent (-Y) to evaluator forward (+X). The additional
        # translation puts the first leading edge at x=1.50 m and centers the
        # 1.18 m flight on world y=0.
        env_cfg.scene.spark_stairs_open = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/SparkStairsOpen",
            spawn=sim_utils.UsdFileCfg(usd_path=str(collision_asset)),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.25, -1.21, 0.0),
                rot=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
            ),
        )
        env_cfg.scene.spark_stairs_open_visual = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/SparkStairsOpenVisual",
            spawn=sim_utils.UsdFileCfg(usd_path=str(visual_asset), scale=visual_scale),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.25, -1.21, 0.0),
                rot=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
            ),
        )
        default_z = float(env_cfg.scene.robot.init_state.pos[2])
        start_yaw = float(args_cli.stair_start_heading_offset)
        env_cfg.scene.robot.init_state.pos = (
            -float(args_cli.stair_start_approach_offset),
            float(args_cli.stair_start_lateral_offset),
            default_z,
        )
        env_cfg.scene.robot.init_state.rot = (
            math.cos(0.5 * start_yaw),
            0.0,
            0.0,
            math.sin(0.5 * start_yaw),
        )
        actual_approach = SPARK_STAIR_APPROACH_M + float(args_cli.stair_start_approach_offset)
        stair_run = 6 * SPARK_STAIR_TREAD_M
        metadata.update(
            {
                "terrain_subtype": (
                    "step_ap242_open_riser_v002_corrected_20260811"
                    if is_v002
                    else "step_ap242_open_riser_v001_incorrect_historical"
                ),
                "geometry_version": geometry_version,
                "stair_riser_m": SPARK_STAIR_RISER_M,
                "stair_tread_m": SPARK_STAIR_TREAD_M,
                "stair_transitions": SPARK_STAIR_RISERS,
                "stair_total_rise_m": surface_heights[-1],
                "stair_width_m": SPARK_STAIR_WIDTH_M,
                "stair_landing_length_m": SPARK_STAIR_LANDING_M,
                "stair_approach_distance_m": actual_approach,
                "stair_run_m": stair_run,
                "stair_completion_distance_m": actual_approach
                + stair_run
                + SPARK_STAIR_COMPLETION_MARGIN_M,
                "stair_geometry_source": (
                    "corrected 2026-08-11 Onshape AP242 StairsV1.step; primitive reconstruction v002"
                    if is_v002
                    else "historical incorrect Onshape AP242 StairsV1.step; primitive reconstruction v001"
                ),
                "stair_surface_heights_m": list(surface_heights),
                "stair_tread_thickness_m": SPARK_OPEN_TREAD_THICKNESS_M,
                "stair_collision_asset": str(collision_asset),
                "stair_ascent_direction_xy": [1.0, 0.0],
                "stair_centerline_origin_xy": [SPARK_STAIR_APPROACH_M, 0.0],
                "stair_heading_rad": 0.0,
            }
        )
        return metadata

    generator = deepcopy(terrain_cfg.terrain_generator)
    if generator is None:
        raise RuntimeError("Selected rough terrain but task has no terrain generator")

    if terrain_name == "spark_stairs":
        riser = float(args_cli.stair_riser or SPARK_STAIR_RISER_M)
        tread = float(args_cli.stair_tread or SPARK_STAIR_TREAD_M)
        transitions = int(args_cli.stair_risers)
        width = float(args_cli.stair_width)
        landing = float(args_cli.stair_landing)
        approach = SPARK_STAIR_APPROACH_M
        spawn_x = SPARK_STAIR_BOUNDARY_MARGIN_M
        stair_run = (transitions - 1) * tread
        completion_distance = approach + stair_run + SPARK_STAIR_COMPLETION_MARGIN_M

        # RobotLab's terrain-out-of-bounds termination reserves a three-metre edge buffer.
        # Keep the entire controlled trial inside that buffer while the returned terrain
        # origin places the nominal robot spawn exactly ``approach`` metres before the first riser.
        generator.size = (
            spawn_x + approach + stair_run + landing + SPARK_STAIR_BOUNDARY_MARGIN_M,
            max(width + 2.0 * SPARK_STAIR_BOUNDARY_MARGIN_M, 8.0),
        )
        generator.border_width = 0.0
        generator.seed = int(args_cli.terrain_seed)
        generator.curriculum = False
        generator.difficulty_range = (difficulty, difficulty)
        generator.num_rows = 1
        generator.num_cols = 1
        generator.use_cache = False
        generator.color_scheme = "none"
        generator.sub_terrains = {
            "spark_stairs": SparkStairsTerrainCfg(
                proportion=1.0,
                riser_height=riser,
                tread_depth=tread,
                stair_width=width,
                num_risers=transitions,
                landing_length=landing,
                approach_distance=approach,
                spawn_x=spawn_x,
            )
        }
        terrain_cfg.terrain_type = "generator"
        terrain_cfg.terrain_generator = generator
        terrain_cfg.max_init_terrain_level = 0
        metadata.update(
            {
                "terrain_subtype": "scan_validated_straight_flight",
                "stair_riser_m": riser,
                "stair_tread_m": tread,
                "stair_transitions": transitions,
                "stair_total_rise_m": transitions * riser,
                "stair_width_m": width,
                "stair_landing_length_m": landing,
                "stair_approach_distance_m": approach,
                "stair_run_m": stair_run,
                "stair_completion_distance_m": completion_distance,
                "stair_geometry_source": "SPARK CAD plus aligned scan cross-check",
                "stair_surface_heights_m": [riser_index * riser for riser_index in range(1, transitions + 1)],
                "stair_tread_thickness_m": None,
                "stair_ascent_direction_xy": [1.0, 0.0],
                "stair_centerline_origin_xy": [approach, 0.0],
                "stair_heading_rad": 0.0,
            }
        )
        return metadata

    mapping = {
        "pyramid_stairs": "pyramid_stairs",
        "pyramid_stairs_inv": "pyramid_stairs_inv",
        "boxes": "boxes",
        "rough": "random_rough",
        "slopes": "hf_pyramid_slope",
    }
    if terrain_name != "all":
        subtype_name = mapping[terrain_name]
        if subtype_name not in generator.sub_terrains:
            raise RuntimeError(f"Terrain generator has no subtype {subtype_name!r}")
        subtype = deepcopy(generator.sub_terrains[subtype_name])
        subtype.proportion = 1.0
        generator.sub_terrains = {subtype_name: subtype}
        metadata["terrain_subtype"] = subtype_name
    else:
        metadata["terrain_subtype"] = "seeded_training_mixture"

    generator.seed = int(args_cli.terrain_seed)
    generator.curriculum = False
    generator.difficulty_range = (difficulty, difficulty)
    generator.num_rows = 1
    generator.num_cols = 1
    generator.use_cache = False
    terrain_cfg.terrain_generator = generator
    terrain_cfg.max_init_terrain_level = 0

    if terrain_name in ("pyramid_stairs", "pyramid_stairs_inv"):
        subtype_name = mapping[terrain_name]
        stair_cfg = generator.sub_terrains[subtype_name]
        if args_cli.stair_riser is not None:
            stair_cfg.step_height_range = (float(args_cli.stair_riser), float(args_cli.stair_riser))
        if args_cli.stair_tread is not None:
            stair_cfg.step_width = float(args_cli.stair_tread)
        low, high = stair_cfg.step_height_range
        actual_riser = low + difficulty * (high - low)
        tread = float(stair_cfg.step_width)
        num_steps_x = (generator.size[0] - 2 * stair_cfg.border_width - stair_cfg.platform_width) // (2 * tread) + 1
        num_steps_y = (generator.size[1] - 2 * stair_cfg.border_width - stair_cfg.platform_width) // (2 * tread) + 1
        transitions = int(min(num_steps_x, num_steps_y)) + 1
        metadata.update(
            {
                "stair_riser_m": float(actual_riser),
                "stair_tread_m": tread,
                "stair_transitions": transitions,
                "stair_total_rise_m": float(transitions * actual_riser),
            }
        )
    return metadata


class StepItPolicy:
    def __init__(self, path: Path, device: str):
        del device
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        if len(self.session.get_inputs()) != 1 or len(self.session.get_outputs()) != 1:
            raise RuntimeError("StepIt ONNX actor must have exactly one input and one output")
        self.input_meta = self.session.get_inputs()[0]
        self.output_meta = self.session.get_outputs()[0]
        if self.input_meta.shape != [1, 1, EXPECTED_OBSERVATION_DIM]:
            raise RuntimeError(f"Unexpected StepIt input shape: {self.input_meta.shape}")
        if self.output_meta.shape != [1, 1, EXPECTED_ACTION_DIM]:
            raise RuntimeError(f"Unexpected StepIt output shape: {self.output_meta.shape}")

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        observation_np = np.ascontiguousarray(observation.detach().cpu().numpy().astype(np.float32, copy=False))
        model_input = observation_np[:, None, :]
        raw_output = self.session.run([self.output_meta.name], {self.input_meta.name: model_input})[0]
        if raw_output.shape != (1, 1, EXPECTED_ACTION_DIM):
            raise RuntimeError(f"Unexpected StepIt runtime output shape: {raw_output.shape}")
        return torch.from_numpy(np.ascontiguousarray(raw_output[:, 0, :])).to(observation.device)


class RlSarPolicy:
    def __init__(self, path: Path, device: str):
        self.model = torch.jit.load(str(path), map_location=device)
        self.model.eval()

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        output = self.model(observation)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise RuntimeError(f"rl_sar policy returned {type(output).__name__}, expected torch.Tensor")
        if tuple(output.shape) != (1, EXPECTED_ACTION_DIM):
            raise RuntimeError(f"Unexpected rl_sar runtime output shape: {tuple(output.shape)}")
        return output


def extract_policy_observation(observations) -> torch.Tensor:
    if isinstance(observations, tuple):
        observations = observations[0]
    if not isinstance(observations, dict) or "policy" not in observations:
        raise RuntimeError(f"Expected observation dictionary with 'policy', got {type(observations).__name__}")
    policy_obs = observations["policy"]
    if tuple(policy_obs.shape) != (1, EXPECTED_OBSERVATION_DIM):
        raise RuntimeError(f"Expected policy observation (1,45), got {tuple(policy_obs.shape)}")
    return policy_obs


def tensor_list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]


def assert_close(label: str, actual: torch.Tensor, expected: list[float], atol: float = 1.0e-6) -> None:
    expected_tensor = torch.tensor(expected, dtype=actual.dtype, device=actual.device).reshape(actual.shape)
    if not torch.allclose(actual, expected_tensor, rtol=0.0, atol=atol):
        raise RuntimeError(f"{label} mismatch: actual={tensor_list(actual)}, expected={expected}")


def resolved_actuator_parameter(robot, parameter_name: str) -> torch.Tensor:
    """Resolve an explicit-actuator parameter into the articulation joint order."""
    values = torch.full((robot.num_joints,), torch.nan, dtype=torch.float32, device=robot.device)
    for actuator in robot.actuators.values():
        values[actuator.joint_indices] = getattr(actuator, parameter_name)[0]
    if torch.any(torch.isnan(values)):
        raise RuntimeError(f"Actuator parameter {parameter_name!r} did not resolve for every joint")
    return values


def assert_command_contract(env, policy_obs: torch.Tensor, command: tuple[float, float, float]) -> None:
    expected = list(command)
    assert_close("policy observation command indices 6:9", policy_obs[0, 6:9], expected)
    manager_command = env.command_manager.get_command("base_velocity")[0]
    assert_close("command-manager buffer", manager_command, expected)
    if not torch.equal(policy_obs[0, 6:9], manager_command):
        raise RuntimeError(
            "Actor command and command-manager buffer are not bit-identical: "
            f"actor={tensor_list(policy_obs[0, 6:9])}, manager={tensor_list(manager_command)}"
        )


def assert_runtime_contract(env, policy_obs: torch.Tensor, command: tuple[float, float, float]) -> dict[str, Any]:
    policy_terms = list(env.observation_manager.active_terms["policy"])
    policy_term_dims = list(env.observation_manager.group_obs_term_dim["policy"])
    if policy_terms != EXPECTED_OBSERVATION_TERMS:
        raise RuntimeError(f"Policy observation order mismatch: {policy_terms}")
    if policy_term_dims != EXPECTED_OBSERVATION_TERM_DIMS:
        raise RuntimeError(f"Policy observation term dimensions mismatch: {policy_term_dims}")

    policy_cfg = env.cfg.observations.policy
    if policy_cfg.base_lin_vel is not None or policy_cfg.height_scan is not None:
        raise RuntimeError("B2 actor unexpectedly receives base linear velocity or terrain heights")
    expected_scales = {
        "base_ang_vel": 0.25,
        "projected_gravity": 1.0,
        "velocity_commands": 1.0,
        "joint_pos": 1.0,
        "joint_vel": 0.05,
        "actions": 1.0,
    }
    actual_scales = {name: float(getattr(policy_cfg, name).scale) for name in expected_scales}
    for name, expected_scale in expected_scales.items():
        if not math.isclose(actual_scales[name], expected_scale, rel_tol=0.0, abs_tol=1.0e-12):
            raise RuntimeError(
                f"Policy observation scale mismatch for {name}: {actual_scales[name]}, expected {expected_scale}"
            )
    if not args_cli.training_randomization and policy_cfg.enable_corruption:
        raise RuntimeError("Policy observation corruption is enabled in deterministic evaluation")

    if env.action_manager.total_action_dim != EXPECTED_ACTION_DIM:
        raise RuntimeError(f"Action dimension is {env.action_manager.total_action_dim}, expected 12")
    if len(env.action_manager.active_terms) != 1 or env.action_manager.active_terms[0] != "joint_pos":
        raise RuntimeError(f"Unexpected action terms: {env.action_manager.active_terms}")

    action_term = env.action_manager.get_term("joint_pos")
    if type(action_term).__name__ != "JointPositionAction" or not action_term.cfg.use_default_offset:
        raise RuntimeError(
            "Expected absolute joint-position targets formed from raw_action * scale + default_pose, "
            f"got {type(action_term).__name__} with use_default_offset={action_term.cfg.use_default_offset}"
        )
    joint_names = list(action_term._joint_names)
    if joint_names != EXPECTED_JOINT_NAMES:
        raise RuntimeError(f"Resolved joint order mismatch: {joint_names}")
    joint_ids = action_term._joint_ids
    robot = env.scene["robot"]
    default_joint_pos = robot.data.default_joint_pos[0, joint_ids]
    assert_close("default joint pose", default_joint_pos, EXPECTED_DEFAULT_JOINT_POS)
    actuator_stiffness = resolved_actuator_parameter(robot, "stiffness")[joint_ids]
    actuator_damping = resolved_actuator_parameter(robot, "damping")[joint_ids]
    default_actuator_stiffness = robot.data.default_joint_stiffness[0, joint_ids]
    default_actuator_damping = robot.data.default_joint_damping[0, joint_ids]
    physx_joint_stiffness = robot.data.joint_stiffness[0, joint_ids]
    physx_joint_damping = robot.data.joint_damping[0, joint_ids]
    assert_close("default actuator stiffness (Kp)", default_actuator_stiffness, EXPECTED_JOINT_STIFFNESS)
    assert_close("default actuator damping (Kd)", default_actuator_damping, EXPECTED_JOINT_DAMPING)
    if not args_cli.training_randomization:
        assert_close("active actuator stiffness (Kp)", actuator_stiffness, EXPECTED_JOINT_STIFFNESS)
        assert_close("active actuator damping (Kd)", actuator_damping, EXPECTED_JOINT_DAMPING)
    # DCMotor is an explicit PD actuator: PhysX gains must stay zero so the
    # simulation does not apply a second implicit joint drive.
    assert_close("PhysX joint stiffness for explicit PD", physx_joint_stiffness, [0.0] * EXPECTED_ACTION_DIM)
    assert_close("PhysX joint damping for explicit PD", physx_joint_damping, [0.0] * EXPECTED_ACTION_DIM)
    action_offset = action_term._offset
    if not isinstance(action_offset, torch.Tensor):
        raise RuntimeError(f"Expected tensor action offset, got {type(action_offset).__name__}")
    assert_close("action default-pose offset", action_offset[0], EXPECTED_DEFAULT_JOINT_POS)

    action_scale = action_term._scale
    if isinstance(action_scale, (float, int)):
        action_scale = torch.full((1, EXPECTED_ACTION_DIM), float(action_scale), device=env.device)
    assert_close("action scale", action_scale[0], EXPECTED_ACTION_SCALE)

    if not math.isclose(float(env.physics_dt), EXPECTED_PHYSICS_DT, rel_tol=0.0, abs_tol=1.0e-12):
        raise RuntimeError(f"Physics dt is {env.physics_dt}, expected {EXPECTED_PHYSICS_DT}")
    if int(env.cfg.decimation) != EXPECTED_DECIMATION:
        raise RuntimeError(f"Decimation is {env.cfg.decimation}, expected {EXPECTED_DECIMATION}")
    if not math.isclose(float(env.step_dt), EXPECTED_STEP_DT, rel_tol=0.0, abs_tol=1.0e-12):
        raise RuntimeError(f"Environment period is {env.step_dt}, expected {EXPECTED_STEP_DT}")
    assert_command_contract(env, policy_obs, command)

    return {
        "observation_dim": int(policy_obs.shape[-1]),
        "observation_terms": policy_terms,
        "observation_term_dims": [list(shape) for shape in policy_term_dims],
        "observation_scales": actual_scales,
        "observation_corruption": bool(policy_cfg.enable_corruption),
        "action_dim": int(env.action_manager.total_action_dim),
        "action_interpretation": "absolute_target = default_joint_position + scale * raw_policy_action",
        "joint_names": joint_names,
        "default_joint_pos": tensor_list(default_joint_pos),
        "effective_joint_stiffness_kp": tensor_list(actuator_stiffness),
        "effective_joint_damping_kd": tensor_list(actuator_damping),
        "physx_joint_stiffness": tensor_list(physx_joint_stiffness),
        "physx_joint_damping": tensor_list(physx_joint_damping),
        "action_scale": tensor_list(action_scale[0]),
        "physics_dt": float(env.physics_dt),
        "decimation": int(env.cfg.decimation),
        "step_dt": float(env.step_dt),
        "command_observation_initial": tensor_list(policy_obs[0, 6:9]),
        "command_manager_initial": tensor_list(env.command_manager.get_command("base_velocity")[0]),
    }


def active_termination_reasons(env) -> list[str]:
    reasons = []
    for name in env.termination_manager.active_terms:
        if bool(env.termination_manager.get_term(name)[0].item()):
            reasons.append(name)
    return reasons


def finite_stats(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"mean": None, "min": None, "max": None}
    return {
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def smoothstep01(value: float) -> float:
    """C1-continuous interpolation on the closed unit interval."""
    clipped = float(np.clip(value, 0.0, 1.0))
    return clipped * clipped * (3.0 - 2.0 * clipped)


def apply_transition_rate_limits(
    desired_action: np.ndarray,
    previous_action: np.ndarray | None,
    previous_joint_targets: np.ndarray,
    default_joint_positions: np.ndarray,
    action_scales: np.ndarray,
    step_dt: float,
) -> tuple[np.ndarray, int, int]:
    """Limit a transition without changing RobotLab's action interpretation.

    The returned value remains a raw 12-D policy action.  Joint-target limiting
    is performed through the already-asserted affine RobotLab action mapping and
    converted back to raw action before ``env.step``.
    """
    limited_action = np.asarray(desired_action, dtype=np.float64).copy()
    action_limit_count = 0
    if previous_action is not None:
        max_action_delta = float(args_cli.transition_max_action_rate) * step_dt
        action_low = previous_action - max_action_delta
        action_high = previous_action + max_action_delta
        clipped_action = np.clip(limited_action, action_low, action_high)
        action_limit_count = int(np.count_nonzero(np.abs(clipped_action - limited_action) > 1.0e-10))
        limited_action = clipped_action

    desired_targets = default_joint_positions + action_scales * limited_action
    max_target_delta = float(args_cli.transition_max_joint_target_rate) * step_dt
    clipped_targets = np.clip(
        desired_targets,
        previous_joint_targets - max_target_delta,
        previous_joint_targets + max_target_delta,
    )
    target_limit_count = int(np.count_nonzero(np.abs(clipped_targets - desired_targets) > 1.0e-10))
    limited_action = (clipped_targets - default_joint_positions) / action_scales
    return limited_action, action_limit_count, target_limit_count


def summarize_transition_rows(rows: list[dict[str, Any]], step_dt: float) -> dict[str, Any] | None:
    """Summarize a selected handoff interval without inferring gait labels."""
    if not rows:
        return None

    def values(name: str) -> np.ndarray:
        return np.asarray([float(row[name]) for row in rows], dtype=np.float64)

    contact_counts = [int(row["foot_contact_count"]) for row in rows]
    source_delta = [
        float(row["transition_actor_action_delta_l2"])
        for row in rows
        if row["transition_actor_action_delta_l2"] is not None
    ]
    return {
        "start_sim_time_s": float(rows[0]["sim_time_s"]),
        "end_sim_time_s": float(rows[-1]["sim_time_s"]),
        "duration_s": float(len(rows) * step_dt),
        "sample_count": len(rows),
        "four_foot_contact_fraction": float(np.mean(np.asarray(contact_counts) == 4)),
        "minimum_foot_contact_count": min(contact_counts),
        "foot_contact_count_histogram": {
            str(count): int(sum(value == count for value in contact_counts)) for count in range(5)
        },
        "planar_body_speed_mean_mps": float(
            np.mean(np.hypot(values("actual_vx_b_mps"), values("actual_vy_b_mps")))
        ),
        "planar_body_speed_max_mps": float(
            np.max(np.hypot(values("actual_vx_b_mps"), values("actual_vy_b_mps")))
        ),
        "absolute_yaw_rate_max_radps": float(np.max(np.abs(values("actual_wz_b_radps")))),
        "vertical_body_velocity_rms_mps": rms(values("vertical_body_velocity_mps")),
        "roll_rms_rad": rms(values("roll_rad")),
        "pitch_rms_rad": rms(values("pitch_rad")),
        "action_rate_l2_mean_per_s": float(np.mean(values("action_rate_l2_per_s"))),
        "action_rate_l2_max_per_s": float(np.max(values("action_rate_l2_per_s"))),
        "joint_acceleration_rms_radps2": rms(values("joint_acceleration_rms_radps2")),
        "joint_acceleration_step_max_rms_radps2": float(np.max(values("joint_acceleration_rms_radps2"))),
        "absolute_mechanical_power_mean_w": float(np.mean(values("absolute_mechanical_power_w"))),
        "absolute_mechanical_power_max_w": float(np.max(values("absolute_mechanical_power_w"))),
        "joint_velocity_saturation_occurrences": int(
            sum(int(row["joint_velocity_saturation_count"]) for row in rows)
        ),
        "effort_saturation_occurrences": int(sum(int(row["effort_saturation_count"]) for row in rows)),
        "nonfoot_body_contact_occurrences": int(
            sum(int(row["nonfoot_body_contact_count"]) for row in rows)
        ),
        "base_contact_occurrences": int(sum(int(row["base_contact_count"]) for row in rows)),
        "action_rate_limited_component_occurrences": int(
            sum(int(row["transition_action_rate_limited_components"]) for row in rows)
        ),
        "joint_target_rate_limited_component_occurrences": int(
            sum(int(row["transition_joint_target_rate_limited_components"]) for row in rows)
        ),
        "actor_raw_action_disagreement_l2": finite_stats(np.asarray(source_delta, dtype=np.float64)),
    }


def rms(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(np.sqrt(np.mean(np.square(values))))


def filtered_contact_signal(signal: np.ndarray) -> np.ndarray:
    """Suppress isolated one-sample contact chatter at the 50 Hz policy rate."""
    signal = np.asarray(signal, dtype=bool)
    if signal.size < 3:
        return signal.copy()
    padded = np.pad(signal.astype(np.int8), (1, 1), mode="edge")
    return (padded[:-2] + padded[1:-1] + padded[2:]) >= 2


def touchdown_indices(signal: np.ndarray) -> np.ndarray:
    if signal.size < 2:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(~signal[:-1] & signal[1:]) + 1


def normalized_symmetry_error(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    denominator = 0.5 * (abs(left) + abs(right))
    return 0.0 if denominator < 1.0e-12 else abs(left - right) / denominator


def calculate_gait_metrics(
    *,
    step_dt: float,
    steady_mask: np.ndarray,
    body_heights: np.ndarray,
    vertical_velocities: np.ndarray,
    rolls: np.ndarray,
    pitches: np.ndarray,
    foot_contacts: np.ndarray,
    foot_heights: np.ndarray,
    foot_horizontal_speeds: np.ndarray,
    action_deltas: np.ndarray,
    joint_accelerations: np.ndarray,
    absolute_mechanical_power: np.ndarray,
    signed_mechanical_power: np.ndarray,
) -> dict[str, Any]:
    """Compute explicitly defined, approximate gait metrics from simulator state."""
    if not np.any(steady_mask):
        return {"available": False, "reason": "No steady-state samples"}

    indices = np.flatnonzero(steady_mask)
    start, stop = int(indices[0]), int(indices[-1]) + 1
    contact = np.asarray(foot_contacts[start:stop], dtype=bool)
    filtered = np.column_stack([filtered_contact_signal(contact[:, index]) for index in range(contact.shape[1])])
    foot_z = foot_heights[start:stop]
    foot_speed = foot_horizontal_speeds[start:stop]

    per_foot: dict[str, dict[str, Any]] = {}
    touchdown_times: dict[str, np.ndarray] = {}
    for foot_index, foot_name in enumerate(EXPECTED_FOOT_NAMES):
        stance = filtered[:, foot_index]
        swing = ~stance
        touchdowns = touchdown_indices(stance)
        touchdown_times[foot_name] = touchdowns.astype(np.float64) * step_dt
        stride_intervals = np.diff(touchdowns) * step_dt
        stride_frequency = float(1.0 / np.mean(stride_intervals)) if stride_intervals.size else None
        stance_baseline = float(np.median(foot_z[stance, foot_index])) if np.any(stance) else None
        if stance_baseline is not None and np.any(swing):
            swing_clearance = np.maximum(0.0, foot_z[swing, foot_index] - stance_baseline)
            clearance_mean = float(np.mean(swing_clearance))
            clearance_max = float(np.max(swing_clearance))
        else:
            clearance_mean = None
            clearance_max = None
        stance_slip = float(np.mean(foot_speed[stance, foot_index])) if np.any(stance) else None
        per_foot[foot_name] = {
            "duty_factor": float(np.mean(stance)),
            "touchdown_count": int(touchdowns.size),
            "stride_interval_count": int(stride_intervals.size),
            "stride_frequency_hz": stride_frequency,
            "stride_frequency_reliable": bool(stride_intervals.size >= 2),
            "stance_height_baseline_m": stance_baseline,
            "swing_clearance_mean_m": clearance_mean,
            "swing_clearance_max_m": clearance_max,
            "stance_slip_speed_mean_mps": stance_slip,
        }

    def side_mean(names: list[str], field: str) -> float | None:
        values = [per_foot[name][field] for name in names if per_foot[name][field] is not None]
        return float(np.mean(values)) if values else None

    left_names = ["FL_foot", "RL_foot"]
    right_names = ["FR_foot", "RR_foot"]
    symmetry: dict[str, Any] = {}
    for field in (
        "duty_factor",
        "stride_frequency_hz",
        "swing_clearance_mean_m",
        "stance_slip_speed_mean_mps",
    ):
        left = side_mean(left_names, field)
        right = side_mean(right_names, field)
        symmetry[field] = {
            "left_mean": left,
            "right_mean": right,
            "normalized_absolute_difference": normalized_symmetry_error(left, right),
        }

    def diagonal_pair(first: str, second: str) -> dict[str, Any]:
        first_index = EXPECTED_FOOT_NAMES.index(first)
        second_index = EXPECTED_FOOT_NAMES.index(second)
        first_touchdowns = touchdown_times[first]
        second_touchdowns = touchdown_times[second]
        first_intervals = np.diff(first_touchdowns)
        second_intervals = np.diff(second_touchdowns)
        intervals = np.concatenate([first_intervals, second_intervals])
        period = float(np.median(intervals)) if intervals.size else None
        if period is not None and first_touchdowns.size and second_touchdowns.size:
            offsets = np.asarray(
                [min(abs(time_value - other) for other in second_touchdowns) / period for time_value in first_touchdowns],
                dtype=np.float64,
            )
            mean_offset = float(np.mean(offsets))
            max_offset = float(np.max(offsets))
        else:
            offsets = np.empty(0)
            mean_offset = None
            max_offset = None
        return {
            "feet": [first, second],
            "contact_state_agreement_fraction": float(np.mean(filtered[:, first_index] == filtered[:, second_index])),
            "median_stride_period_s": period,
            "mean_nearest_touchdown_offset_cycles": mean_offset,
            "max_nearest_touchdown_offset_cycles": max_offset,
            "phase_measurement_reliable": bool(offsets.size >= 3 and intervals.size >= 4),
        }

    stride_frequencies = [
        metrics["stride_frequency_hz"]
        for metrics in per_foot.values()
        if metrics["stride_frequency_hz"] is not None and metrics["stride_frequency_reliable"]
    ]
    steady_action_deltas = action_deltas[start:stop]
    steady_joint_acc = joint_accelerations[start:stop]
    return {
        "available": True,
        "definition_notes": {
            "foot_contact": "three-sample majority-filtered net contact force >20 N at 50 Hz",
            "foot_clearance": "swing foot-link Z minus that foot's median stance Z; approximate, not sole clearance",
            "foot_slip": "mean horizontal foot-link speed during filtered stance",
            "action_rate": "raw policy action delta per 20 ms step and equivalent per-second norm",
            "mechanical_power": "sum over joints of applied torque times joint velocity",
            "phase": "nearest touchdown offsets within each expected diagonal pair; no gait label is inferred",
        },
        "body_height_mean_m": float(np.mean(body_heights[steady_mask])),
        "body_height_std_m": float(np.std(body_heights[steady_mask])),
        "vertical_body_velocity_rms_mps": rms(vertical_velocities[steady_mask]),
        "roll_rms_rad": rms(rolls[steady_mask]),
        "pitch_rms_rad": rms(pitches[steady_mask]),
        "per_foot": per_foot,
        "mean_stride_frequency_hz": float(np.mean(stride_frequencies)) if stride_frequencies else None,
        "contact_timing_reliable_all_feet": all(
            metrics["stride_frequency_reliable"] for metrics in per_foot.values()
        ),
        "left_right_symmetry": symmetry,
        "diagonal_pair_phase": {
            "FR_RL": diagonal_pair("FR_foot", "RL_foot"),
            "FL_RR": diagonal_pair("FL_foot", "RR_foot"),
        },
        "action_delta_l2_mean_per_step": None
        if steady_action_deltas.size == 0
        else float(np.mean(np.linalg.norm(steady_action_deltas, axis=1))),
        "action_rate_l2_mean_per_s": None
        if steady_action_deltas.size == 0
        else float(np.mean(np.linalg.norm(steady_action_deltas, axis=1)) / step_dt),
        "joint_acceleration_rms_radps2": rms(steady_joint_acc.reshape(-1)),
        "absolute_mechanical_power_mean_w": float(np.mean(absolute_mechanical_power[steady_mask])),
        "signed_mechanical_power_mean_w": float(np.mean(signed_mechanical_power[steady_mask])),
    }


def make_run_id(policy: str, terrain: str, difficulty: float, seed: int, command: tuple[float, float, float]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    command_text = "_".join(f"{value:+.2f}".replace("+", "p").replace("-", "m") for value in command)
    return f"{timestamp}_{policy}_{terrain}_d{difficulty:.3f}_seed{seed}_cmd_{command_text}"


def write_results(rows: list[dict[str, Any]], summary: dict[str, Any], results_dir: Path, run_id: str) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{run_id}.csv"
    json_path = results_dir / f"{run_id}.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return csv_path, json_path


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reports CUDA unavailable after Isaac Sim launch")
    cuda_name = torch.cuda.get_device_name(0)
    if "RTX 5090" not in cuda_name:
        raise RuntimeError(f"PyTorch expected RTX 5090, detected {cuda_name!r}")

    command = tuple(float(value) for value in args_cli.command)
    if args_cli.policy == "auto":
        policy_paths = {
            "stepit": (args_cli.stepit_policy_path or DEFAULT_STEPIT_POLICY).expanduser().resolve(),
            "rlsar": (args_cli.rlsar_policy_path or DEFAULT_RLSAR_POLICY).expanduser().resolve(),
        }
    else:
        default_policy_path = DEFAULT_STEPIT_POLICY if args_cli.policy == "stepit" else DEFAULT_RLSAR_POLICY
        policy_paths = {args_cli.policy: (args_cli.policy_path or default_policy_path).expanduser().resolve()}
    for policy_name, artifact_path in policy_paths.items():
        if not artifact_path.is_file():
            raise FileNotFoundError(f"{policy_name} policy artifact not found: {artifact_path}")
    policy_hashes = {name: sha256_file(path) for name, path in policy_paths.items()}
    planned_run_id = make_run_id(
        args_cli.policy, args_cli.terrain, args_cli.terrain_difficulty, args_cli.seed, command
    )

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=True)
    env_cfg.seed = int(args_cli.seed)
    env_cfg.scene.num_envs = 1
    env_cfg.observations.policy.enable_corruption = bool(args_cli.training_randomization)
    set_none_if_present(env_cfg.curriculum, "command_levels_lin_vel")
    set_none_if_present(env_cfg.curriculum, "command_levels_ang_vel")
    set_none_if_present(env_cfg.curriculum, "terrain_levels")
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), float(args_cli.duration) + 1.0)
    configure_command(env_cfg, command)
    terrain_metadata = configure_terrain(env_cfg)
    if not args_cli.training_randomization:
        configure_deterministic_events(env_cfg)
    camera_metadata = configure_camera(env_cfg, terrain_metadata)

    policies: dict[str, StepItPolicy | RlSarPolicy] = {}
    for policy_name, artifact_path in policy_paths.items():
        policies[policy_name] = (
            StepItPolicy(artifact_path, args_cli.device)
            if policy_name == "stepit"
            else RlSarPolicy(artifact_path, args_cli.device)
        )
    active_policy_name = (
        "stepit" if args_cli.policy == "auto" and args_cli.start == "floor" else "rlsar"
        if args_cli.policy == "auto"
        else args_cli.policy
    )

    print(
        f"[CONFIG] policy={args_cli.policy} artifacts="
        f"{ {name: {'path': str(path), 'sha256': policy_hashes[name]} for name, path in policy_paths.items()} }"
    )
    print(f"[CONFIG] command={command} terrain={terrain_metadata}")
    print(f"[CONFIG] camera={camera_metadata} stair_assist={args_cli.stair_assist}")
    print(
        f"[CONFIG] duration={args_cli.duration:.3f}s seed={args_cli.seed} "
        f"training_randomization={args_cli.training_randomization} headless={args_cli.headless}"
    )

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    apply_camera_visual_cutaway(camera_metadata, terrain_metadata)
    if args_cli.video:
        video_dir = args_cli.video_dir.expanduser().resolve()
        video_dir.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            step_trigger=lambda step: step == 0,
            video_length=int(math.ceil(float(args_cli.duration) / EXPECTED_STEP_DT)),
            name_prefix=planned_run_id,
            disable_logger=True,
        )
    unwrapped = env.unwrapped
    try:
        reset_result = env.reset()
        observations = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        set_manager_command(unwrapped, command)
        observations = unwrapped.observation_manager.compute()
        policy_obs = extract_policy_observation(observations)
        contract = assert_runtime_contract(unwrapped, policy_obs, command)
        with torch.inference_mode():
            first_action = policies[active_policy_name](policy_obs)
        if tuple(first_action.shape) != (1, EXPECTED_ACTION_DIM):
            raise RuntimeError(f"Policy action shape is {tuple(first_action.shape)}, expected (1,12)")

        print("[ASSERT] Runtime policy/control contract passed:")
        print(json.dumps(contract, indent=2))

        robot = unwrapped.scene["robot"]
        foot_body_ids, resolved_foot_names = robot.find_bodies(EXPECTED_FOOT_NAMES, preserve_order=True)
        if resolved_foot_names != EXPECTED_FOOT_NAMES:
            raise RuntimeError(f"Resolved foot-body order mismatch: {resolved_foot_names}")
        action_term = unwrapped.action_manager.get_term("joint_pos")
        transition_default_joint_positions = np.asarray(contract["default_joint_pos"], dtype=np.float64)
        transition_action_scales = np.asarray(contract["action_scale"], dtype=np.float64)
        contact_sensor = unwrapped.scene.sensors.get("contact_forces")
        foot_mask: torch.Tensor | None = None
        base_mask: torch.Tensor | None = None
        contact_occurrences_by_body: dict[str, int] = {}
        contact_foot_indices: list[int] = []
        if contact_sensor is not None:
            contact_body_names = list(contact_sensor.body_names)
            foot_mask = torch.tensor(
                [name.endswith("_foot") for name in contact_body_names], dtype=torch.bool, device=unwrapped.device
            )
            base_mask = torch.tensor(
                [name == "base_link" for name in contact_body_names], dtype=torch.bool, device=unwrapped.device
            )
            contact_occurrences_by_body = {name: 0 for name in contact_body_names}
            missing_contact_feet = [name for name in EXPECTED_FOOT_NAMES if name not in contact_body_names]
            if missing_contact_feet:
                raise RuntimeError(f"Contact sensor is missing foot bodies: {missing_contact_feet}")
            contact_foot_indices = [contact_body_names.index(name) for name in EXPECTED_FOOT_NAMES]
        else:
            raise RuntimeError("B2 gait evaluation requires the configured contact-force sensor")

        initial_pos = robot.data.root_pos_w[0].detach().clone()
        _, _, initial_yaw_tensor = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
        initial_yaw = float(initial_yaw_tensor[0].item())
        last_wrapped_yaw = initial_yaw
        yaw_unwrapped = initial_yaw
        stair_trial = args_cli.terrain in (
            "spark_stairs",
            "spark_stairs_open",
            "spark_stairs_open_v001",
            "spark_stairs_open_v002",
        ) or (
            args_cli.terrain == "spark_scene" and args_cli.start == "stair"
        ) or args_cli.demo_script
        stair_direction = np.asarray(
            terrain_metadata.get("stair_ascent_direction_xy") or (1.0, 0.0), dtype=np.float64
        )
        stair_direction /= np.linalg.norm(stair_direction)
        stair_normal = np.asarray((-stair_direction[1], stair_direction[0]), dtype=np.float64)
        stair_centerline_origin = np.asarray(
            terrain_metadata.get("stair_centerline_origin_xy") or tensor_list(initial_pos[:2]), dtype=np.float64
        )
        stair_target_heading = float(terrain_metadata.get("stair_heading_rad") or initial_yaw)

        keyboard_controller = None
        keyboard_state = {"requested_mode": active_policy_name, "reset_requested": False}
        if args_cli.keyboard:
            keyboard_controller = Se2Keyboard(
                Se2KeyboardCfg(v_x_sensitivity=1.0, v_y_sensitivity=0.5, omega_z_sensitivity=1.0)
            )
            keyboard_controller.add_callback("R", lambda: keyboard_state.__setitem__("reset_requested", True))
            if args_cli.policy == "auto":
                keyboard_controller.add_callback("F", lambda: keyboard_state.__setitem__("requested_mode", "stepit"))
                keyboard_controller.add_callback("G", lambda: keyboard_state.__setitem__("requested_mode", "rlsar"))
            print(keyboard_controller)
            print("[INFO] Click the viewport; use arrow keys and Z/X. L=stop, R=reset.")
            if args_cli.policy == "auto":
                print(
                    f"[INFO] Auto mode: F=floor/StepIt, G=stair/rl_sar "
                    f"(transition={args_cli.transition_mode})."
                )

        demo_state = "floor_stand" if args_cli.demo_script else None
        demo_state_start_s = 0.0
        demo_prealign_xy = stair_centerline_origin - 1.80 * stair_direction
        demo_policy_mode_transitions = [{"sim_time_s": 0.0, "policy_mode": active_policy_name, "reason": "initial"}]
        pending_policy_mode: str | None = None
        policy_switch_ready_time_s: float | None = None
        policy_switch_stand_s = 0.75
        transition_stable_steps = 0
        transition_settle_started_time_s: float | None = None
        transition_blend_started_time_s: float | None = None
        transition_blend_completed_time_s: float | None = None
        transition_command_ramp_completed_time_s: float | None = None
        transition_failure_reason: str | None = None
        transition_action_rate_limited_occurrences = 0
        transition_joint_target_rate_limited_occurrences = 0

        step_dt = float(unwrapped.step_dt)
        max_steps = int(math.ceil(float(args_cli.duration) / step_dt))
        report_every = max(1, int(round(float(args_cli.report_interval) / step_dt)))
        velocity_history: deque[tuple[float, np.ndarray]] = deque()
        rows: list[dict[str, Any]] = []
        raw_actions: list[np.ndarray] = []
        velocity_samples: list[np.ndarray] = []
        tracking_error_samples: list[np.ndarray] = []
        body_height_samples: list[float] = []
        vertical_velocity_samples: list[float] = []
        roll_samples: list[float] = []
        pitch_samples: list[float] = []
        foot_contact_samples: list[np.ndarray] = []
        foot_height_samples: list[np.ndarray] = []
        foot_horizontal_speed_samples: list[np.ndarray] = []
        action_delta_samples: list[np.ndarray] = []
        joint_acceleration_samples: list[np.ndarray] = []
        absolute_mechanical_power_samples: list[float] = []
        signed_mechanical_power_samples: list[float] = []
        previous_action: np.ndarray | None = None
        velocity_saturation_occurrences = 0
        torque_saturation_occurrences = 0
        body_contact_occurrences = 0
        base_contact_occurrences = 0
        fall_status = False
        reset_status = False
        termination_reason = "duration_reached"
        staircase_completed = False
        highest_completed_riser = 0
        max_stair_progress = 0.0
        max_elevation_gain = 0.0
        max_stair_elevation_above_ground = 0.0
        pre_stair_ground_displacement_z = 0.0
        stair_completion_time: float | None = None
        stair_first_reached_times_s: dict[int, float] = {}
        landing_reached = False
        landing_reached_time: float | None = None
        landing_support_steps = 0
        landing_support_duration_s = 0.0
        landing_stable_support = False
        required_landing_support_s = 0.50
        demo_alignment_stable_steps = 0

        wall_start = time.perf_counter()
        completed_steps = 0
        for step_index in range(max_steps):
            sim_time_before_step = step_index * step_dt
            if keyboard_controller is not None and keyboard_state["reset_requested"]:
                reset_result = env.reset()
                observations = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                keyboard_controller.reset()
                keyboard_state["reset_requested"] = False
                reset_status = True
                initial_pos = robot.data.root_pos_w[0].detach().clone()
                _, _, reset_yaw_tensor = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
                initial_yaw = float(reset_yaw_tensor[0].item())
                last_wrapped_yaw = initial_yaw
                yaw_unwrapped = initial_yaw
                print(f"[KEYBOARD] Environment reset at sim={sim_time_before_step:.2f}s")

            current_pos = robot.data.root_pos_w[0]
            _, _, current_yaw_tensor = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
            current_yaw = float(current_yaw_tensor[0].item())
            current_xy = current_pos[:2].detach().cpu().numpy().astype(np.float64, copy=True)
            current_lateral_error = float(np.dot(current_xy - stair_centerline_origin, stair_normal))
            current_heading_error = wrap_angle(current_yaw - stair_target_heading)
            pre_step_body_lin_vel = robot.data.root_lin_vel_b[0].detach()
            pre_step_body_ang_vel = robot.data.root_ang_vel_b[0].detach()
            pre_step_planar_speed = float(torch.linalg.vector_norm(pre_step_body_lin_vel[:2]).item())
            pre_step_abs_yaw_rate = abs(float(pre_step_body_ang_vel[2].item()))
            pre_step_foot_forces = torch.linalg.vector_norm(contact_sensor.data.net_forces_w[0], dim=-1)
            pre_step_four_foot_contact = bool(
                torch.all(pre_step_foot_forces[contact_foot_indices] > 20.0).item()
            )
            transition_stable_now = bool(
                pre_step_planar_speed <= float(args_cli.transition_max_linear_speed)
                and pre_step_abs_yaw_rate <= float(args_cli.transition_max_yaw_rate)
                and pre_step_four_foot_contact
            )

            if args_cli.policy == "auto" and keyboard_controller is not None:
                requested_mode = str(keyboard_state["requested_mode"])
                if requested_mode != active_policy_name and pending_policy_mode is None:
                    pending_policy_mode = requested_mode
                    policy_switch_ready_time_s = sim_time_before_step + policy_switch_stand_s
                    keyboard_controller.reset()
                    print(
                        f"[POLICY] Stopped handoff {active_policy_name}->{pending_policy_mode} "
                        f"began at sim={sim_time_before_step:.2f}s"
                    )
                if pending_policy_mode is not None and sim_time_before_step >= float(policy_switch_ready_time_s):
                    active_policy_name = pending_policy_mode
                    pending_policy_mode = None
                    policy_switch_ready_time_s = None
                    demo_policy_mode_transitions.append(
                        {"sim_time_s": sim_time_before_step, "policy_mode": active_policy_name, "reason": "keyboard"}
                    )
                    print(f"[POLICY] Active mode={active_policy_name} at sim={sim_time_before_step:.2f}s")

            nominal_command = (
                (0.0, 0.0, 0.0)
                if landing_reached
                or (args_cli.stop_after is not None and step_index * step_dt >= args_cli.stop_after)
                else command
            )
            if keyboard_controller is not None:
                keyboard_command = keyboard_controller.advance().detach().cpu().reshape(-1).tolist()
                nominal_command = tuple(float(value) for value in keyboard_command[:3])

            if args_cli.demo_script:
                time_in_demo_state = sim_time_before_step - demo_state_start_s
                if demo_state == "floor_stand":
                    nominal_command = (0.0, 0.0, 0.0)
                    if time_in_demo_state >= 1.0:
                        demo_state = "floor_nav"
                        demo_state_start_s = sim_time_before_step
                        print(f"[DEMO] floor_nav at sim={sim_time_before_step:.2f}s target={demo_prealign_xy.tolist()}")
                elif demo_state == "floor_nav":
                    delta_xy = demo_prealign_xy - current_xy
                    distance = float(np.linalg.norm(delta_xy))
                    desired_heading = math.atan2(float(delta_xy[1]), float(delta_xy[0]))
                    waypoint_heading_error = wrap_angle(desired_heading - current_yaw)
                    body_lateral_error = float(-math.sin(current_yaw) * delta_xy[0] + math.cos(current_yaw) * delta_xy[1])
                    forward = min(float(args_cli.demo_floor_speed), max(0.10, 0.60 * distance))
                    if abs(waypoint_heading_error) > 1.0:
                        forward = 0.0
                    else:
                        forward *= max(0.20, math.cos(waypoint_heading_error))
                    nominal_command = (
                        forward,
                        float(np.clip(0.30 * body_lateral_error, -0.12, 0.12)),
                        float(np.clip(1.50 * waypoint_heading_error, -0.50, 0.50)),
                    )
                    # StepIt has a practical low-command dead band near a point target.
                    # A 0.35 m capture radius still leaves 1.45--2.15 m of open
                    # approach for the stair actor and prevents the route state
                    # machine from waiting forever on centimetre-level odometry.
                    if distance <= 0.35:
                        demo_state = "floor_stop"
                        demo_state_start_s = sim_time_before_step
                        nominal_command = (0.0, 0.0, 0.0)
                        print(f"[DEMO] floor_stop at sim={sim_time_before_step:.2f}s")
                elif demo_state == "floor_stop":
                    nominal_command = (0.0, 0.0, 0.0)
                    if time_in_demo_state >= 0.75:
                        demo_state = "stair_align"
                        demo_state_start_s = sim_time_before_step
                        print(f"[DEMO] stair_align at sim={sim_time_before_step:.2f}s")
                elif demo_state == "stair_align":
                    nominal_command = (
                        0.0,
                        0.0,
                        float(np.clip(-1.20 * current_heading_error, -0.50, 0.50)),
                    )
                    demo_alignment_stable_steps = (
                        demo_alignment_stable_steps + 1 if abs(current_heading_error) < 0.06 else 0
                    )
                    if demo_alignment_stable_steps * step_dt >= 0.50:
                        demo_state = (
                            "transition_settle" if args_cli.transition_mode == "smooth" else "policy_switch_stand"
                        )
                        demo_state_start_s = sim_time_before_step
                        nominal_command = (0.0, 0.0, 0.0)
                        transition_settle_started_time_s = (
                            sim_time_before_step if args_cli.transition_mode == "smooth" else None
                        )
                        transition_stable_steps = 0
                        print(f"[DEMO] {demo_state} at sim={sim_time_before_step:.2f}s")
                elif demo_state == "policy_switch_stand":
                    nominal_command = (0.0, 0.0, 0.0)
                    if time_in_demo_state >= 1.0:
                        active_policy_name = "rlsar"
                        demo_state = "stair_climb"
                        demo_state_start_s = sim_time_before_step
                        demo_policy_mode_transitions.append(
                            {"sim_time_s": sim_time_before_step, "policy_mode": "rlsar", "reason": "scripted_stair"}
                        )
                        print(f"[DEMO] rl_sar stair_climb at sim={sim_time_before_step:.2f}s")
                elif demo_state == "transition_settle":
                    nominal_command = (0.0, 0.0, 0.0)
                    transition_stable_steps = transition_stable_steps + 1 if transition_stable_now else 0
                    if transition_stable_steps * step_dt >= float(args_cli.transition_stable_duration):
                        demo_state = "transition_blend"
                        demo_state_start_s = sim_time_before_step
                        transition_blend_started_time_s = sim_time_before_step
                        print(
                            f"[DEMO] transition_blend at sim={sim_time_before_step:.2f}s after "
                            f"{transition_stable_steps * step_dt:.2f}s continuously stable"
                        )
                    elif time_in_demo_state >= float(args_cli.transition_settle_timeout):
                        transition_failure_reason = "transition_settle_timeout"
                        demo_state = "transition_failed"
                        demo_state_start_s = sim_time_before_step
                        print(
                            f"[DEMO] transition settle timed out at sim={sim_time_before_step:.2f}s; "
                            "the actor switch will not be forced"
                        )
                elif demo_state == "transition_blend":
                    nominal_command = (0.0, 0.0, 0.0)
                    if time_in_demo_state >= float(args_cli.transition_blend_duration):
                        active_policy_name = "rlsar"
                        demo_state = "stair_command_ramp"
                        demo_state_start_s = sim_time_before_step
                        transition_blend_completed_time_s = sim_time_before_step
                        demo_policy_mode_transitions.append(
                            {
                                "sim_time_s": sim_time_before_step,
                                "policy_mode": "rlsar",
                                "reason": "scripted_smoothstep_blend_complete",
                            }
                        )
                        print(f"[DEMO] smooth handoff complete; stair_command_ramp at sim={sim_time_before_step:.2f}s")
                elif demo_state == "stair_command_ramp":
                    ramp_alpha = smoothstep01(time_in_demo_state / float(args_cli.transition_command_ramp_duration))
                    nominal_command = (float(command[0]) * ramp_alpha, 0.0, 0.0)
                    if time_in_demo_state >= float(args_cli.transition_command_ramp_duration):
                        demo_state = "stair_climb"
                        demo_state_start_s = sim_time_before_step
                        transition_command_ramp_completed_time_s = sim_time_before_step
                        nominal_command = (float(command[0]), 0.0, 0.0)
                        print(f"[DEMO] stair command ramp complete at sim={sim_time_before_step:.2f}s")
                elif demo_state == "stair_climb":
                    nominal_command = (float(command[0]), 0.0, 0.0)
                elif demo_state == "transition_failed":
                    nominal_command = (0.0, 0.0, 0.0)

            if pending_policy_mode is not None:
                nominal_command = (0.0, 0.0, 0.0)
            if landing_reached:
                nominal_command = (0.0, 0.0, 0.0)
            apply_stair_assist = bool(
                (
                    args_cli.stair_assist
                    and (args_cli.policy != "auto" or active_policy_name == "rlsar")
                )
                or (args_cli.demo_script and demo_state in ("stair_command_ramp", "stair_climb"))
            )
            active_command = (
                compute_stair_assist_command(nominal_command, current_lateral_error, current_heading_error)
                if apply_stair_assist
                else nominal_command
            )
            transition_blend_alpha: float | None = None
            transition_command_ramp_alpha: float | None = None
            if demo_state == "transition_blend":
                transition_blend_alpha = smoothstep01(
                    (sim_time_before_step - demo_state_start_s) / float(args_cli.transition_blend_duration)
                )
            elif demo_state == "stair_command_ramp":
                transition_command_ramp_alpha = smoothstep01(
                    (sim_time_before_step - demo_state_start_s)
                    / float(args_cli.transition_command_ramp_duration)
                )

            set_manager_command(unwrapped, active_command)
            observations = unwrapped.observation_manager.compute()
            transition_actor_action_delta_l2: float | None = None
            action_rate_limited_components = 0
            joint_target_rate_limited_components = 0
            with torch.inference_mode():
                policy_obs = extract_policy_observation(observations)
                assert_command_contract(unwrapped, policy_obs, active_command)
                if demo_state == "transition_blend":
                    if active_command != (0.0, 0.0, 0.0):
                        raise RuntimeError(f"Policy blend received a non-zero command: {active_command}")
                    stepit_action = policies["stepit"](policy_obs)
                    rlsar_action = policies["rlsar"](policy_obs)
                    for actor_name, actor_action in (("stepit", stepit_action), ("rlsar", rlsar_action)):
                        if tuple(actor_action.shape) != (1, EXPECTED_ACTION_DIM):
                            raise RuntimeError(
                                f"{actor_name} action shape changed at step {step_index}: {tuple(actor_action.shape)}"
                            )
                    stepit_action_np = stepit_action[0].detach().cpu().numpy().astype(np.float64, copy=True)
                    rlsar_action_np = rlsar_action[0].detach().cpu().numpy().astype(np.float64, copy=True)
                    transition_actor_action_delta_l2 = float(np.linalg.norm(rlsar_action_np - stepit_action_np))
                    blend = float(transition_blend_alpha)
                    desired_action_np = (1.0 - blend) * stepit_action_np + blend * rlsar_action_np
                else:
                    actor_action = policies[active_policy_name](policy_obs)
                    if tuple(actor_action.shape) != (1, EXPECTED_ACTION_DIM):
                        raise RuntimeError(f"Policy action shape changed at step {step_index}: {tuple(actor_action.shape)}")
                    desired_action_np = actor_action[0].detach().cpu().numpy().astype(np.float64, copy=True)

                action_np = desired_action_np
                if args_cli.transition_mode == "smooth" and demo_state in (
                    "transition_blend",
                    "stair_command_ramp",
                ):
                    previous_joint_targets = (
                        action_term.processed_actions[0].detach().cpu().numpy().astype(np.float64, copy=True)
                    )
                    action_np, action_rate_limited_components, joint_target_rate_limited_components = (
                        apply_transition_rate_limits(
                            desired_action_np,
                            previous_action,
                            previous_joint_targets,
                            transition_default_joint_positions,
                            transition_action_scales,
                            step_dt,
                        )
                    )
                    transition_action_rate_limited_occurrences += action_rate_limited_components
                    transition_joint_target_rate_limited_occurrences += joint_target_rate_limited_components
            # Keep simulator state updates outside inference mode.  Running
            # env.step() in that context can turn Isaac Lab's cached state into
            # inference tensors, which makes a later interactive reset fail on
            # otherwise valid in-place state writes.
            action = torch.as_tensor(action_np, dtype=policy_obs.dtype, device=policy_obs.device).reshape(1, -1)
            observations, _, terminated, truncated, _ = env.step(action)

            completed_steps = step_index + 1
            sim_time = completed_steps * step_dt
            wall_elapsed = time.perf_counter() - wall_start
            # Reassert the outer-loop value after any normal 10-second resampling,
            # then recompute RobotLab observations from the manager source.
            set_manager_command(unwrapped, active_command)
            observations = unwrapped.observation_manager.compute()
            policy_obs = extract_policy_observation(observations)
            assert_command_contract(unwrapped, policy_obs, active_command)

            body_lin_vel = robot.data.root_lin_vel_b[0].detach().cpu().numpy().astype(np.float64, copy=True)
            body_ang_vel = robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float64, copy=True)
            actual_velocity = np.array([body_lin_vel[0], body_lin_vel[1], body_ang_vel[2]], dtype=np.float64)
            command_np = np.asarray(active_command, dtype=np.float64)
            tracking_error = actual_velocity - command_np
            velocity_history.append((sim_time, actual_velocity.copy()))
            while velocity_history and velocity_history[0][0] < sim_time - 5.0 - 1.0e-9:
                velocity_history.popleft()
            rolling_1 = np.mean([value for timestamp, value in velocity_history if timestamp >= sim_time - 1.0], axis=0)
            rolling_5_values = [value for timestamp, value in velocity_history if timestamp >= sim_time - 5.0]
            rolling_5 = np.mean(rolling_5_values, axis=0) if sim_time >= 5.0 else np.full(3, np.nan)

            root_pos = robot.data.root_pos_w[0].detach()
            displacement = (root_pos - initial_pos).cpu().numpy().astype(np.float64, copy=True)
            roll_tensor, pitch_tensor, wrapped_yaw_tensor = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
            roll = wrap_angle(float(roll_tensor[0].item()))
            pitch = wrap_angle(float(pitch_tensor[0].item()))
            wrapped_yaw = float(wrapped_yaw_tensor[0].item())
            yaw_delta = (wrapped_yaw - last_wrapped_yaw + math.pi) % (2.0 * math.pi) - math.pi
            yaw_unwrapped += yaw_delta
            last_wrapped_yaw = wrapped_yaw
            yaw_drift = yaw_unwrapped - initial_yaw
            root_xy = root_pos[:2].cpu().numpy().astype(np.float64, copy=True)
            centerline_error = float(np.dot(root_xy - stair_centerline_origin, stair_normal))
            heading_error = wrap_angle(wrapped_yaw - stair_target_heading)

            world_vertical_velocity = float(robot.data.root_lin_vel_w[0, 2].item())
            foot_positions = robot.data.body_pos_w[0, foot_body_ids].detach()
            foot_velocities = robot.data.body_lin_vel_w[0, foot_body_ids].detach()
            foot_heights = foot_positions[:, 2].cpu().numpy().astype(np.float64, copy=True)
            foot_horizontal_speeds = (
                torch.linalg.vector_norm(foot_velocities[:, :2], dim=-1).cpu().numpy().astype(np.float64, copy=True)
            )

            action_delta = np.zeros_like(action_np) if previous_action is None else action_np - previous_action
            previous_action = action_np.copy()
            joint_acceleration = robot.data.joint_acc[0].detach().cpu().numpy().astype(np.float64, copy=True)
            joint_velocity_tensor = robot.data.joint_vel[0].detach()
            applied_torque_tensor = robot.data.applied_torque[0].detach()
            joint_power_tensor = applied_torque_tensor * joint_velocity_tensor
            absolute_mechanical_power = float(torch.sum(torch.abs(joint_power_tensor)).item())
            signed_mechanical_power = float(torch.sum(joint_power_tensor).item())

            processed_targets = action_term.processed_actions[0].detach()
            velocity_limit = robot.data.soft_joint_vel_limits[0]
            velocity_saturation_count = int(
                torch.count_nonzero(torch.abs(robot.data.joint_vel[0]) >= 0.99 * velocity_limit).item()
            )
            torque_saturation_count = int(
                torch.count_nonzero(
                    ~torch.isclose(robot.data.computed_torque[0], robot.data.applied_torque[0], rtol=1.0e-5, atol=1.0e-4)
                ).item()
            )
            velocity_saturation_occurrences += velocity_saturation_count
            torque_saturation_occurrences += torque_saturation_count

            foot_contact_count = 0
            nonfoot_contact_count = 0
            base_contact_count = 0
            gait_foot_contact = np.zeros(len(EXPECTED_FOOT_NAMES), dtype=bool)
            gait_foot_force_norm = np.zeros(len(EXPECTED_FOOT_NAMES), dtype=np.float64)
            if contact_sensor is not None and foot_mask is not None:
                force_norm = torch.linalg.vector_norm(contact_sensor.data.net_forces_w[0], dim=-1)
                in_contact = force_norm > 1.0
                gait_foot_force_norm = (
                    force_norm[contact_foot_indices].detach().cpu().numpy().astype(np.float64, copy=True)
                )
                gait_foot_contact = gait_foot_force_norm > 20.0
                foot_contact_count = int(torch.count_nonzero(in_contact & foot_mask).item())
                nonfoot_contact_count = int(torch.count_nonzero(in_contact & ~foot_mask).item())
                if base_mask is not None:
                    base_contact_count = int(torch.count_nonzero(in_contact & base_mask).item())
                for body_name, body_in_contact in zip(contact_occurrences_by_body, in_contact.tolist(), strict=True):
                    if body_in_contact:
                        contact_occurrences_by_body[body_name] += 1
                body_contact_occurrences += nonfoot_contact_count
                base_contact_occurrences += base_contact_count

            projected_gravity_z = float(robot.data.projected_gravity_b[0, 2].item())
            step_fall = projected_gravity_z > -0.5
            fall_status = fall_status or step_fall
            step_reset = bool(terminated[0].item() or truncated[0].item())
            reset_status = reset_status or step_reset
            reasons = active_termination_reasons(unwrapped) if step_reset else []
            if step_fall:
                reasons.append("fall_orientation")
            if transition_failure_reason is not None:
                reasons.append(transition_failure_reason)

            stair_progress = float(np.dot(displacement[:2], stair_direction))
            elevation_gain = float(displacement[2])
            elevation_above_ground = elevation_gain - pre_stair_ground_displacement_z
            stair_distance_to_entry = None
            stair_distance_to_landing = None
            current_completed_riser = None
            if stair_trial:
                approach = float(terrain_metadata["stair_approach_distance_m"])
                # Define progress from the CAD stair entry rather than from the
                # overall run spawn. This is equivalent for isolated/stair-start
                # trials and remains valid for the floor-to-stair demo route.
                stair_progress = approach + float(np.dot(root_xy - stair_centerline_origin, stair_direction))
                max_stair_progress = max(max_stair_progress, stair_progress)
                max_elevation_gain = max(max_elevation_gain, elevation_gain)
                tread = float(terrain_metadata["stair_tread_m"])
                transitions = int(terrain_metadata["stair_transitions"])
                # The spawned pose settles by roughly one decimetre on level ground.  Measure
                # that offset before the front of the body can touch the first riser, then use
                # height above the settled ground baseline for completed-riser classification.
                if stair_progress < approach - 0.5:
                    pre_stair_ground_displacement_z = min(pre_stair_ground_displacement_z, elevation_gain)
                elevation_above_ground = elevation_gain - pre_stair_ground_displacement_z
                max_stair_elevation_above_ground = max(max_stair_elevation_above_ground, elevation_above_ground)
                surface_heights = [float(value) for value in terrain_metadata["stair_surface_heights_m"]]
                if len(surface_heights) != transitions:
                    raise RuntimeError(
                        f"Stair surface-height contract mismatch: {surface_heights}, transitions={transitions}"
                    )
                current_surfaces = [
                    riser_index
                    for riser_index, surface_height in enumerate(surface_heights, start=1)
                    if stair_progress >= approach + (riser_index - 1) * tread + 0.15
                    and elevation_above_ground >= surface_height - 0.06
                ]
                current_completed_riser = max(current_surfaces, default=0)
                highest_completed_riser = max(highest_completed_riser, current_completed_riser)
                for riser_index in current_surfaces:
                    stair_first_reached_times_s.setdefault(riser_index, sim_time)
                stair_distance_to_entry = approach - stair_progress
                stair_distance_to_landing = approach + (transitions - 1) * tread - stair_progress
                completion_distance = float(terrain_metadata["stair_completion_distance_m"])
                total_rise = float(terrain_metadata["stair_total_rise_m"])
                landing_pose_ok = (
                    not step_fall
                    and stair_progress >= completion_distance
                    and elevation_above_ground >= total_rise - 0.12
                )
                if landing_pose_ok and not landing_reached:
                    landing_reached = True
                    landing_reached_time = sim_time
                landing_contact_ok = (
                    landing_reached
                    and landing_pose_ok
                    and foot_contact_count >= 2
                    and base_contact_count == 0
                    and abs(roll) < 0.60
                    and abs(pitch) < 0.60
                )
                if landing_contact_ok:
                    landing_support_steps += 1
                else:
                    landing_support_steps = 0
                landing_support_duration_s = landing_support_steps * step_dt
                if landing_support_duration_s >= required_landing_support_s:
                    landing_stable_support = True
                    staircase_completed = True
                    stair_completion_time = sim_time
                    reasons.append("staircase_completed_stable_landing")

            row = {
                "sim_time_s": sim_time,
                "wall_elapsed_s": wall_elapsed,
                "real_time_factor": sim_time / wall_elapsed if wall_elapsed > 0.0 else None,
                "command_vx_b_mps": active_command[0],
                "command_vy_b_mps": active_command[1],
                "command_wz_b_radps": active_command[2],
                "actual_vx_b_mps": actual_velocity[0],
                "actual_vy_b_mps": actual_velocity[1],
                "actual_wz_b_radps": actual_velocity[2],
                "error_vx_mps": tracking_error[0],
                "error_vy_mps": tracking_error[1],
                "error_wz_radps": tracking_error[2],
                "abs_error_vx_mps": abs(tracking_error[0]),
                "rolling_1s_vx_b_mps": rolling_1[0],
                "rolling_1s_vy_b_mps": rolling_1[1],
                "rolling_1s_wz_b_radps": rolling_1[2],
                "rolling_5s_vx_b_mps": None if np.isnan(rolling_5[0]) else rolling_5[0],
                "rolling_5s_vy_b_mps": None if np.isnan(rolling_5[1]) else rolling_5[1],
                "rolling_5s_wz_b_radps": None if np.isnan(rolling_5[2]) else rolling_5[2],
                "world_x_m": float(root_pos[0].item()),
                "world_y_m": float(root_pos[1].item()),
                "world_z_m": float(root_pos[2].item()),
                "displacement_x_m": displacement[0],
                "displacement_y_m": displacement[1],
                "displacement_z_m": displacement[2],
                "displacement_norm_m": float(np.linalg.norm(displacement)),
                "displacement_x_per_sim_s": displacement[0] / sim_time,
                "displacement_norm_per_sim_s": float(np.linalg.norm(displacement)) / sim_time,
                "yaw_rad": wrapped_yaw,
                "yaw_drift_rad": yaw_drift,
                "roll_rad": roll,
                "pitch_rad": pitch,
                "body_height_m": float(root_pos[2].item()),
                "vertical_body_velocity_mps": world_vertical_velocity,
                "centerline_error_m": centerline_error,
                "heading_error_rad": heading_error,
                "stair_assist": apply_stair_assist,
                "policy_mode": "stepit_to_rlsar_blend" if demo_state == "transition_blend" else active_policy_name,
                "demo_state": demo_state,
                "transition_mode": args_cli.transition_mode,
                "transition_blend_alpha": transition_blend_alpha,
                "transition_command_ramp_alpha": transition_command_ramp_alpha,
                "transition_pre_step_planar_speed_mps": pre_step_planar_speed,
                "transition_pre_step_abs_yaw_rate_radps": pre_step_abs_yaw_rate,
                "transition_pre_step_four_foot_contact": pre_step_four_foot_contact,
                "transition_stable_condition": transition_stable_now,
                "transition_stable_elapsed_s": transition_stable_steps * step_dt,
                "transition_actor_action_delta_l2": transition_actor_action_delta_l2,
                "transition_action_rate_limited_components": action_rate_limited_components,
                "transition_joint_target_rate_limited_components": joint_target_rate_limited_components,
                "projected_gravity_z": projected_gravity_z,
                "action_min": float(np.min(action_np)),
                "action_max": float(np.max(action_np)),
                "action_mean": float(np.mean(action_np)),
                "action_l2": float(np.linalg.norm(action_np)),
                "action_delta_l2": float(np.linalg.norm(action_delta)),
                "action_rate_l2_per_s": float(np.linalg.norm(action_delta) / step_dt),
                "joint_acceleration_rms_radps2": float(np.sqrt(np.mean(np.square(joint_acceleration)))),
                "absolute_mechanical_power_w": absolute_mechanical_power,
                "signed_mechanical_power_w": signed_mechanical_power,
                "joint_target_min_rad": float(torch.min(processed_targets).item()),
                "joint_target_max_rad": float(torch.max(processed_targets).item()),
                "joint_velocity_saturation_count": velocity_saturation_count,
                "effort_saturation_count": torque_saturation_count,
                "foot_contact_count": foot_contact_count,
                "nonfoot_body_contact_count": nonfoot_contact_count,
                "base_contact_count": base_contact_count,
                "fall": step_fall,
                "reset": step_reset,
                "termination_reason": "+".join(reasons),
                "terrain": terrain_metadata["terrain"],
                "terrain_subtype": terrain_metadata["terrain_subtype"],
                "terrain_difficulty": terrain_metadata["terrain_difficulty"],
                "terrain_seed": terrain_metadata["terrain_seed"],
                "stair_riser_m": terrain_metadata["stair_riser_m"],
                "stair_tread_m": terrain_metadata["stair_tread_m"],
                "stair_transitions": terrain_metadata["stair_transitions"],
                "stair_progress_m": stair_progress if stair_trial else None,
                "stair_distance_to_entry_m": stair_distance_to_entry,
                "stair_distance_to_landing_m": stair_distance_to_landing,
                "stair_elevation_gain_m": elevation_gain if stair_trial else None,
                "stair_elevation_above_ground_m": elevation_above_ground if stair_trial else None,
                "stair_current_completed_riser": current_completed_riser,
                "stair_highest_completed_riser": highest_completed_riser if stair_trial else None,
                "staircase_completed": staircase_completed if stair_trial else None,
                "stair_landing_reached": landing_reached if stair_trial else None,
                "stair_landing_support_duration_s": landing_support_duration_s if stair_trial else None,
                "stair_landing_stable_support": landing_stable_support if stair_trial else None,
            }
            for foot_index, foot_name in enumerate(EXPECTED_FOOT_NAMES):
                prefix = foot_name.removesuffix("_foot")
                row[f"{prefix}_contact_20n"] = bool(gait_foot_contact[foot_index])
                row[f"{prefix}_contact_force_norm_n"] = float(gait_foot_force_norm[foot_index])
                row[f"{prefix}_foot_height_m"] = float(foot_heights[foot_index])
                row[f"{prefix}_foot_horizontal_speed_mps"] = float(foot_horizontal_speeds[foot_index])
            rows.append(row)
            raw_actions.append(action_np)
            velocity_samples.append(actual_velocity)
            tracking_error_samples.append(tracking_error)
            body_height_samples.append(float(root_pos[2].item()))
            vertical_velocity_samples.append(world_vertical_velocity)
            roll_samples.append(roll)
            pitch_samples.append(pitch)
            foot_contact_samples.append(gait_foot_contact)
            foot_height_samples.append(foot_heights)
            foot_horizontal_speed_samples.append(foot_horizontal_speeds)
            action_delta_samples.append(action_delta)
            joint_acceleration_samples.append(joint_acceleration)
            absolute_mechanical_power_samples.append(absolute_mechanical_power)
            signed_mechanical_power_samples.append(signed_mechanical_power)

            if completed_steps == 1 or completed_steps % report_every == 0 or reasons:
                rolling_5_text = "n/a" if row["rolling_5s_vx_b_mps"] is None else f"{row['rolling_5s_vx_b_mps']:+.3f}"
                print(
                    f"[TELEMETRY] sim={sim_time:6.2f}s wall={wall_elapsed:6.2f}s RTF={row['real_time_factor']:.2f} "
                    f"mode={row['policy_mode']}/{demo_state or '-'} "
                    f"cmd=({active_command[0]:+.3f},{active_command[1]:+.3f},{active_command[2]:+.3f}) "
                    f"actual=({actual_velocity[0]:+.3f},{actual_velocity[1]:+.3f},{actual_velocity[2]:+.3f}) "
                    f"err=({tracking_error[0]:+.3f},{tracking_error[1]:+.3f},{tracking_error[2]:+.3f}) "
                    f"roll1_vx={rolling_1[0]:+.3f} roll5_vx={rolling_5_text} "
                    f"disp=({displacement[0]:+.3f},{displacement[1]:+.3f}) yaw_drift={yaw_drift:+.3f} "
                    f"align=(y={centerline_error:+.3f},psi={heading_error:+.3f}) "
                    f"action=[{np.min(action_np):+.2f},{np.max(action_np):+.2f}]|a|={np.linalg.norm(action_np):.2f} "
                    f"sat(v/t)=({velocity_saturation_count}/{torque_saturation_count}) "
                    f"stair(step/z,entry/landing)=({current_completed_riser}/{max_elevation_gain:+.2f},"
                    f"{stair_distance_to_entry if stair_distance_to_entry is not None else float('nan'):+.2f}/"
                    f"{stair_distance_to_landing if stair_distance_to_landing is not None else float('nan'):+.2f}) "
                    f"fall={step_fall} reset={step_reset}"
                )

            if reasons:
                termination_reason = "+".join(reasons)
                break

        wall_duration = time.perf_counter() - wall_start
        simulated_duration = completed_steps * step_dt
        velocity_array = np.asarray(velocity_samples, dtype=np.float64)
        error_array = np.asarray(tracking_error_samples, dtype=np.float64)
        action_array = np.asarray(raw_actions, dtype=np.float64)
        steady_mask = np.asarray([row["sim_time_s"] >= args_cli.steady_state_start for row in rows], dtype=bool)
        steady_velocity = velocity_array[steady_mask] if velocity_array.size and np.any(steady_mask) else np.empty((0, 3))
        steady_error = error_array[steady_mask] if error_array.size and np.any(steady_mask) else np.empty((0, 3))
        final_displacement = [rows[-1][f"displacement_{axis}_m"] for axis in ("x", "y", "z")] if rows else [0.0] * 3
        max_abs_yaw_drift = max((abs(float(row["yaw_drift_rad"])) for row in rows), default=0.0)
        max_abs_lateral_displacement = max(
            (abs(float(row["displacement_y_m"])) for row in rows),
            default=0.0,
        )
        max_abs_centerline_error = max(
            (abs(float(row["centerline_error_m"])) for row in rows),
            default=0.0,
        )
        stair_alignment_rows = (
            [row for row in rows if row["demo_state"] == "stair_climb"] if args_cli.demo_script else rows
        )
        max_abs_stair_centerline_error = max(
            (abs(float(row["centerline_error_m"])) for row in stair_alignment_rows),
            default=0.0,
        )
        max_abs_stair_heading_error = max(
            (abs(float(row["heading_error_rad"])) for row in stair_alignment_rows),
            default=0.0,
        )
        off_stair_laterally = (
            max_abs_stair_centerline_error > float(terrain_metadata["stair_width_m"]) / 2.0
            if stair_trial
            else None
        )
        gait_metrics = calculate_gait_metrics(
            step_dt=step_dt,
            steady_mask=steady_mask,
            body_heights=np.asarray(body_height_samples, dtype=np.float64),
            vertical_velocities=np.asarray(vertical_velocity_samples, dtype=np.float64),
            rolls=np.asarray(roll_samples, dtype=np.float64),
            pitches=np.asarray(pitch_samples, dtype=np.float64),
            foot_contacts=np.asarray(foot_contact_samples, dtype=bool).reshape(-1, len(EXPECTED_FOOT_NAMES)),
            foot_heights=np.asarray(foot_height_samples, dtype=np.float64).reshape(-1, len(EXPECTED_FOOT_NAMES)),
            foot_horizontal_speeds=np.asarray(foot_horizontal_speed_samples, dtype=np.float64).reshape(
                -1, len(EXPECTED_FOOT_NAMES)
            ),
            action_deltas=np.asarray(action_delta_samples, dtype=np.float64).reshape(-1, EXPECTED_ACTION_DIM),
            joint_accelerations=np.asarray(joint_acceleration_samples, dtype=np.float64).reshape(-1, EXPECTED_ACTION_DIM),
            absolute_mechanical_power=np.asarray(absolute_mechanical_power_samples, dtype=np.float64),
            signed_mechanical_power=np.asarray(signed_mechanical_power_samples, dtype=np.float64),
        )
        gait_metrics["yaw_drift_rad"] = rows[-1]["yaw_drift_rad"] if rows else None
        gait_metrics["lateral_drift_m"] = final_displacement[1]

        switch_events = [event for event in demo_policy_mode_transitions if event["reason"] != "initial"]
        actor_switch_time_s = float(switch_events[-1]["sim_time_s"]) if switch_events else None
        transition_state_names = {
            "policy_switch_stand",
            "transition_settle",
            "transition_blend",
            "stair_command_ramp",
        }
        transition_phase_rows = [row for row in rows if row["demo_state"] in transition_state_names]
        switch_window_rows = (
            [
                row
                for row in rows
                if actor_switch_time_s - 1.0 <= float(row["sim_time_s"]) <= actor_switch_time_s + 1.0
            ]
            if actor_switch_time_s is not None
            else []
        )
        transition_metrics = {
            "actor_switch_time_s": actor_switch_time_s,
            "settle_started_time_s": transition_settle_started_time_s,
            "blend_started_time_s": transition_blend_started_time_s,
            "blend_completed_time_s": transition_blend_completed_time_s,
            "command_ramp_completed_time_s": transition_command_ramp_completed_time_s,
            "failure_reason": transition_failure_reason,
            "transition_phase": summarize_transition_rows(transition_phase_rows, step_dt),
            "switch_plus_minus_1s": summarize_transition_rows(switch_window_rows, step_dt),
            "action_rate_limited_component_occurrences": transition_action_rate_limited_occurrences,
            "joint_target_rate_limited_component_occurrences": transition_joint_target_rate_limited_occurrences,
        }

        summary = {
            "run_id": planned_run_id,
            "created_at": datetime.now().astimezone().isoformat(),
            "policy": args_cli.policy,
            "policy_path": str(next(iter(policy_paths.values()))) if len(policy_paths) == 1 else None,
            "policy_sha256": next(iter(policy_hashes.values())) if len(policy_hashes) == 1 else None,
            "policy_artifacts": {
                name: {"path": str(path), "sha256": policy_hashes[name]} for name, path in policy_paths.items()
            },
            "task": args_cli.task,
            "command": list(command),
            "stop_after_s": args_cli.stop_after,
            **terrain_metadata,
            "environment_seed": int(args_cli.seed),
            "training_randomization": bool(args_cli.training_randomization),
            "headless": bool(args_cli.headless),
            "follow_robot": bool(args_cli.follow_robot),
            **camera_metadata,
            "video_recorded": bool(args_cli.video),
            "video_directory": str(args_cli.video_dir.expanduser().resolve()) if args_cli.video else None,
            "stair_assist": bool(args_cli.stair_assist or args_cli.demo_script),
            "stair_assist_config": {
                "lateral_gain": float(args_cli.stair_assist_lateral_gain),
                "heading_gain": float(args_cli.stair_assist_heading_gain),
                "max_vy_mps": float(args_cli.stair_assist_max_vy),
                "max_wz_radps": float(args_cli.stair_assist_max_wz),
            }
            if args_cli.stair_assist or args_cli.demo_script
            else None,
            "demo_script": bool(args_cli.demo_script),
            "demo_floor_speed_mps": float(args_cli.demo_floor_speed) if args_cli.demo_script else None,
            "demo_stair_speed_mps": float(command[0]) if args_cli.demo_script else None,
            "final_demo_state": demo_state,
            "policy_mode_transitions": demo_policy_mode_transitions,
            "transition_config": {
                "mode": args_cli.transition_mode,
                "stable_duration_s": float(args_cli.transition_stable_duration),
                "settle_timeout_s": float(args_cli.transition_settle_timeout),
                "max_planar_speed_mps": float(args_cli.transition_max_linear_speed),
                "max_abs_yaw_rate_radps": float(args_cli.transition_max_yaw_rate),
                "requires_four_foot_contact_over_20n": True,
                "blend_duration_s": float(args_cli.transition_blend_duration),
                "blend_curve": "smoothstep 3u^2-2u^3",
                "command_during_blend": [0.0, 0.0, 0.0],
                "post_blend_command_ramp_duration_s": float(args_cli.transition_command_ramp_duration),
                "max_raw_action_rate_per_component_per_s": float(args_cli.transition_max_action_rate),
                "max_joint_target_rate_per_joint_radps": float(args_cli.transition_max_joint_target_rate),
            },
            "transition_metrics": transition_metrics,
            "requested_duration_s": float(args_cli.duration),
            "simulated_duration_s": simulated_duration,
            "wall_duration_s": wall_duration,
            "real_time_factor": simulated_duration / wall_duration if wall_duration > 0.0 else None,
            "steady_state_start_s": float(args_cli.steady_state_start),
            "mean_body_velocity": None if steady_velocity.size == 0 else np.mean(steady_velocity, axis=0).tolist(),
            "mean_absolute_tracking_error": None
            if steady_error.size == 0
            else np.mean(np.abs(steady_error), axis=0).tolist(),
            "mean_signed_tracking_error": None
            if steady_error.size == 0
            else np.mean(steady_error, axis=0).tolist(),
            "final_displacement_m": final_displacement,
            "final_displacement_norm_m": float(np.linalg.norm(final_displacement)),
            "final_displacement_x_per_sim_s": final_displacement[0] / simulated_duration
            if simulated_duration > 0.0
            else None,
            "final_displacement_norm_per_sim_s": float(np.linalg.norm(final_displacement)) / simulated_duration
            if simulated_duration > 0.0
            else None,
            "yaw_drift_rad": rows[-1]["yaw_drift_rad"] if rows else None,
            "max_abs_yaw_drift_rad": max_abs_yaw_drift,
            "max_abs_lateral_displacement_m": max_abs_lateral_displacement,
            "max_abs_centerline_error_m": max_abs_centerline_error,
            "max_abs_stair_centerline_error_m": max_abs_stair_centerline_error if stair_trial else None,
            "max_abs_stair_heading_error_rad": max_abs_stair_heading_error if stair_trial else None,
            "off_stair_laterally": off_stair_laterally,
            "fall_status": fall_status,
            "reset_status": reset_status,
            "termination_reason": termination_reason,
            "command_resampling_boundary_crossed": simulated_duration >= 10.0,
            "staircase_completed": staircase_completed if stair_trial else None,
            "highest_completed_riser": highest_completed_riser if stair_trial else None,
            "time_to_stair_completion_s": stair_completion_time,
            "time_to_landing_reached_s": landing_reached_time if stair_trial else None,
            "time_to_each_riser_s": (
                {
                    str(index): stair_first_reached_times_s.get(index)
                    for index in range(1, int(terrain_metadata["stair_transitions"]) + 1)
                }
                if stair_trial
                else None
            ),
            "landing_stable_support": landing_stable_support if stair_trial else None,
            "landing_support_duration_s": landing_support_duration_s if stair_trial else None,
            "required_landing_support_s": required_landing_support_s if stair_trial else None,
            "time_to_completion_or_failure_s": simulated_duration if stair_trial else None,
            "max_stair_progress_m": max_stair_progress if stair_trial else None,
            "final_stair_distance_to_entry_m": rows[-1]["stair_distance_to_entry_m"] if stair_trial else None,
            "final_stair_distance_to_landing_m": rows[-1]["stair_distance_to_landing_m"] if stair_trial else None,
            "final_stair_current_completed_riser": rows[-1]["stair_current_completed_riser"] if stair_trial else None,
            "max_elevation_gain_m": max_elevation_gain if stair_trial else None,
            "pre_stair_ground_displacement_z_m": pre_stair_ground_displacement_z if stair_trial else None,
            "max_stair_elevation_above_ground_m": max_stair_elevation_above_ground if stair_trial else None,
            "gait_metrics": gait_metrics,
            "raw_action_component_stats": finite_stats(action_array.reshape(-1)),
            "raw_action_l2_mean": None if action_array.size == 0 else float(np.mean(np.linalg.norm(action_array, axis=1))),
            "joint_velocity_saturation_occurrences": velocity_saturation_occurrences,
            "effort_saturation_occurrences": torque_saturation_occurrences,
            "nonfoot_body_contact_occurrences": body_contact_occurrences,
            "base_contact_occurrences": base_contact_occurrences,
            "contact_occurrences_by_body": contact_occurrences_by_body,
            "runtime_contract": contract,
            "gpu_preflight": GPU_PREFLIGHT,
            "onnx_runtime_providers": ort.get_available_providers() if "stepit" in policies else None,
        }
        run_id = summary["run_id"]
        csv_path, json_path = write_results(rows, summary, args_cli.results_dir.expanduser().resolve(), run_id)
        requested_output_path = None
        if args_cli.output is not None:
            requested_output_path = args_cli.output.expanduser().resolve()
            requested_output_path.parent.mkdir(parents=True, exist_ok=True)
            requested_output_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        print("[SUMMARY]")
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"[RESULT] CSV:  {csv_path}")
        print(f"[RESULT] JSON: {json_path}")
        if requested_output_path is not None:
            print(f"[RESULT] Requested summary: {requested_output_path}")
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    sys.exit(exit_code)
