#!/usr/bin/env python3
"""Run a validated B2 policy in a non-destructive derived SPARK scene.

This is intentionally a thin front end to ``evaluate_b2_policies.py`` so the
SPARK visual runner and quantitative evaluator cannot drift into two different
observation/action contracts.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


DEFAULT_SCENE = (
    Path.home()
    / "isaac_projects"
    / "b2_z1_pro_SPARK_Chamber_digital_twin"
    / "isaac"
    / "scenes"
    / "spark_b2_locomotion_eval_v002.usda"
)

parser = argparse.ArgumentParser(description="Play/evaluate a Unitree B2 policy in the derived SPARK scene.")
parser.add_argument(
    "--policy",
    choices=("stepit", "rlsar", "auto"),
    default="stepit",
    help="auto loads both actors: StepIt on floors and rl_sar on stairs.",
)
parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
parser.add_argument("--start", choices=("floor", "stair"), default="floor")
parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"), default=(0.0, 0.0, 0.0))
parser.add_argument("--keyboard", action="store_true")
parser.add_argument(
    "--scripted-demo",
    action="store_true",
    help="Physically walk the v002 SPARK floor with StepIt, stop/switch, then climb with rl_sar.",
)
parser.add_argument(
    "--transition-mode",
    choices=("instant", "smooth"),
    default="instant",
    help="Use instant for the preserved v002 baseline or smooth for the guarded gait-polish handoff.",
)
parser.add_argument("--transition-blend-duration", type=float, default=0.75)
parser.add_argument("--demo-floor-speed", type=float, default=0.50)
parser.add_argument("--transition-stable-duration", type=float, default=0.50)
parser.add_argument("--transition-settle-timeout", type=float, default=5.0)
parser.add_argument("--transition-max-linear-speed", type=float, default=0.08)
parser.add_argument("--transition-max-yaw-rate", type=float, default=0.15)
parser.add_argument("--transition-command-ramp-duration", type=float, default=1.0)
parser.add_argument("--transition-max-action-rate", type=float, default=25.0)
parser.add_argument("--transition-max-joint-target-rate", type=float, default=5.0)
parser.add_argument("--follow-robot", action="store_true")
parser.add_argument("--stair-assist", action="store_true")
parser.add_argument("--duration", type=float, default=30.0)
parser.add_argument("--stop-after", type=float, default=None)
parser.add_argument("--output", type=Path, default=None)
parser.add_argument(
    "--camera-mode",
    choices=("side", "stair_side", "chase", "overhead", "free"),
    default="free",
)
parser.add_argument("--camera-distance", type=float, default=None)
parser.add_argument("--camera-height", type=float, default=None)
parser.add_argument("--camera-target-height", type=float, default=None)
parser.add_argument("--camera-lateral-offset", type=float, default=None)
parser.add_argument("--camera-show-occluders", action="store_true")
parser.add_argument("--video", action="store_true")
parser.add_argument("--video-dir", type=Path, default=None)
args, passthrough = parser.parse_known_args()

if args.duration <= 0.0:
    parser.error("--duration must be positive")
if args.demo_floor_speed <= 0.0:
    parser.error("--demo-floor-speed must be positive")
if args.scripted_demo and (args.policy != "auto" or args.start != "floor"):
    parser.error("--scripted-demo requires --policy auto --start floor")
if args.scripted_demo and args.keyboard:
    parser.error("--scripted-demo and --keyboard are separate control modes")
if args.transition_mode == "smooth" and args.policy != "auto":
    parser.error("--transition-mode smooth requires --policy auto")
if (
    args.stair_assist
    and args.start != "stair"
    and not args.scripted_demo
    and not (args.policy == "auto" and args.keyboard)
):
    parser.error(
        "--stair-assist requires --start stair, --scripted-demo, or interactive "
        "--policy auto (assist engages only in rl_sar mode)"
    )
if args.keyboard and "--headless" in passthrough:
    parser.error("--keyboard requires a visual run")

evaluator = Path(__file__).resolve().with_name("evaluate_b2_policies.py")
command = [
    sys.executable,
    str(evaluator),
    "--policy",
    args.policy,
    "--terrain",
    "spark_scene",
    "--scene",
    str(args.scene.expanduser().resolve()),
    "--start",
    args.start,
    "--command",
    *(str(value) for value in args.command),
    "--duration",
    str(args.duration),
    "--camera-mode",
    args.camera_mode,
    "--transition-mode",
    args.transition_mode,
]

for enabled, option in (
    (args.keyboard, "--keyboard"),
    (args.scripted_demo, "--demo-script"),
    (args.follow_robot, "--follow-robot"),
    (args.stair_assist, "--stair-assist"),
    (args.video, "--video"),
    (args.camera_show_occluders, "--camera-show-occluders"),
):
    if enabled:
        command.append(option)

for value, option in (
    (args.output, "--output"),
    (args.video_dir, "--video-dir"),
    (args.camera_distance, "--camera-distance"),
    (args.camera_height, "--camera-height"),
    (args.camera_target_height, "--camera-target-height"),
    (args.camera_lateral_offset, "--camera-lateral-offset"),
    (args.stop_after, "--stop-after"),
    (args.transition_blend_duration, "--transition-blend-duration"),
    (args.transition_stable_duration, "--transition-stable-duration"),
    (args.transition_settle_timeout, "--transition-settle-timeout"),
    (args.transition_max_linear_speed, "--transition-max-linear-speed"),
    (args.transition_max_yaw_rate, "--transition-max-yaw-rate"),
    (args.transition_command_ramp_duration, "--transition-command-ramp-duration"),
    (args.transition_max_action_rate, "--transition-max-action-rate"),
    (args.transition_max_joint_target_rate, "--transition-max-joint-target-rate"),
    (args.demo_floor_speed, "--demo-floor-speed"),
):
    if value is not None:
        command.extend((option, str(value)))

command.extend(passthrough)
print("[SPARK RUNNER] Reusing the validated RobotLab evaluator pipeline:")
print(" ".join(command))
os.execv(sys.executable, command)
