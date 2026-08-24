# SPARK NavVis Visual-Mesh Pipeline

This directory contains a reproducible, visual-only reconstruction of the
SPARK Chamber NavVis scan. None of the generated PLY, BLEND, GLB, USDC, or
alignment layers author collision, rigid-body, or mass data. Robot physics
continues to come from the known-good v002 stage and its corrected primitive
stair collision.

## Source and measured metadata

Source:

`assets/spark_chamber/pointclouds/raw/sparkchamber_ply.ply`

- SHA-256: `174fc7151e8bdc290c5d787b1967a5d3c98327d4a34fc91e92b7fd5214b22280`
- Size: 98,046,578 bytes
- Encoding: binary little-endian PLY 1.0
- Vertices: 2,723,495; triangle faces: none
- Properties: XYZ, RGB, alpha, intensity, normals, and curvature
- Alpha is present but constant at 255. All source normals are finite and unit
  length; curvature is constant zero.
- Bounds: `(0.824881, -1.177521, -1.064643)` to
  `(14.163308, 6.717556, 2.855714)`
- Extent: `13.338427 x 7.895078 x 3.920356`
- PLY declares no units. The chamber-sized extent and 8.751 mm median nearest-
  neighbor spacing support metres. Z is the building-height axis and is treated
  as up.
- Coordinates are already local (maximum magnitude 14.16 m), so no recentering
  was applied. Recorded recenter translation: `(0, 0, 0)` metres.
- There are no non-finite points or exact duplicate XYZ tuples. At a 30 mm
  connectivity voxel, the largest component contains 99.4904% of all points.
  Cleanup removed only 902 points in 96 components smaller than 30 points and
  retained 22 components so detached equipment was not cropped away.

The complete measurements, percentiles, normal statistics, connectivity
analysis, and assumptions are in
[`raw_ply_metadata_v001.json`](raw_ply_metadata_v001.json). The source file was
never modified.

## Isolated processing environment

Point-cloud packages were installed only in the separate Conda environment
`navvis_mesh_env`; `env_isaaclab` was not changed. The recorded environment is
Python 3.11.15 with Open3D 0.19.0, SciPy 1.17.1, Plyfile 1.1, Trimesh 5.0.0,
NumPy 2.4.6, Matplotlib 3.11.0, Pillow 12.3.0, and psutil 7.2.2. Blender is the
standalone `/home/fawzi/opt/blender/blender` 5.1.1. CloudCompare, MeshLab, and
PDAL were not present or required.

Equivalent environment creation:

```bash
source /home/fawzi/miniconda3/etc/profile.d/conda.sh
conda create -n navvis_mesh_env -c conda-forge \
  python=3.11 open3d scipy plyfile trimesh matplotlib pillow psutil
conda activate navvis_mesh_env
```

## Analysis and preprocessing

From the project root:

```bash
NAVVIS_ROOT=assets/spark_chamber/navvis_mesh
SOURCE=assets/spark_chamber/pointclouds/raw/sparkchamber_ply.ply

python "$NAVVIS_ROOT/scripts/analyze_navvis_ply.py" "$SOURCE" \
  --output "$NAVVIS_ROOT/raw_ply_metadata_v001.json" \
  --seed 42 --nn-samples 200000 --connectivity-voxel 0.03

for CANDIDATE in light balanced detail; do
  python "$NAVVIS_ROOT/scripts/build_navvis_mesh_candidates.py" "$SOURCE" \
    --root "$NAVVIS_ROOT" --candidate "$CANDIDATE" \
    --component-voxel 0.03 --minimum-component-points 30 \
    --poisson-scale 1.05 --color-neighbors 4 --seed 42
done
```

The reconstruction script performs deterministic component filtering, voxel
downsampling, normal normalization and local tangent-plane orientation,
screened Poisson reconstruction, low-density pruning, an exact source-bounds
crop, source-support pruning, conservative tiny-component removal, four-nearest
source-point inverse-square RGB transfer, normal recalculation, and target-count
decimation. It does not make the result watertight: retaining real scan openings
is preferable to inventing walls or membranes.

Candidate parameters and results:

| Candidate | Point voxel | Normal neighbors | Poisson depth | Density prune | Source support | Final vertices | Final triangles | PLY size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Light | 25 mm | 20 | 9 | 2.0% | 50 mm | 260,552 | 499,841 | 19.8 MB |
| Balanced | 15 mm | 24 | 10 | 1.5% | 30 mm | 619,239 | 1,199,744 | 47.2 MB |
| Detail | 10 mm | 30 | 11 | 1.0% | 20 mm | 1,277,220 | 2,499,814 | 97.6 MB |

All three retained RGB and normals and have zero degenerate triangles, zero
duplicate triangles, and zero non-manifold edges in the post-processing report.
They deliberately have open boundary edges and are not watertight or fully
vertex-manifold. Exact parameters, intermediate counts, bounds, hashes, and
timings are in [`reports/mesh_candidates_v001.json`](reports/mesh_candidates_v001.json).

## Previews and selection

Consistent overall, stair, pipe/equipment, floor-wall, and oblique views were
rendered for each candidate:

```bash
for CANDIDATE in light balanced detail; do
  /home/fawzi/opt/blender/blender --background \
    --python "$NAVVIS_ROOT/scripts/blender_render_navvis_candidate.py" -- \
    --input "$NAVVIS_ROOT/candidates/SPARK_NavVis_chamber_${CANDIDATE}_v001.ply" \
    --label "$CANDIDATE" --output-dir "$NAVVIS_ROOT/previews/$CANDIDATE"
done

python "$NAVVIS_ROOT/scripts/make_navvis_contact_sheet.py" \
  "$NAVVIS_ROOT/previews" \
  "$NAVVIS_ROOT/previews/SPARK_NavVis_candidates_contact_sheet_v001.jpg"
```

The comparison sheet is
[`SPARK_NavVis_candidates_contact_sheet_v001.jpg`](previews/SPARK_NavVis_candidates_contact_sheet_v001.jpg).
RGB is retained and no global false ceiling, large gap-spanning membrane,
inverted-normal field, or black/uncolored region was visible in the common
views. The light mesh visibly softens thin pipes and equipment edges. The detail
mesh resolves some extra edges but also exposes more ragged boundaries at scan
holes for more than twice the triangle count. The balanced mesh is the selected
live-demo default; detail is retained for offline views and light is the
performance fallback.

Known limitations are the expected open/ragged boundaries at incomplete scan
coverage, local Poisson smoothing around narrow features, and final stage
alignment still being manual. Do not interpret the visual mesh as survey-grade
collision geometry.

## Blender finishing and GLB

For each candidate, the Blender script imports colored PLY, verifies metre-scale
Z-up dimensions, performs a safe 10 micrometre merge-by-distance (zero balanced
vertices merged), recalculates normals, retains vertex attribute `Col`, assigns
a vertex-color material with roughness 0.92 and metallic 0, saves an editable
BLEND, and exports standard Y-up GLB. It does not create collision.

Canonical balanced command:

```bash
/home/fawzi/opt/blender/blender --background \
  --python "$NAVVIS_ROOT/scripts/blender_finish_navvis.py" -- \
  --input "$NAVVIS_ROOT/candidates/SPARK_NavVis_chamber_balanced_v001.ply" \
  --blend "$NAVVIS_ROOT/blender/SPARK_NavVis_chamber_visual_v001.blend" \
  --glb "$NAVVIS_ROOT/glb/SPARK_NavVis_chamber_visual_v001.glb" \
  --report "$NAVVIS_ROOT/reports/blender_finish_balanced_v001.json" \
  --object-name SPARK_NavVis_chamber_visual_v001 --merge-distance 0.00001
```

The corresponding `_light_` and `_detail_` files are retained alongside the
canonical outputs.

## Native Isaac USDC

GLBs were converted with Isaac Lab's `MeshConverter`, backed by the native
Omniverse asset converter. A +90 degree X rotation restores the source Z-up
coordinates from standard GLB Y-up. Bounds are checked against the candidate,
and any Physics/Collision/RigidBody/Mass APIs would fail validation.

```bash
source /home/fawzi/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export LD_PRELOAD=/home/fawzi/miniconda3/envs/env_isaaclab/lib/libstdc++.so.6

python "$NAVVIS_ROOT/scripts/convert_navvis_glb_to_usdc.py" \
  "$NAVVIS_ROOT/glb/SPARK_NavVis_chamber_visual_v001.glb" \
  "$NAVVIS_ROOT/usd/SPARK_NavVis_chamber_visual_v001.usdc" \
  --candidate-report "$NAVVIS_ROOT/reports/SPARK_NavVis_chamber_balanced_v001.json" \
  --report "$NAVVIS_ROOT/reports/usdc_conversion_balanced_v001.json" --headless
```

Canonical balanced USDC:

`assets/spark_chamber/navvis_mesh/usd/SPARK_NavVis_chamber_visual_v001.usdc`

- 619,421 converted vertices and 1,199,744 faces
- 100,621,820 bytes
- SHA-256: `b1e6fc584d5b2204b3cb6638e9c558044b7eea8067f683346c71dcc2b0cb1fd5`
- Z-up, `metersPerUnit = 1`, vertex `displayColor` present
- No collision, rigid body, or mass API

The tiny vertex-count difference from PLY is a Blender/glTF representation
detail; triangle count and measured bounds are preserved. Light and detail
conversion reports are in `reports/usdc_conversion_*_v001.json`.

## Alignment layer

[`usd/SPARK_NavVis_chamber_aligned_v001.usda`](usd/SPARK_NavVis_chamber_aligned_v001.usda)
references the heavy balanced USDC under `/NavVisVisual/Asset`. Translation,
XYZ rotation, and scale are authored only on `/NavVisVisual` and currently are
identity. Source recenter translation remains exactly `(0, 0, 0)` metres.

Manual alignment is still required. With identity placement the reconstructed
scan is correctly scaled and oriented, but its scanned floor is visibly below
the simulation floor and XY registration is not final. The dominant raw-scan
floor population is near Z = -1.03 m, so a root Z translation near +1.03 m is a
measurement-derived first check, not an authored or final alignment; verify it
against the corrected CAD stairs and chamber walls. In Isaac Sim, set the
alignment USDA as the edit target, select `/World/NavVisVisual`, and adjust only
the root `xformOp:translate`, `xformOp:rotateXYZ`, and (normally unit)
`xformOp:scale`. Do not edit the USDC mesh points, do not add collision, and do
not compensate with a 100x/1000x scale. Save those root transforms back to the
alignment layer. Light and detail alignment layers use the same convention.

## v003 composition and visual toggle

Canonical stage:

`isaac/scenes/spark_b2_locomotion_eval_v003.usda`

It references the complete known-good `spark_b2_locomotion_eval_v002.usda`,
adds the aligned balanced mesh at `/World/NavVisVisual`, and hides only the old
scan prim `/World/SPARKSource/scanverse1clean` by a visibility override. It
inherits the corrected v002 stair visual/collision and source-B2 deactivation.
Validation found one NavVis mesh, no forbidden physics APIs, a valid v002 stair
collision, and an inactive source-scene B2. The old scan source asset remains
unchanged.

To restore the old visual representation in v003, set
`/World/SPARKSource/scanverse1clean.visibility` to `inherited` and
`/World/NavVisVisual.visibility` to `invisible`. The unmodified v002 stage is the
strongest fallback.

## Performance and physics checks

Clean 1280x720 RGB-render-product benchmarks used 40 warm-up and 240 measured
application updates with no competing GPU compute process:

| Stage | Candidate | Load | Render/update rate | Process GPU after load | Process GPU after render |
|---|---|---:|---:|---:|---:|
| v002 | legacy | 3.275 s | 146.90 fps | 2,581 MiB | 2,931 MiB |
| v003 light | light | 3.303 s | 140.27 fps | 2,609 MiB | 2,995 MiB |
| v003 | balanced | 3.485 s | 147.10 fps | 2,676 MiB | 2,982 MiB |
| v003 detail | detail | 3.685 s | 138.39 fps | 2,826 MiB | 3,065 MiB |

The small fps ordering is within short-run renderer variance; memory/load cost
grows monotonically as expected. Balanced gives the best quality/cost tradeoff.
The earlier `performance_v*.json` measurements coincided with an unrelated GPU
compute process and are retained as non-authoritative evidence; use only
`performance_clean_v*.json`.

A deterministic 5 s CUDA StepIt floor comparison produced bit-identical final
displacement, mean body velocity, tracking error, yaw drift, and saturation
counts in v002 and balanced v003. Headless simulator RTF was 1.346 for v002 and
1.358 for v003 in those short runs. The visual mesh therefore did not change
physics. The authoritative post-fix scripted v003 hierarchy completed all seven
risers and stable landing at 33.00 simulated seconds, with headless RTF 1.449.
The 1280x720, 50 fps chase-video run completed the same trajectory at about
0.539 RTF.

## Validation and reproduction

```bash
# Static v003 validation
source /home/fawzi/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export LD_PRELOAD=/home/fawzi/miniconda3/envs/env_isaaclab/lib/libstdc++.so.6
python assets/spark_chamber/navvis_mesh/scripts/validate_navvis_scene.py --headless

# Clean render benchmark (repeat for v002/light/detail stage paths)
python assets/spark_chamber/navvis_mesh/scripts/benchmark_navvis_stage.py \
  isaac/scenes/spark_b2_locomotion_eval_v003.usda \
  --label v003_balanced_clean --warmup-frames 40 --measure-frames 240 \
  --output assets/spark_chamber/navvis_mesh/reports/performance_clean_v003_balanced_v001.json \
  --headless
```

Robot launch commands and authoritative telemetry/video paths are in
`/home/fawzi/robot_lab/B2_SPARK_DEMO.md`. If v003 is visually too heavy or
manual alignment is incomplete, launch
`isaac/scenes/spark_b2_locomotion_eval_v003_light.usda`, toggle back to the old
scan, or use `spark_b2_locomotion_eval_v002.usda`. No policy or controller
change is required for any of those visual choices.
