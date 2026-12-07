# `scripts/video/` — Supplementary Live-PIL Demo Video Generator

Generates the four 1080p side-by-side TMLR supplementary comparison videos (`supplementary_videos/`, gitignored) directly from live synchronous **Unity `6000.5.7f1` PhysX 4** rollouts (`--unity-pil`) and real Unity 3D camera captures.

## Script

- [`generate_demo_videos.py`](generate_demo_videos.py) — Runs live PIL episodes, captures Unity scene frames via `SPWM.Editor.GhostVisualizerSceneBuilder.HeadlessRenderVideo`, composites telemetry/event-stream overlays, and encodes H.264 MP4s (`libx264`, `yuv420p`, `+faststart`):
  1. `video1_nominal_31step.mp4` — 3-way: `SpikeWM` vs. `Deep GRU` vs. `Cont. RSSM (Pre-DAgger)`
  2. `video2_noise_1pct_filter_off.mp4` — 2-way: `SpikeWM` vs. `Deep GRU` under 1.0% noise (Filter OFF)
  3. `video3_payload_4_80kg_ood.mp4` — 2-way: `SpikeWM` vs. `Deep GRU` under zero-shot `4.80 kg` OOD
  4. `video4_horizon_and_so3_analysis.mp4` — Part A: 100-Step (`100-All`) vs. Part B: $\mathrm{SO}(3)$ Failure Mode

## Usage

```bash
./scripts/run_pipeline.sh video
# or directly (optional --only 1,2,3,4 or --unity-port 55556):
python scripts/video/generate_demo_videos.py --seed 42
```
