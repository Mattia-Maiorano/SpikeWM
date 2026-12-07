# `sim/` — Unity `6000.5.7f1` PhysX 4 Simulator Project

Self-contained Unity `6000.5.7f1` project implementing the 6-DoF articulated robotic arm (`ArticulationBody`, PhysX 4 Featherstone solver at 100 Hz internal / 20 Hz macro control, `useGravity = true`), procedural payload spawning & rigid `FixedJoint` latching, GPU dual-camera log-event rendering, headless dataset export, and synchronous TCP Physics-in-the-Loop (`--unity-pil`) stepping.

## Key Subdirectories

- `Assets/Scripts/` — Core C# simulation & bridge components:
  - `ArticulatedRobotRig.cs` — 7-segment kinematic chain and native joint drives.
  - `ActionConditionedController.cs` & `ProceduralObjectSpawner.cs` — Episode setup, payload mass/geometry randomization, and rigid latching.
  - `NeuromorphicEventBridge.cs` & `RoboticTelemetryLogger.cs` — Dual-camera event capture and `.json.gz` trajectory export.
  - `UnityClosedLoopBridge.cs` — Localhost TCP server for synchronous closed-loop MPPI control.
  - `Visualization/` — Camera tracking and ghost playback helpers for demo video rendering.
- `Assets/Editor/GhostVisualizerSceneBuilder.cs` — Headless Unity `-executeMethod` entrypoints:
  - `HeadlessBatchExport` — Exports 4,000 trajectories to `sim/ExportedTrajectories/` (gitignored).
  - `StartClosedLoopBridge` — Launches the synchronous TCP PIL bridge.
  - `HeadlessRenderVideo` — Renders camera frames for supplementary demo videos.
- `Assets/Shaders/` — `EventCameraLogDiff.compute` (3D dual-camera log-difference event shader) and `HolographicGhost.shader`.
- `Packages/` & `ProjectSettings/` — Locked Unity `6000.5.7f1` package manifest and physics settings.

## Quick Commands

```bash
# Export 4,000 trajectories via headless Unity
./scripts/run_pipeline.sh sim-data

# Launch the persistent Unity PhysX 4 TCP bridge on port 55556
"$UNITY_BIN" -batchmode -projectPath sim \
  -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge \
  -bridgePort 55556 -logFile /tmp/unity_bridge_55556.log
```
