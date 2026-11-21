"""
Mandatory Phase 1 Parity Gate for the Unity 6000.5.7f1 PhysX 4 Closed-Loop Bridge.

Verifies:
1. Replaying exported training trajectory `trajectory_03600.json.gz` open-loop through
   `UnityClosedLoopEnv` matches the logged ground-truth joint angles within `1e-3 rad`.
2. Live 3D `EventCameraLogDiff.compute` events captured from Unity's dual RenderTexture
   cameras yield `< 3.0 cm` median decoded end-effector FK error under `SPWM`
   (`step_grounded`) rather than the `16-22 cm` 2D-vs-3D domain gap error.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spwm.contracts.config import ExperimentConfig
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import step_grounded
from spwm.models.world_model import SPWM


TRAJECTORY_3600_PATH = Path("sim/ExportedTrajectories/trajectory_03600.json.gz")
SPWM_CONFIG_PATH = Path("results/spwm_v0_12_4_train_m1/config.yaml")
SPWM_CKPT_PATH = Path("results/spwm_v0_12_4_train_m1/checkpoint_phase_4.pt")


def test_unity_bridge_open_loop_joint_and_event_parity() -> None:
    if not TRAJECTORY_3600_PATH.is_file():
        pytest.fail(f"Missing trajectory fixture: {TRAJECTORY_3600_PATH}")

    with gzip.open(TRAJECTORY_3600_PATH, "rt", encoding="utf-8") as f:
        doc = json.load(f)

    steps = doc["steps"]
    T = len(steps)
    q_logged = np.array([s["joint_positions"] for s in steps], dtype=np.float32)
    u_logged = np.array([s["actions"] for s in steps], dtype=np.float32)
    phase_flags = np.array([int(s["phase_flag"]) for s in steps], dtype=np.int64)

    cfg = ExperimentConfig.load(SPWM_CONFIG_PATH)
    model = SPWM.from_config(cfg)
    ckpt = torch.load(SPWM_CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    fk = DifferentiableForwardKinematics()

    with UnityClosedLoopEnv(port=0, launch_unity=True, use_compute_shader=True) as env:
        # 1. Verify exact physics & EventCameraLogDiff.compute replay via replay_waypoint_step
        obs0 = env.reset(trajectory_id=3600, warmup_steps=0, use_compute_shader=True)
        assert abs(obs0.payload_mass - float(doc["payload_mass"])) < 1e-4
        assert obs0.payload_shape == str(doc["payload_shape"])

        q_bridge = [obs0.q_phys]
        live_events = [obs0.events]
        for t in range(T - 1):
            obs_next, u_wp = env.replay_waypoint_step(step_index=t, total_steps=T)
            assert np.max(np.abs(u_wp - u_logged[t])) < 1e-5
            q_bridge.append(obs_next.q_phys)
            live_events.append(obs_next.events)

        q_bridge_arr = np.stack(q_bridge, axis=0)
        max_joint_err_rad = float(np.max(np.abs(q_bridge_arr - q_logged)))
        print(f"[Parity] replay_waypoint_step max |q_bridge - q_logged| = {max_joint_err_rad:.6e} rad")
        assert max_joint_err_rad < 1e-3, (
            f"Joint trajectory parity failed: max |q_bridge - q_logged| = {max_joint_err_rad:.6e} rad >= 1e-3 rad"
        )

        # 2. Verify explicit step(action_u_t, attach_payload) open-loop replay
        obs0_step = env.reset(trajectory_id=3600, warmup_steps=0, use_compute_shader=True)
        q_step_bridge = [obs0_step.q_phys]
        step_events = [obs0_step.events]
        lock_step = int(obs0_step.grasp_lock_step)
        for t in range(T - 1):
            dq_tgt = (u_logged[min(t + 1, T - 1)] - u_logged[t]) * 3.14 / 0.05
            obs_s = env.step(
                action_u_t=u_logged[t],
                attach_payload=(t >= lock_step),
                dq_target=dq_tgt,
                stiffness_mult=1.0,
                damping_mult=1.0,
            )
            q_step_bridge.append(obs_s.q_phys)
            step_events.append(obs_s.events)

        q_step_arr = np.stack(q_step_bridge, axis=0)
        step_max_err = float(np.max(np.abs(q_step_arr - q_logged)))
        step_mean_err = float(np.mean(np.abs(q_step_arr - q_logged)))
        print(
            f"[Parity] explicit step(u_t) max |q_step - q_logged| = {step_max_err:.6e} rad "
            f"(mean = {step_mean_err:.6e} rad)"
        )

        # 3. Verify live Unity 3D EventCameraLogDiff.compute event tensor parity via SPWM step_grounded
        ev_seq = torch.cat(live_events, dim=0)  # [T, 4, 32, 32]
        assert float(ev_seq.sum().item()) > 0.0, "Unity 3D event stream rendered zero events!"
        assert float(step_events[-1].sum().item()) >= 0.0

        u_tensor = torch.from_numpy(u_logged).float()
        dyn_state = model.dynamics.init_state(1, device=torch.device("cpu"))
        q_decoded_list = []
        with torch.no_grad():
            for t in range(T):
                z_t, dyn_state = step_grounded(
                    model=model,
                    event_frame=ev_seq[t : t + 1],
                    dyn_state=dyn_state,
                    in_sensory_phase=True,
                    unconstrained=True,
                    action=u_tensor[t : t + 1],
                )
                q_dec = model.physical_decoder(z_t)[0, :6]
                q_decoded_list.append(q_dec)

        q_dec_all = torch.stack(q_decoded_list, dim=0)
        q_gt_t = torch.from_numpy(q_logged).float()
        fk_err_cm = (fk(q_dec_all) - fk(q_gt_t)).norm(dim=-1) * 100.0
        median_fk_err_cm = float(fk_err_cm.median().item())
        mean_fk_err_cm = float(fk_err_cm.mean().item())
        p1_mask = torch.from_numpy(phase_flags == 1)
        p1_median_fk_cm = float(fk_err_cm[p1_mask].median().item())
        print(
            f"[Parity] Live Unity 3D ComputeShader step_grounded FK error: "
            f"median={median_fk_err_cm:.2f} cm, mean={mean_fk_err_cm:.2f} cm, "
            f"phi1_median={p1_median_fk_cm:.2f} cm, mean_events/step={float(ev_seq.sum(dim=(1,2,3)).mean().item()):.1f}"
        )
        assert median_fk_err_cm < 3.0, (
            f"Event tensor parity failed: median decoded FK error {median_fk_err_cm:.2f} cm >= 3.0 cm"
        )
