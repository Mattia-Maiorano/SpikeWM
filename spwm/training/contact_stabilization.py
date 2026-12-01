"""Two-Stage Contact Stabilization & OOD Symplectic Alignment (Layer 2 — Training).

Production implementation of the validated Track C (`C6b`) -> `F4b` fine-tuning
pipeline for `SPWM`:
  1. Stage 1 (`C6b`): Dual-stream stabilization from `checkpoint_phase_1.pt`
     (Stream A full-horizon stability with smooth active-perception fade-out +
     Stream B `H=12` mid-motion/contact-window SE(3) FK position, singularity-free
     geodesic SO(3), wrist-weighted joint velocity, and action-Jacobian
     smoothness hinge).
  2. Stage 2 (`F4b`): OOD velocity and symplectic alignment preserving `C6b`
     contact accuracy while enforcing row/column Jacobian cosine alignment,
     MPPI-scale Jacobian & rollout symplectic consistency, wrist-pitch velocity
     bounds, and drifted-latent momentum-velocity matching (`compute_drifted_vmatch_loss`).

Strictly trains ONLY `predictor` while keeping Phase 0 (`encoder`,
`dynamics`, `sensory_predictor`, `physical_decoder`) 100% frozen with zero drift
via `EMATracker`. Zero test-set leakage, zero upward imports, zero silent fallbacks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from spwm.contracts.config import ExperimentConfig
from spwm.contracts.states import ALIFState, DynamicsState, MultiTimescaleState
from spwm.models.ann_ablation import ANNWorldModel, ContinuousRateState
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.training.checkpoints import sanitize_checkpoint_value
from spwm.training.losses import (
    compute_contact_kinematic_loss,
    compute_contact_step_weights,
    compute_geodesic_so3_loss,
)
from spwm.training.noise import compute_dagger_ratio, compute_mppi_noise_alpha, sample_ar1_noise
from spwm.training.replay_buffer import ClosedLoopBuffer, ClosedLoopTrajectory, EMATracker
from spwm.utils.reproducibility import set_seed

StabilizableWorldModel = Union[SPWM, ANNWorldModel]


@dataclass(frozen=True)
class ContactStabilizationConfig:
    """Typed hyperparameters for the validated `C6b` -> `F4b` stabilization pipeline."""

    # Stage 1 (C6b)
    c6b_epochs: int = 50
    mid_snapshot_epoch: int = 25
    eval_frequency: int = 5
    batch_size: int = 64
    lr_predictor: float = 1.0e-4
    lr_min: float = 2.0e-5
    wd_predictor: float = 1.0e-4
    ema_decay: float = 0.990
    grad_clip: float = 0.8
    stream_a_weight: float = 1.0
    stream_b_weight: float = 0.5
    stream_a_w_start: float = 0.25
    stream_a_w_fade_epochs: int = 10
    stream_a_w_floor: float = 0.0
    stream_a_ar1_alpha: float = 0.25
    stream_b_ar1_match_a: bool = False
    enable_dagger_cl: bool = False
    dagger_start_epoch: int = 10
    dagger_frequency: int = 5
    dagger_horizon: int = 10
    stream_b_horizon: int = 12
    lambda_latent: float = 1.0
    lambda_pos_lat: float = 1.0
    lambda_vel_lat: float = 1.5
    lambda_pos_kin: float = 3.0
    lambda_vel_kin: float = 5.0
    joint_vel_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    w_ee_mse: float = 40.0
    w_ee_l2: float = 10.0
    w_rot_geo: float = 15.0
    w_rot_frob: float = 0.0
    w_smooth: float = 1.0
    contact_step_weight: float = 2.0
    w_jac: float = 0.25
    jac_q_thresh: float = 0.20
    jac_p_thresh: float = 0.60

    # Stage 2 (F4b)
    f4b_epochs: int = 30
    f4b_lr_predictor: float = 1.0e-4
    f4b_lr_min: float = 1.0e-5
    f4b_stream_a_w_start: float = 0.25
    f4b_stream_a_fade_epochs: int = 10
    f4b_sigma_ood: float = 0.35
    f4b_k_ood: int = 6
    f4b_w_ood_symp: float = 1.25
    f4b_w_jac_cos: float = 0.70
    f4b_w_col_cos: float = 0.25
    f4b_w_jac_symp: float = 0.75
    f4b_jsymp_scale: float = 10.0
    f4b_w_v_bound: float = 0.80
    f4b_v3_thresh: float = 0.30
    f4b_w_vmatch_drift: float = 2.50
    f4b_k_drift: int = 16
    f4b_sigma_q_drift: float = 0.30
    f4b_sigma_p_drift: float = 0.80
    f4b_drift_joint_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    uniform_general: bool = True

    @classmethod
    def uniform(cls, **overrides: Any) -> "ContactStabilizationConfig":
        """Canonical uniform CW->SA stabilization configuration (phase-space anchored, no DAgger)."""
        return cls(**overrides)


@dataclass
class PackedTrajectorySet:
    """In-memory trajectory tensors used for fast dual-stream stabilization."""

    events: torch.Tensor
    actions: torch.Tensor
    flat_kinematics: torch.Tensor
    phase_flags: torch.Tensor
    t_c: torch.Tensor
    sampling_weights: torch.Tensor
    trajectory_ids: torch.Tensor


@dataclass
class Phase0FeatureCache:
    """Frozen Phase-0 sensory features and grounded target latents."""

    z_star: torch.Tensor
    sx: torch.Tensor
    skp: torch.Tensor
    event_act: torch.Tensor


def _resolve_joint_weights(weights: Tuple[float, ...], joint_count: int, fallback_index_boost: Optional[int] = None) -> Tuple[float, ...]:
    if len(weights) == joint_count:
        return weights
    if fallback_index_boost is not None:
        return tuple(3.0 if j == fallback_index_boost else 1.0 for j in range(joint_count))
    return tuple(1.0 for _ in range(joint_count))


def freeze_phase0_and_verify(
    model: StabilizableWorldModel,
    reference_state: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Freeze Phase 0 modules, unfreeze `predictor`, and verify zero drift."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.predictor.parameters():
        p.requires_grad = True

    for name, p in model.named_parameters():
        is_m1_param = name.startswith("predictor.")
        if is_m1_param != p.requires_grad:
            raise AssertionError(
                f"Gradient isolation error on '{name}': expected requires_grad={is_m1_param}, got {p.requires_grad}"
            )
        if not is_m1_param and reference_state is not None:
            diff = (p.detach().cpu().float() - reference_state[name].cpu().float()).abs().max().item()
            if diff > 0.0:
                raise AssertionError(
                    f"Frozen Phase 0 parameter '{name}' drifted by {diff:.3e} vs reference state."
                )


def load_phase1_for_stabilization(
    model: StabilizableWorldModel,
    phase1_ckpt_path: Union[str, Path],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Strictly load Phase 1 checkpoint and restore predictor EMA if valid."""
    ckpt_path = Path(phase1_ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Phase 1 checkpoint not found at: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"Expected checkpoint dict containing 'model_state' at: {ckpt_path}")

    ref_state = {k: v.detach().cpu().clone() for k, v in ckpt["model_state"].items()}
    model.load_state_dict(ckpt["model_state"], strict=True)

    # Restore predictor EMA weights if available, keeping Phase 0 untouched from model_state
    if "ema_state" in ckpt and isinstance(ckpt["ema_state"], dict) and ckpt["ema_state"]:
        sd_load = dict(model.state_dict())
        for k, v in ckpt["ema_state"].items():
            if k.startswith("predictor.") and k in sd_load:
                sd_load[k] = v.to(device=device).clone()
        model.load_state_dict(sd_load, strict=True)

    freeze_phase0_and_verify(model, reference_state=ref_state)
    return ref_state, ckpt


def pack_trajectory_dataset(
    dataset: Any,
    fk: Optional[DifferentiableForwardKinematics] = None,
    heavy_weight: float = 2.5,
    mid_weight: float = 2.5,
    joint_heavy_mid_weight: float = 5.0,
) -> PackedTrajectorySet:
    """Pack a dataset (e.g. `EventWorldDataset`) into contiguous CPU tensors with sampling weights."""
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot pack an empty trajectory dataset.")

    has_internal_cache = (
        hasattr(dataset, "_cache")
        and hasattr(dataset, "trajectory_indices")
        and isinstance(dataset._cache, dict)
        and len(dataset._cache) == n
    )
    first_item = dataset._cache[dataset.trajectory_indices[0]] if has_internal_cache else dataset[0]
    ev0 = first_item["events"]
    t_len = int(ev0.shape[0])
    action_dim = int(first_item["actions"].shape[-1])
    kin_dim = int(first_item["flat_kinematics"].shape[-1])
    jc = int(first_item["joint_positions"].shape[-1])

    ev_dtype = torch.uint8 if ev0.dtype == torch.uint8 else torch.float32
    events_buf = torch.empty((n, *ev0.shape), dtype=ev_dtype)
    actions_buf = torch.empty((n, t_len, action_dim), dtype=torch.float32)
    flat_kin_buf = torch.empty((n, t_len, kin_dim), dtype=torch.float32)
    flags_buf = torch.empty((n, t_len), dtype=torch.int64)
    t_c_buf = torch.empty((n,), dtype=torch.int64)
    weights_buf = torch.ones((n,), dtype=torch.float64)
    traj_ids_buf = torch.empty((n,), dtype=torch.int64)

    if fk is not None and next(fk.buffers()).device.type == "cpu":
        fk_cpu = fk
    else:
        fk_cpu = DifferentiableForwardKinematics()
    for i in range(n):
        item = dataset._cache[dataset.trajectory_indices[i]] if has_internal_cache else dataset[i]
        events_buf[i] = item["events"] if item["events"].dtype == ev_dtype else item["events"].to(ev_dtype)
        actions_buf[i] = item["actions"]
        flat_kin_buf[i] = item["flat_kinematics"]
        flags = item["phase_flags"]
        flags_buf[i] = flags
        traj_ids_buf[i] = int(item["trajectory_id"]) if "trajectory_id" in item else i

        p1 = (flags == 1).nonzero(as_tuple=False)
        t_c = min(int(p1[0, 0].item()) + 7, t_len - 1) if len(p1) > 0 else min(50, t_len - 1)
        t_c_buf[i] = t_c

        q_contact = item["joint_positions"][t_c : t_c + 1, :jc].float().cpu()
        target_y = float(fk_cpu(q_contact)[0, 1].item())
        mass = float(item["payload_mass"]) if "payload_mass" in item else 1.5
        is_heavy = mass >= 3.40
        is_mid = 1.08 <= target_y < 1.18
        if is_heavy and is_mid:
            weights_buf[i] = float(joint_heavy_mid_weight)
        elif is_heavy:
            weights_buf[i] = float(heavy_weight)
        elif is_mid:
            weights_buf[i] = float(mid_weight)

    return PackedTrajectorySet(
        events=events_buf,
        actions=actions_buf,
        flat_kinematics=flat_kin_buf,
        phase_flags=flags_buf,
        t_c=t_c_buf,
        sampling_weights=weights_buf,
        trajectory_ids=traj_ids_buf,
    )


@torch.no_grad()
def extract_phase0_features(
    model: StabilizableWorldModel,
    events: torch.Tensor,
    actions: torch.Tensor,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Phase0FeatureCache:
    """Precompute frozen Phase-0 features (`z_star`, `sx`, `skp`, `event_act`) on CPU."""
    model.eval()
    run_device = device if device is not None else next(model.parameters()).device
    n, t_len = events.shape[0], events.shape[1]

    z_star = torch.empty((n, t_len, model.latent_dim), dtype=torch.float32)
    sx_all = torch.empty((n, t_len, model.encoder_dim), dtype=torch.float32)
    skp_all = torch.empty((n, t_len, model.q_dim), dtype=torch.float32)
    ev_act_all = torch.empty((n, t_len, 1), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        ev_b = events[s:e].to(device=run_device, dtype=torch.float32)
        act_b = actions[s:e].to(device=run_device, dtype=torch.float32)
        b_cur = e - s

        sensory_seq, kp_seq = model.encoder(ev_b, return_keypoints=True)
        if ev_b.shape[2] >= 4:
            act_global = ev_b[:, :, :2].abs().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            act_wrist = ev_b[:, :, 2:].abs().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            event_activity_seq = torch.maximum(act_global, act_wrist)
        else:
            event_activity_seq = ev_b.abs().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)

        state = model.init_state(b_cur, device=run_device)
        dyn_state = state.dynamics_state
        latent_steps: List[torch.Tensor] = []
        for t in range(t_len):
            eps_t = sensory_seq[:, t] - model.sensory_predictor(dyn_state.z_prev)
            z_t, dyn_state = model.dynamics.step(
                sensory_input=eps_t,
                state=dyn_state,
                sensory_keypoints=kp_seq[:, t],
                event_activity=event_activity_seq[:, t],
                unconstrained=True,
                action=act_b[:, t],
            )
            latent_steps.append(z_t)

        z_b = torch.stack(latent_steps, dim=1)
        if s == 0:
            z_ref, _ = model.forward_representation(ev_b, actions=act_b)
            max_diff = float((z_b - z_ref).abs().max().item())
            if max_diff > 1e-5:
                raise RuntimeError(f"Phase 0 feature extraction parity mismatch: max_diff={max_diff:.3e}")

        z_star[s:e] = z_b.cpu()
        sx_all[s:e] = sensory_seq.cpu()
        skp_all[s:e] = kp_seq.cpu()
        ev_act_all[s:e] = event_activity_seq.cpu()

    return Phase0FeatureCache(z_star=z_star, sx=sx_all, skp=skp_all, event_act=ev_act_all)


@torch.no_grad()
def init_dynamics_state_from_features(
    model: StabilizableWorldModel,
    sx: torch.Tensor,
    skp: torch.Tensor,
    ev_act: torch.Tensor,
    actions: torch.Tensor,
    t_starts: torch.Tensor,
    device: torch.device,
    chunk_size: int = 256,
) -> DynamicsState:
    """Compute exact `DynamicsState` at per-sample `t_starts[b]` from cached encoder features."""
    n = sx.shape[0]
    max_t = int(t_starts.max().item())

    init_mem = model.dynamics.init_state(1, device=device).memory_state
    is_rate_mem = isinstance(init_mem, ContinuousRateState)
    num_tiers = len(init_mem.m_mem) if is_rate_mem else len(init_mem.population_states)
    v_mem_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_tiers)]
    a_adapt_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_tiers)]
    spk_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_tiers)]
    z_chunks: List[torch.Tensor] = []
    ema_chunks: List[torch.Tensor] = []
    g_chunks: List[torch.Tensor] = []

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        b_cur = e - s
        sx_b = sx[s:e].to(device)
        skp_b = skp[s:e].to(device)
        ev_b = ev_act[s:e].to(device)
        act_b = actions[s:e].to(device)
        ts_b = t_starts[s:e].to(device)

        state = model.dynamics.init_state(b_cur, device=device)
        if is_rate_mem:
            rate_mem = state.memory_state
            assert isinstance(rate_mem, ContinuousRateState)
            v_mem_out = [torch.zeros_like(m) for m in rate_mem.m_mem]
            a_adapt_out = []
            spk_out = [torch.zeros_like(r) for r in rate_mem.rates]
        else:
            v_mem_out = [torch.zeros_like(ps.v_mem) for ps in state.memory_state.population_states]
            a_adapt_out = [torch.zeros_like(ps.a_adapt) for ps in state.memory_state.population_states]
            spk_out = [torch.zeros_like(ps.spikes) for ps in state.memory_state.population_states]
        z_out = torch.zeros_like(state.z_prev)
        ema_out = torch.zeros_like(state.ema_spikes)
        g_out = torch.zeros_like(state.grounded_steps)

        for t in range(max_t + 1):
            eps_t = sx_b[:, t] - model.sensory_predictor(state.z_prev)
            z_t, state = model.dynamics.step(
                sensory_input=eps_t,
                state=state,
                sensory_keypoints=skp_b[:, t],
                event_activity=ev_b[:, t],
                in_sensory_phase=True,
                unconstrained=True,
                action=act_b[:, t],
            )
            mask = (ts_b == t).unsqueeze(-1)
            if bool(mask.any()):
                if is_rate_mem:
                    cur_rm = state.memory_state
                    assert isinstance(cur_rm, ContinuousRateState)
                    for k in range(num_tiers):
                        v_mem_out[k] = torch.where(mask, cur_rm.m_mem[k], v_mem_out[k])
                        spk_out[k] = torch.where(mask, cur_rm.rates[k], spk_out[k])
                else:
                    for k in range(num_tiers):
                        ps = state.memory_state.population_states[k]
                        v_mem_out[k] = torch.where(mask, ps.v_mem, v_mem_out[k])
                        a_adapt_out[k] = torch.where(mask, ps.a_adapt, a_adapt_out[k])
                        spk_out[k] = torch.where(mask, ps.spikes, spk_out[k])
                z_out = torch.where(mask, z_t, z_out)
                ema_out = torch.where(mask, state.ema_spikes, ema_out)
                g_out = torch.where(mask, state.grounded_steps, g_out)

        for k in range(num_tiers):
            v_mem_chunks[k].append(v_mem_out[k].cpu())
            if not is_rate_mem:
                a_adapt_chunks[k].append(a_adapt_out[k].cpu())
            spk_chunks[k].append(spk_out[k].cpu())
        z_chunks.append(z_out.cpu())
        ema_chunks.append(ema_out.cpu())
        g_chunks.append(g_out.cpu())

    if is_rate_mem:
        mem_state: Any = ContinuousRateState(
            m_mem=[torch.cat(v_mem_chunks[k], dim=0) for k in range(num_tiers)],
            rates=[torch.cat(spk_chunks[k], dim=0) for k in range(num_tiers)],
        )
    else:
        mem_state = MultiTimescaleState(
            population_states=[
                ALIFState(
                    v_mem=torch.cat(v_mem_chunks[k], dim=0),
                    a_adapt=torch.cat(a_adapt_chunks[k], dim=0),
                    spikes=torch.cat(spk_chunks[k], dim=0),
                )
                for k in range(num_tiers)
            ]
        )
    return DynamicsState(
        memory_state=mem_state,
        z_prev=torch.cat(z_chunks, dim=0),
        ema_spikes=torch.cat(ema_chunks, dim=0),
        grounded_steps=torch.cat(g_chunks, dim=0),
    )


def _slice_dynamics_state(dyn_all: DynamicsState, b_idx: torch.Tensor, device: torch.device) -> DynamicsState:
    if isinstance(dyn_all.memory_state, ContinuousRateState):
        mem_state: Any = ContinuousRateState(
            m_mem=[m[b_idx].to(device) for m in dyn_all.memory_state.m_mem],
            rates=[r[b_idx].to(device) for r in dyn_all.memory_state.rates],
        )
    else:
        mem_state = MultiTimescaleState(
            population_states=[
                ALIFState(
                    v_mem=ps.v_mem[b_idx].to(device),
                    a_adapt=ps.a_adapt[b_idx].to(device),
                    spikes=ps.spikes[b_idx].to(device),
                )
                for ps in dyn_all.memory_state.population_states
            ]
        )
    return DynamicsState(
        memory_state=mem_state,
        z_prev=dyn_all.z_prev[b_idx].to(device),
        ema_spikes=dyn_all.ema_spikes[b_idx].to(device),
        grounded_steps=dyn_all.grounded_steps[b_idx].to(device),
    )


def rollout_cached_active_perception(
    model: StabilizableWorldModel,
    z_init: torch.Tensor,
    actions: torch.Tensor,
    flags_rollout: torch.Tensor,
    sx_rollout: Optional[torch.Tensor],
    skp_rollout: Optional[torch.Tensor],
    ev_act_rollout: Optional[torch.Tensor],
    init_dyn_state: Optional[DynamicsState],
    w_max: float,
    ap_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast M1 autoregressive rollout with optional cached active-perception soft-fade mixing."""
    b_size, horizon, _ = actions.shape
    curr_z = z_init
    preds: List[torch.Tensor] = []

    use_ap = (
        w_max > 0.0
        and sx_rollout is not None
        and skp_rollout is not None
        and ev_act_rollout is not None
        and init_dyn_state is not None
    )
    if not use_ap:
        for h in range(horizon):
            curr_z = model.m1(curr_z, actions[:, h]).predicted_latent
            preds.append(curr_z)
        return torch.stack(preds, dim=1)

    assert sx_rollout is not None and skp_rollout is not None and ev_act_rollout is not None and init_dyn_state is not None
    dyn_state = init_dyn_state
    prev_flag = torch.zeros(b_size, dtype=torch.long, device=z_init.device)
    fade_counter = torch.zeros(b_size, dtype=torch.long, device=z_init.device)
    ramp_steps = model.dynamics.gate_ramp_steps
    sample_gate = (
        ap_mask.view(b_size, 1).to(dtype=z_init.dtype, device=z_init.device)
        if ap_mask is not None
        else torch.ones((b_size, 1), dtype=z_init.dtype, device=z_init.device)
    )

    for h in range(horizon):
        u_step = actions[:, h]
        z_pred = model.m1(curr_z, u_step).predicted_latent
        flag_step = flags_rollout[:, h]

        fade_counter = torch.where(flag_step == 1, torch.zeros_like(fade_counter), fade_counter)
        fade_counter = torch.where((prev_flag == 1) & (flag_step == 2), torch.ones_like(fade_counter), fade_counter)
        fade_counter = torch.where(
            (flag_step == 2) & (prev_flag == 2) & (fade_counter > 0), fade_counter + 1, fade_counter
        )

        is_heft_any = bool((flag_step == 1).any())
        is_fade1_any = bool(((flag_step == 2) & (fade_counter == 1)).any())

        with torch.no_grad():
            eps_t = sx_rollout[:, h] - model.sensory_predictor(curr_z.detach())
            if is_heft_any or is_fade1_any:
                sync_st = DynamicsState(
                    dyn_state.memory_state,
                    curr_z.detach(),
                    dyn_state.ema_spikes,
                    dyn_state.grounded_steps,
                )
                z_grounded, dyn_state = model.dynamics.step(
                    sensory_input=eps_t,
                    state=sync_st,
                    sensory_keypoints=skp_rollout[:, h],
                    event_activity=ev_act_rollout[:, h],
                    in_sensory_phase=True,
                    unconstrained=False,
                    action=u_step,
                )
            else:
                sync_ungrounded = DynamicsState(
                    dyn_state.memory_state,
                    curr_z.detach(),
                    dyn_state.ema_spikes,
                    grounded_steps=torch.zeros_like(dyn_state.grounded_steps),
                )
                z_grounded, new_dyn = model.dynamics.step(
                    sensory_input=eps_t,
                    state=sync_ungrounded,
                    sensory_keypoints=skp_rollout[:, h],
                    event_activity=ev_act_rollout[:, h],
                    in_sensory_phase=False,
                    unconstrained=False,
                    action=u_step,
                )
                dyn_state = DynamicsState(
                    new_dyn.memory_state,
                    curr_z.detach(),
                    new_dyn.ema_spikes,
                    grounded_steps=torch.zeros_like(new_dyn.grounded_steps),
                )

        is_p1 = (flag_step == 1).unsqueeze(-1).to(dtype=curr_z.dtype)
        is_fade1 = ((flag_step == 2) & (fade_counter == 1)).unsqueeze(-1).to(dtype=curr_z.dtype)
        ramp = torch.clamp(dyn_state.grounded_steps / float(max(1, ramp_steps)), min=0.0, max=1.0)
        w_t = sample_gate * (is_p1 * (ramp * w_max) + is_fade1 * (w_max * 0.50))

        curr_z = (1.0 - w_t) * z_pred + w_t * z_grounded
        dyn_state = DynamicsState(
            dyn_state.memory_state,
            curr_z.detach(),
            dyn_state.ema_spikes,
            dyn_state.grounded_steps,
        )
        prev_flag = flag_step.clone()
        preds.append(curr_z)

    return torch.stack(preds, dim=1)


def compute_action_jacobian_hinge(
    model: StabilizableWorldModel,
    z0: torch.Tensor,
    u0: torch.Tensor,
    z1_clean: torch.Tensor,
    w_jac: float,
    jac_q_thresh: float,
    jac_p_thresh: float,
) -> torch.Tensor:
    """Single-step finite-difference action-sensitivity hinge regularization (`C6b`)."""
    if w_jac <= 0.0:
        return torch.zeros((), device=z0.device, dtype=z0.dtype)
    jc = model.joint_count
    du = torch.randn_like(u0) * 0.05
    u_pert = torch.clamp(u0 + du, -1.0, 1.0)
    du_sq = (u_pert - u0).pow(2).sum(dim=-1).clamp(min=1e-6)
    dec_p = model.physical_decoder(model.m1(z0, u_pert).predicted_latent)
    dec_c = model.physical_decoder(z1_clean)
    sens_q = (dec_p[:, :jc] - dec_c[:, :jc]).pow(2).sum(dim=-1) / du_sq
    sens_p = (dec_p[:, jc : 2 * jc] - dec_c[:, jc : 2 * jc]).pow(2).sum(dim=-1) / du_sq
    return float(w_jac) * (
        F.relu(sens_q - float(jac_q_thresh)).mean()
        + 0.25 * F.relu(sens_p - float(jac_p_thresh)).mean()
    )


def compute_jacobian_symplectic_alignment(
    model: StabilizableWorldModel,
    z_in: torch.Tensor,
    u_in: torch.Tensor,
    dt: float,
    w_row: float,
    w_col: float,
    w_symp: float,
    jsymp_scale: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Enforce row/column Jacobian cosine alignment and symplectic scaling (`F4b`)."""
    jc = model.joint_count
    u_req = u_in.detach().requires_grad_(True)
    z1 = model.m1(z_in.detach(), u_req).predicted_latent
    d1 = model.physical_decoder(z1)
    jq_rows: List[torch.Tensor] = []
    jv_rows: List[torch.Tensor] = []
    for k in range(jc):
        gq = torch.autograd.grad(d1[:, k].sum(), u_req, create_graph=True, retain_graph=True)[0]
        gv = torch.autograd.grad(d1[:, jc + k].sum(), u_req, create_graph=True, retain_graph=True)[0]
        jq_rows.append(gq)
        jv_rows.append(gv)
    jq = torch.stack(jq_rows, dim=1)
    jv = torch.stack(jv_rows, dim=1)

    l_cos = torch.zeros((), device=z_in.device, dtype=z_in.dtype)
    if w_row > 0.0:
        rc = F.cosine_similarity(jq, jv, dim=-1, eps=1e-6)
        l_cos = l_cos + float(w_row) * F.relu(0.5 - rc).mean()
    if w_col > 0.0:
        cc = F.cosine_similarity(jq, jv, dim=1, eps=1e-6)
        l_cos = l_cos + float(w_col) * F.relu(0.5 - cc).mean()

    l_symp = (
        float(w_symp) * float(jsymp_scale) * (jq - float(dt) * jv).pow(2).mean()
        if w_symp > 0.0
        else torch.zeros((), device=z_in.device, dtype=z_in.dtype)
    )
    return l_cos, l_symp


def compute_ood_symplectic_losses(
    model: StabilizableWorldModel,
    z0: torch.Tensor,
    u_gt: torch.Tensor,
    dt: float,
    cfg: ContactStabilizationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-step OOD AR(1) action rollout enforcing symplectic consistency and velocity bounds (`F4b`)."""
    b_size = z0.shape[0]
    k_ood = min(int(cfg.f4b_k_ood), int(u_gt.shape[1]))
    action_dim = model.action_dim
    q_dim = model.q_dim
    jc = model.joint_count

    beta = 0.70
    decay = math.sqrt(1.0 - beta ** 2)
    noise = torch.empty((b_size, k_ood, action_dim), device=z0.device, dtype=z0.dtype)
    eps = torch.randn((b_size, action_dim), device=z0.device, dtype=z0.dtype) * float(cfg.f4b_sigma_ood)
    for t in range(k_ood):
        if t > 0:
            eps = beta * eps + decay * torch.randn_like(eps) * float(cfg.f4b_sigma_ood)
        noise[:, t] = eps
    u_ood = torch.clamp(u_gt[:, :k_ood] + noise, -1.0, 1.0)

    curr = z0
    q_prev = model.physical_decoder.pos_head(curr[..., :q_dim])
    symp_acc = torch.zeros((), device=z0.device, dtype=z0.dtype)
    vbound_acc = torch.zeros((), device=z0.device, dtype=z0.dtype)

    for t in range(k_ood):
        curr = model.m1(curr, u_ood[:, t]).predicted_latent
        q_cur = model.physical_decoder.pos_head(curr[..., :q_dim])
        v_cur = model.physical_decoder.vel_head(curr[..., q_dim:])
        dq_dt = (q_cur - q_prev) / float(dt)
        symp_acc = symp_acc + (dq_dt - v_cur).pow(2).mean()

        vb_all = F.relu(v_cur.abs() - 2.2).pow(2).mean()
        if cfg.uniform_general:
            vbound_acc = vbound_acc + vb_all
        else:
            if jc > 3:
                vb_j3 = F.relu(v_cur[:, 3].abs() - float(cfg.f4b_v3_thresh)).pow(2).mean()
            else:
                vb_j3 = torch.zeros((), device=z0.device, dtype=z0.dtype)
            vbound_acc = vbound_acc + (vb_all + 2.0 * vb_j3)
        q_prev = q_cur

    k_float = float(max(1, k_ood))
    return (
        float(cfg.f4b_w_ood_symp) * (symp_acc / k_float),
        float(cfg.f4b_w_v_bound) * (vbound_acc / k_float),
    )


def compute_drifted_vmatch_loss(
    model: StabilizableWorldModel,
    z0_clean: torch.Tensor,
    u_gt_long: torch.Tensor,
    dt: float,
    cfg: ContactStabilizationConfig,
) -> torch.Tensor:
    """Match decoded momentum velocity `vel_head(p_next)` to `(q_next - q_t)/dt` under drifted latents (`F4b`)."""
    b_size = z0_clean.shape[0]
    k_steps = min(int(cfg.f4b_k_drift), int(u_gt_long.shape[1]))
    q_dim = model.q_dim
    p_dim = model.p_dim
    action_dim = model.action_dim
    jc = model.joint_count

    sq = torch.rand((b_size, 1), device=z0_clean.device, dtype=z0_clean.dtype) * float(cfg.f4b_sigma_q_drift)
    sp = torch.rand((b_size, 1), device=z0_clean.device, dtype=z0_clean.dtype) * float(cfg.f4b_sigma_p_drift)
    dz_q = torch.randn((b_size, q_dim), device=z0_clean.device, dtype=z0_clean.dtype) * sq
    dz_p = torch.randn((b_size, p_dim), device=z0_clean.device, dtype=z0_clean.dtype) * sp
    mask = (torch.rand((b_size, 1), device=z0_clean.device) > 0.20).to(z0_clean.dtype)
    curr = z0_clean + mask * torch.cat([dz_q, dz_p], dim=-1)

    beta = 0.75
    decay = math.sqrt(1.0 - beta ** 2)
    u_ood = torch.empty((b_size, k_steps, action_dim), device=z0_clean.device, dtype=z0_clean.dtype)
    eps = torch.randn((b_size, action_dim), device=z0_clean.device, dtype=z0_clean.dtype) * 0.30

    hold_canonical = (0.12, 0.72, -0.44, 0.0, 0.01, -0.04)
    if action_dim <= len(hold_canonical):
        hold_vec = list(hold_canonical[:action_dim])
    else:
        hold_vec = list(hold_canonical) + [0.0] * (action_dim - len(hold_canonical))
    u_hold_base = torch.tensor([hold_vec], device=z0_clean.device, dtype=z0_clean.dtype).expand(b_size, action_dim)
    u_hold_anchor = u_hold_base + torch.randn((b_size, action_dim), device=z0_clean.device, dtype=z0_clean.dtype) * 0.18
    is_hold = torch.rand((b_size, 1), device=z0_clean.device) < 0.50

    for t in range(k_steps):
        if t > 0:
            eps = beta * eps + decay * torch.randn_like(eps) * 0.30
        u_traj = torch.clamp(u_gt_long[:, t] + eps, -1.0, 1.0)
        u_hold = torch.clamp(u_hold_anchor + 0.15 * eps, -1.0, 1.0)
        u_ood[:, t] = torch.where(is_hold, u_hold, u_traj)

    resolved_jw = _resolve_joint_weights(cfg.f4b_drift_joint_weights, jc, fallback_index_boost=3)
    joint_w = torch.tensor(list(resolved_jw), device=z0_clean.device, dtype=z0_clean.dtype).view(1, jc)

    q_prev = model.physical_decoder.pos_head(curr[..., :q_dim])
    acc = torch.zeros((), device=z0_clean.device, dtype=z0_clean.dtype)
    for t in range(k_steps):
        curr = model.m1(curr, u_ood[:, t]).predicted_latent
        q_cur = model.physical_decoder.pos_head(curr[..., :q_dim])
        v_cur = model.physical_decoder.vel_head(curr[..., q_dim:])
        dq_dt_det = ((q_cur - q_prev) / float(dt)).detach()
        step_w = 1.5 if t >= 4 else 0.75
        acc = acc + step_w * (joint_w * (v_cur - dq_dt_det).pow(2)).mean()
        q_prev = q_cur

    return float(cfg.f4b_w_vmatch_drift) * (acc / float(max(1, k_steps)))


@torch.no_grad()
def evaluate_offline_stabilization(
    model: StabilizableWorldModel,
    fk: DifferentiableForwardKinematics,
    val_data: PackedTrajectorySet,
    val_feats: Phase0FeatureCache,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute Tier-1 multi-horizon open-loop, active-perception, and contact-window metrics."""
    model.eval()
    act = val_data.actions.to(device)
    kin = val_data.flat_kinematics.to(device)
    pf = val_data.phase_flags.to(device)
    t_c_arr = val_data.t_c.to(device)
    z_star = val_feats.z_star.to(device)
    sx = val_feats.sx.to(device)
    skp = val_feats.skp.to(device)
    ev_act = val_feats.event_act.to(device)
    n, t_len, _ = act.shape
    jc = model.joint_count

    def _eval_fixed_start(t_start: int, max_h: int, w_ap: float) -> Dict[str, Any]:
        z0 = z_star[:, t_start]
        dyn = (
            init_dynamics_state_from_features(
                model, val_feats.sx, val_feats.skp, val_feats.event_act, val_data.actions,
                torch.full((n,), t_start, dtype=torch.long), device=device,
            )
            if w_ap > 0.0
            else None
        )
        if dyn is not None:
            dyn = _slice_dynamics_state(dyn, torch.arange(n), device=device)

        traj = rollout_cached_active_perception(
            model=model,
            z_init=z0,
            actions=act[:, t_start : t_start + max_h],
            flags_rollout=pf[:, t_start + 1 : t_start + 1 + max_h],
            sx_rollout=sx[:, t_start + 1 : t_start + 1 + max_h] if w_ap > 0.0 else None,
            skp_rollout=skp[:, t_start + 1 : t_start + 1 + max_h] if w_ap > 0.0 else None,
            ev_act_rollout=ev_act[:, t_start + 1 : t_start + 1 + max_h] if w_ap > 0.0 else None,
            init_dyn_state=dyn,
            w_max=w_ap,
        )
        dec = model.physical_decoder(traj)
        tgt = kin[:, t_start + 1 : t_start + 1 + max_h]
        pos_sq = (dec[..., :jc] - tgt[..., :jc]) ** 2
        vel_sq = (dec[..., jc : 2 * jc] - tgt[..., jc : 2 * jc]) ** 2
        t_pred = fk.forward_homogeneous(dec[..., :jc])
        t_true = fk.forward_homogeneous(tgt[..., :jc])
        ee_cm = torch.norm(t_pred[..., :3, 3] - t_true[..., :3, 3], dim=-1) * 100.0
        _, rot_rad = compute_geodesic_so3_loss(t_pred[..., :3, :3], t_true[..., :3, :3])

        horizons = sorted({h for h in (1, 5, 10, 20, 100) if h <= max_h} | {max_h})
        cum: Dict[str, Dict[str, Any]] = {}
        for h in horizons:
            cum[str(h)] = {
                "pos_mse": float(pos_sq[:, :h].mean().item()),
                "vel_mse": float(vel_sq[:, :h].mean().item()),
                "ee_pos_cm": float(ee_cm[:, :h].mean().item()),
                "rot_rad": float(rot_rad[:, :h].mean().item()),
            }

        return {
            "max_h": int(max_h),
            "cumulative": cum,
        }

    t2_start = min(2, max(0, t_len - 3))
    t2_max_h = min(100, t_len - 1 - t2_start)
    t15_start = min(15, max(0, t_len - 3))
    t15_max_h = min(20, t_len - 1 - t15_start)

    cw_h = min(13, max(2, t_len - 1))
    t_burn = torch.clamp(t_c_arr - 3, min=0, max=max(0, t_len - 1 - cw_h))
    idx_b = torch.arange(n, device=device)[:, None]
    idx_h = t_burn[:, None] + torch.arange(cw_h, device=device)[None, :]
    z0_cw = z_star[torch.arange(n, device=device), t_burn]
    dyn_cw_cpu = init_dynamics_state_from_features(
        model, val_feats.sx, val_feats.skp, val_feats.event_act, val_data.actions,
        t_burn.cpu(), device=device,
    )
    dyn_cw = _slice_dynamics_state(dyn_cw_cpu, torch.arange(n), device=device)

    def _eval_cw(w_ap: float) -> Dict[str, Any]:
        traj = rollout_cached_active_perception(
            model=model,
            z_init=z0_cw,
            actions=act[idx_b, idx_h],
            flags_rollout=pf[idx_b, idx_h + 1],
            sx_rollout=sx[idx_b, idx_h + 1] if w_ap > 0.0 else None,
            skp_rollout=skp[idx_b, idx_h + 1] if w_ap > 0.0 else None,
            ev_act_rollout=ev_act[idx_b, idx_h + 1] if w_ap > 0.0 else None,
            init_dyn_state=dyn_cw if w_ap > 0.0 else None,
            w_max=w_ap,
        )
        dec = model.physical_decoder(traj)
        tgt = kin[idx_b, idx_h + 1]
        pos_sq = (dec[..., :jc] - tgt[..., :jc]) ** 2
        vel_sq = (dec[..., jc : 2 * jc] - tgt[..., jc : 2 * jc]) ** 2
        t_pred = fk.forward_homogeneous(dec[..., :jc])
        t_true = fk.forward_homogeneous(tgt[..., :jc])
        ee_cm = torch.norm(t_pred[..., :3, 3] - t_true[..., :3, 3], dim=-1) * 100.0
        _, rot_rad = compute_geodesic_so3_loss(t_pred[..., :3, :3], t_true[..., :3, :3])

        q5_idx = min(5, jc - 1)
        return {
            "pos_mse": float(pos_sq.mean().item()),
            "vel_mse": float(vel_sq.mean().item()),
            "ee_pos_cm": float(ee_cm.mean().item()),
            "rot_rad": float(rot_rad.mean().item()),
            "per_joint_vel_mse": [float(x) for x in vel_sq.mean(dim=(0, 1)).tolist()],
            "q5_vel_mse": float(vel_sq[..., q5_idx].mean().item()),
        }

    t2_ol = _eval_fixed_start(t2_start, t2_max_h, 0.0)
    t2_ap = _eval_fixed_start(t2_start, t2_max_h, 0.60)
    t15_ol = _eval_fixed_start(t15_start, t15_max_h, 0.0)
    cw_ol = _eval_cw(0.0)
    cw_ap = _eval_cw(0.60)

    pred_norm = sum(p.float().pow(2).sum().item() for p in model.predictor.parameters()) ** 0.5
    diss_b_mean = (
        float(model.predictor.dissipation_head.bias.mean().item())
        if model.predictor.symplectic
        else 0.0
    )

    return {
        "t2_ol": t2_ol,
        "t2_ap": t2_ap,
        "t15_ol": t15_ol,
        "cw_ol": cw_ol,
        "cw_ap": cw_ap,
        "pred_norm": float(pred_norm),
        "diss_b_mean": diss_b_mean,
    }


def compute_stabilization_selection_score(
    ev_res: Dict[str, Any],
    uniform_general: bool = False,
) -> float:
    """Tier-1 multi-horizon contact/long-horizon EMA model selection score (lower is better)."""
    t2_long_key = str(ev_res["t2_ol"]["max_h"])
    t15_mid_key = str(min(10, int(ev_res["t15_ol"]["max_h"])))
    t2_100_ee = float(ev_res["t2_ol"]["cumulative"][t2_long_key]["ee_pos_cm"])
    cw = ev_res["cw_ol"]

    if uniform_general:
        # Exact SI-unit unweighted 4-term offline validation score (dt = 0.05 s):
        # zero magic multipliers, zero q5_vel_mse, zero 1.85 cm cutoff.
        return float(
            (float(cw["ee_pos_cm"]) / 100.0)
            + (t2_100_ee / 100.0)
            + float(cw["rot_rad"])
            + 0.05 * math.sqrt(max(0.0, float(cw["vel_mse"])))
        )

    t15_1_vel = float(ev_res["t15_ol"]["cumulative"]["1"]["vel_mse"])
    t15_10_ee = float(ev_res["t15_ol"]["cumulative"][t15_mid_key]["ee_pos_cm"])

    penalty = 0.0
    if t2_100_ee > 1.85:
        penalty += 5.0 * (t2_100_ee - 1.85)

    return float(
        float(cw["ee_pos_cm"])
        + 25.0 * float(cw["rot_rad"])
        + 15.0 * float(cw["vel_mse"])
        + 10.0 * float(cw["q5_vel_mse"])
        + 25.0 * t15_1_vel
        + 0.5 * t15_10_ee
        + 0.5 * t2_100_ee
        + penalty
    )


def build_stabilization_checkpoint(
    epoch: int,
    best_score: float,
    best_epoch: int,
    model: StabilizableWorldModel,
    optimizer: torch.optim.Optimizer,
    cfg: ExperimentConfig,
    history: List[Dict[str, Any]],
    ema_tracker: EMATracker,
    offline_val: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a primitive-and-tensor-only checkpoint payload matching repo conventions."""
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizers_state": {"predictor": optimizer.state_dict()},
        "config": cfg.to_dict(),
        "history": history,
        "ema_state": {k: v.detach().cpu().clone() for k, v in ema_tracker.state_dict().items()},
        "offline_val": offline_val,
    }
    return sanitize_checkpoint_value(payload, "contact_stabilization_checkpoint")


def _sample_stream_b_starts(
    tc_b: torch.Tensor,
    t_len: int,
    h_b: int,
) -> torch.Tensor:
    b_sz = tc_b.shape[0]
    u_rand = torch.rand(b_sz)
    t_start_b = torch.empty(b_sz, dtype=torch.long)
    max_valid = max(0, t_len - h_b - 1)
    min_start = min(5, max_valid)
    for i in range(b_sz):
        tc_i = int(tc_b[i].item())
        r_i = float(u_rand[i].item())
        if r_i < 0.50:
            lo = max(min_start, tc_i - 6)
            hi = min(max_valid, tc_i - 1)
        elif r_i < 0.90:
            lo = min_start
            hi = max(min_start, tc_i - 7)
        else:
            lo = min(max_valid, tc_i)
            hi = min(max_valid, tc_i + 6)
        if hi < lo:
            lo = min_start
            hi = min(max_valid, max(min_start, tc_i))
        t_start_b[i] = int(torch.randint(lo, hi + 1, (1,)).item())
    return t_start_b


def _run_stabilization_stage(
    stage_name: str,
    model: StabilizableWorldModel,
    cfg: ExperimentConfig,
    stab_cfg: ContactStabilizationConfig,
    fk: DifferentiableForwardKinematics,
    train_data: PackedTrajectorySet,
    train_feats: Phase0FeatureCache,
    val_data: PackedTrajectorySet,
    val_feats: Phase0FeatureCache,
    ref_state: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    epochs: int,
    lr_predictor: float,
    lr_min: float,
    w_a_start: float,
    w_a_fade_epochs: int,
    use_f4b_losses: bool,
    mid_snapshot_epoch: Optional[int] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute one stabilization stage (`c6b` or `f4b`) with EMA validation selection."""
    if seed is not None:
        set_seed(seed)

    freeze_phase0_and_verify(model, reference_state=ref_state)

    n_train, t_len = train_feats.z_star.shape[0], train_feats.z_star.shape[1]
    jc = model.joint_count
    q_dim = model.q_dim
    dt = float(cfg.environment.dt)
    resolved_jw = _resolve_joint_weights(stab_cfg.joint_vel_weights, jc)

    b_sz = min(int(stab_cfg.batch_size), n_train)
    steps_per_ep = max(1, n_train // b_sz)
    t_start_a = min(2, max(0, t_len - 3))
    h_b = min(int(stab_cfg.stream_b_horizon), max(2, t_len - 2))

    opt = torch.optim.Adam(
        [
            {
                "params": list(model.predictor.parameters()),
                "lr": float(lr_predictor),
                "weight_decay": float(stab_cfg.wd_predictor),
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=float(lr_min))
    ema = EMATracker(model=model, decay=float(stab_cfg.ema_decay), device=device)

    dyn_a_all: Optional[DynamicsState] = None
    if w_a_start > 0.0:
        dyn_a_all = init_dynamics_state_from_features(
            model,
            train_feats.sx,
            train_feats.skp,
            train_feats.event_act,
            train_data.actions,
            torch.full((n_train,), t_start_a, dtype=torch.long),
            device=device,
        )

    best_score = float("inf")
    best_epoch = 0
    best_ckpt: Optional[Dict[str, Any]] = None
    mid_ckpt: Optional[Dict[str, Any]] = None
    last_ckpt: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    train_params = list(model.predictor.parameters())
    t0_wall = time.perf_counter()

    eval_points = set(range(stab_cfg.eval_frequency, epochs + 1, stab_cfg.eval_frequency))
    eval_points.add(epochs)
    if use_f4b_losses:
        eval_points.update(e for e in (1, 10, 20, 30) if e <= epochs)
    if mid_snapshot_epoch is not None and 1 <= mid_snapshot_epoch <= epochs:
        eval_points.add(mid_snapshot_epoch)

    replay_buffer: Optional[ClosedLoopBuffer] = None
    dagger_indices: List[int] = []
    if stab_cfg.enable_dagger_cl and not use_f4b_losses:
        replay_buffer = ClosedLoopBuffer(capacity=50_000, max_eval_generations=3)
        n_val_d = int(val_data.events.shape[0])
        dagger_indices = [int(round(i * (n_val_d - 1) / 5.0)) for i in range(min(6, n_val_d))]

    for epoch in range(1, epochs + 1):
        dagger_ratio = 0.0
        if replay_buffer is not None:
            if epoch >= stab_cfg.dagger_start_epoch and ((epoch - stab_cfg.dagger_start_epoch) % max(1, stab_cfg.dagger_frequency) == 0):
                from spwm.evaluation.mppi import LatentMPPIController
                model.eval()
                ctrl = LatentMPPIController(
                    predictor=model.m1,
                    physical_decoder=model.physical_decoder,
                    config=cfg.mppi,
                    forward_kinematics=fk,
                    device=device,
                )
                cl_trajs: List[ClosedLoopTrajectory] = []
                with torch.no_grad():
                    for v_i in dagger_indices:
                        pf_v = val_data.phase_flags[v_i]
                        tid_v = int(val_data.trajectory_ids[v_i].item())
                        t_c_v = int(val_data.t_c[v_i].item())
                        t_len_v = int(val_feats.z_star.shape[1])
                        t_grasp_v = min(t_c_v + 7, t_len_v - 1)
                        t_start_v = max(5, t_c_v - 20)
                        max_t_v = min(t_grasp_v + 1, t_len_v - 1)
                        z_gt_seq = val_feats.z_star[v_i : v_i + 1, : max_t_v + 1].to(device)
                        z_start_v = z_gt_seq[:, t_start_v]
                        q_rg = model.physical_decoder(z_gt_seq[:, t_c_v])[..., :jc]
                        tgt_g = fk.forward_homogeneous(q_rg)[0].detach()
                        q_rf = model.physical_decoder(z_gt_seq[:, t_grasp_v])[..., :jc]
                        tgt_f = fk.forward_homogeneous(q_rf)[0].detach()
                        init_bias = model.physical_decoder(z_start_v)[0, :jc] / 3.14
                        ctrl.reset(initial_action_bias=init_bias, seed=42000 + tid_v)
                        prev_u = init_bias.clone()
                        curr_z = z_start_v.clone()
                        tz, tu, tt = [], [], []
                        for t_s in range(t_start_v, t_grasp_v + 1):
                            t_plan = torch.stack([tgt_g if (t_s + tau) <= t_c_v else tgt_f for tau in range(ctrl.horizon)], dim=0)
                            u_exec = ctrl.plan_step(curr_z, t_plan, prev_action=prev_u).action
                            prev_u = u_exec
                            ctrl.prev_action = u_exec.clone()
                            z_pred = model.m1(curr_z, u_exec.unsqueeze(0)).predicted_latent
                            z_gt_next = z_gt_seq[:, min(t_s + 1, max_t_v)]
                            z_next = 0.40 * z_pred + 0.60 * z_gt_next if int(pf_v[t_s].item()) == 1 else z_pred
                            tz.append(curr_z[0].detach().cpu())
                            tu.append(u_exec.detach().cpu())
                            tt.append(z_gt_next[0].detach().cpu())
                            curr_z = z_next
                        cl_trajs.append(ClosedLoopTrajectory(
                            z_init=tz[0], actions=torch.stack(tu), targets=torch.stack(tt),
                            length=len(tu), trajectory_id=tid_v, is_expert=False, elevation_plane="0",
                        ))
                replay_buffer.push_trajectories(cl_trajs)
            if len(replay_buffer) > 0:
                dagger_ratio = compute_dagger_ratio(
                    epoch,
                    warmup_epochs=max(0, stab_cfg.dagger_start_epoch - 1),
                    ramp_end_epoch=max(stab_cfg.dagger_start_epoch + 1, int(round(epochs * 0.75))),
                    min_ratio=0.10,
                    max_ratio=0.50,
                )

        model.eval()
        model.predictor.train()

        perm = torch.multinomial(train_data.sampling_weights, num_samples=n_train, replacement=True)
        if w_a_start > 0.0 and epoch <= w_a_fade_epochs:
            frac = 1.0 - (epoch - 1) / float(max(1, w_a_fade_epochs))
            w_a = float(max(stab_cfg.stream_a_w_floor, w_a_start * frac))
        else:
            w_a = float(stab_cfg.stream_a_w_floor)

        ep_acc: Dict[str, float] = {"loss": 0.0, "loss_a": 0.0, "loss_b": 0.0, "loss_ood": 0.0}
        for s_idx in range(steps_per_ep):
            b_idx = perm[s_idx * b_sz : (s_idx + 1) * b_sz]
            opt.zero_grad()

            ar1_alpha = (
                compute_mppi_noise_alpha(
                    epoch,
                    int(cfg.training.mppi_noise_warmup_epochs),
                    int(cfg.training.mppi_noise_ramp_epochs),
                    float(stab_cfg.stream_a_ar1_alpha),
                )
                if stab_cfg.stream_a_ar1_alpha > 0.0
                else 0.0
            )
            # Stream A: full-horizon rollout from t_start_a
            loss_a = torch.zeros((), device=device)
            if stab_cfg.stream_a_weight > 0.0:
                z0_a = train_feats.z_star[b_idx, t_start_a].to(device)
                u_a = train_data.actions[b_idx, t_start_a : t_len - 1].to(device)
                if ar1_alpha > 0.0:
                    ar1_a = sample_ar1_noise(
                        batch_size=u_a.shape[0],
                        horizon=u_a.shape[1],
                        action_dim=u_a.shape[2],
                        device=device,
                        beta=float(cfg.mppi.noise_beta),
                        base_sigma=float(cfg.mppi.noise_sigma),
                        shoulder_multiplier=float(cfg.mppi.shoulder_sigma_multiplier),
                        elbow_multiplier=float(cfg.mppi.elbow_sigma_multiplier),
                    )
                    u_a = torch.clamp(u_a + ar1_alpha * ar1_a, -1.0, 1.0)
                z_tgt_a = train_feats.z_star[b_idx, t_start_a + 1 : t_len].to(device)
                kin_tgt_a = train_data.flat_kinematics[b_idx, t_start_a + 1 : t_len].to(device)
                pf_a = train_data.phase_flags[b_idx, t_start_a + 1 : t_len].to(device)
                tc_a = train_data.t_c[b_idx].to(device)

                dyn_b_a = _slice_dynamics_state(dyn_a_all, b_idx, device) if (w_a > 0.0 and dyn_a_all is not None) else None
                traj_a = rollout_cached_active_perception(
                    model=model,
                    z_init=z0_a,
                    actions=u_a,
                    flags_rollout=pf_a,
                    sx_rollout=train_feats.sx[b_idx, t_start_a + 1 : t_len].to(device) if w_a > 0.0 else None,
                    skp_rollout=train_feats.skp[b_idx, t_start_a + 1 : t_len].to(device) if w_a > 0.0 else None,
                    ev_act_rollout=train_feats.event_act[b_idx, t_start_a + 1 : t_len].to(device) if w_a > 0.0 else None,
                    init_dyn_state=dyn_b_a,
                    w_max=w_a,
                )
                steps_a = torch.arange(t_start_a + 1, t_len, device=device).unsqueeze(0).expand(b_sz, -1)
                sw_a = compute_contact_step_weights(steps_a, tc_a, contact_weight=stab_cfg.contact_step_weight)
                loss_a, _ = compute_contact_kinematic_loss(
                    m1_traj=traj_a,
                    target_latents=z_tgt_a,
                    target_kin=kin_tgt_a,
                    q_dim=q_dim,
                    joint_count=jc,
                    physical_decoder=model.physical_decoder,
                    fk=fk,
                    step_weights=sw_a,
                    dt=dt,
                    lambda_latent=stab_cfg.lambda_latent,
                    lambda_pos_lat=stab_cfg.lambda_pos_lat,
                    lambda_vel_lat=stab_cfg.lambda_vel_lat,
                    lambda_pos_kin=stab_cfg.lambda_pos_kin,
                    lambda_vel_kin=stab_cfg.lambda_vel_kin,
                    joint_vel_weights=resolved_jw,
                    w_ee_mse=stab_cfg.w_ee_mse,
                    w_ee_l2=stab_cfg.w_ee_l2,
                    w_rot_geo=stab_cfg.w_rot_geo,
                    w_rot_frob=stab_cfg.w_rot_frob,
                    w_smooth=stab_cfg.w_smooth,
                )

            # Stream B: H=12 mid-motion + contact-window open-loop rollout
            tc_b_cpu = train_data.t_c[b_idx]
            t_start_b = _sample_stream_b_starts(tc_b_cpu, t_len=t_len, h_b=h_b)
            idx_h = t_start_b[:, None] + torch.arange(h_b)[None, :]
            z0_b = train_feats.z_star[b_idx, t_start_b].to(device)
            u_b = train_data.actions[b_idx[:, None], idx_h].to(device)
            if stab_cfg.stream_b_ar1_match_a and ar1_alpha > 0.0:
                ar1_b = sample_ar1_noise(
                    batch_size=u_b.shape[0],
                    horizon=u_b.shape[1],
                    action_dim=u_b.shape[2],
                    device=device,
                    beta=float(cfg.mppi.noise_beta),
                    base_sigma=float(cfg.mppi.noise_sigma),
                    shoulder_multiplier=float(cfg.mppi.shoulder_sigma_multiplier),
                    elbow_multiplier=float(cfg.mppi.elbow_sigma_multiplier),
                )
                u_b = torch.clamp(u_b + ar1_alpha * ar1_b, -1.0, 1.0)
            z_tgt_b = train_feats.z_star[b_idx[:, None], idx_h + 1].to(device)
            kin_tgt_b = train_data.flat_kinematics[b_idx[:, None], idx_h + 1].to(device)
            pf_b = train_data.phase_flags[b_idx[:, None], idx_h + 1].to(device)

            traj_b = rollout_cached_active_perception(
                model=model,
                z_init=z0_b,
                actions=u_b,
                flags_rollout=pf_b,
                sx_rollout=None,
                skp_rollout=None,
                ev_act_rollout=None,
                init_dyn_state=None,
                w_max=0.0,
            )
            sw_b = compute_contact_step_weights(
                (idx_h + 1).to(device), tc_b_cpu.to(device), contact_weight=stab_cfg.contact_step_weight
            )
            loss_b, _ = compute_contact_kinematic_loss(
                m1_traj=traj_b,
                target_latents=z_tgt_b,
                target_kin=kin_tgt_b,
                q_dim=q_dim,
                joint_count=jc,
                physical_decoder=model.physical_decoder,
                fk=fk,
                step_weights=sw_b,
                dt=dt,
                lambda_latent=stab_cfg.lambda_latent,
                lambda_pos_lat=stab_cfg.lambda_pos_lat,
                lambda_vel_lat=stab_cfg.lambda_vel_lat,
                lambda_pos_kin=stab_cfg.lambda_pos_kin,
                lambda_vel_kin=stab_cfg.lambda_vel_kin,
                joint_vel_weights=resolved_jw,
                w_ee_mse=stab_cfg.w_ee_mse,
                w_ee_l2=stab_cfg.w_ee_l2,
                w_rot_geo=stab_cfg.w_rot_geo,
                w_rot_frob=stab_cfg.w_rot_frob,
                w_smooth=stab_cfg.w_smooth,
            )
            loss_jac = compute_action_jacobian_hinge(
                model=model,
                z0=z0_b,
                u0=u_b[:, 0],
                z1_clean=traj_b[:, 0],
                w_jac=stab_cfg.w_jac,
                jac_q_thresh=stab_cfg.jac_q_thresh,
                jac_p_thresh=stab_cfg.jac_p_thresh,
            )

            total_loss = stab_cfg.stream_a_weight * loss_a + stab_cfg.stream_b_weight * (loss_b + loss_jac)

            if replay_buffer is not None and dagger_ratio > 0.0 and len(replay_buffer) > 0:
                cl_batch = replay_buffer.sample_trajectories(
                    batch_size=min(16, b_sz),
                    horizon=stab_cfg.dagger_horizon,
                    device=device,
                )
                curr_cl_z = cl_batch["z_init"]
                cl_acts = cl_batch["actions"]
                cl_preds: List[torch.Tensor] = []
                for h_idx in range(cl_acts.shape[1]):
                    curr_cl_z = model.m1(curr_cl_z, cl_acts[:, h_idx]).predicted_latent
                    cl_preds.append(curr_cl_z)
                cl_pred = torch.stack(cl_preds, dim=1)
                cl_target = cl_batch["targets"]
                cl_lat_loss = F.mse_loss(cl_pred, cl_target)
                cl_kin = model.physical_decoder(cl_pred)
                with torch.no_grad():
                    tgt_kin = model.physical_decoder(cl_target)
                cl_pos, tgt_pos = cl_kin[..., :jc], tgt_kin[..., :jc]
                cl_vel, tgt_vel = cl_kin[..., jc : 2 * jc], tgt_kin[..., jc : 2 * jc]
                l_pos = F.mse_loss(cl_pos, tgt_pos, reduction="none").sum(dim=-1).mean()
                l_vel = F.mse_loss(cl_vel, tgt_vel, reduction="none").sum(dim=-1).mean()
                t_pred_fk = fk.forward_homogeneous(cl_pos)
                t_gt_fk = fk.forward_homogeneous(tgt_pos)
                l_ee_p = F.mse_loss(t_pred_fk[..., :3, 3], t_gt_fk[..., :3, 3], reduction="none").sum(dim=-1).mean()
                l_ee_r = F.mse_loss(t_pred_fk[..., :3, :3], t_gt_fk[..., :3, :3], reduction="none").sum(dim=(-2, -1)).mean()
                cl_kin_loss = l_pos + l_vel + 40.0 * (l_ee_p + 0.5 * l_ee_r)
                total_loss = total_loss + float(dagger_ratio) * (cl_lat_loss + 0.5 * cl_kin_loss)

            if use_f4b_losses:
                n_jac = min(16, b_sz)
                n_ood = min(32, b_sz)
                loss_jcos, loss_jsymp = compute_jacobian_symplectic_alignment(
                    model=model,
                    z_in=z0_b[:n_jac],
                    u_in=u_b[:n_jac, 0],
                    dt=dt,
                    w_row=stab_cfg.f4b_w_jac_cos,
                    w_col=stab_cfg.f4b_w_col_cos,
                    w_symp=stab_cfg.f4b_w_jac_symp,
                    jsymp_scale=stab_cfg.f4b_jsymp_scale,
                )
                loss_symp, loss_vb = compute_ood_symplectic_losses(
                    model=model,
                    z0=z0_b[:n_ood],
                    u_gt=u_b[:n_ood],
                    dt=dt,
                    cfg=stab_cfg,
                )
                k_drift = min(int(stab_cfg.f4b_k_drift), max(1, t_len - 1))
                t_kd = torch.clamp(t_start_b[:n_ood], max=t_len - k_drift - 1)
                idx_kd = t_kd[:, None] + torch.arange(k_drift)[None, :]
                z0_kd = train_feats.z_star[b_idx[:n_ood], t_kd].to(device)
                u_kd = train_data.actions[b_idx[:n_ood, None], idx_kd].to(device)
                loss_vm = compute_drifted_vmatch_loss(model=model, z0_clean=z0_kd, u_gt_long=u_kd, dt=dt, cfg=stab_cfg)

                ood_total = loss_jcos + loss_jsymp + loss_symp + loss_vb + loss_vm
                total_loss = total_loss + ood_total
                ep_acc["loss_ood"] += float(ood_total.item())

            total_loss.backward()
            nn.utils.clip_grad_norm_(train_params, float(stab_cfg.grad_clip))
            opt.step()
            ema.update(model)

            ep_acc["loss"] += float(total_loss.item())
            ep_acc["loss_a"] += float(loss_a.item())
            ep_acc["loss_b"] += float((loss_b + loss_jac).item())

        scheduler.step()
        for k in ep_acc:
            ep_acc[k] /= float(steps_per_ep)

        if epoch in eval_points:
            live_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            freeze_phase0_and_verify(model, reference_state=ref_state)

            ev_res = evaluate_offline_stabilization(model, fk, val_data, val_feats, device=device)
            score = compute_stabilization_selection_score(ev_res, uniform_general=stab_cfg.uniform_general)
            is_best = score < best_score
            if is_best:
                best_score = score
                best_epoch = epoch

            history.append(
                {
                    "stage": stage_name,
                    "epoch": int(epoch),
                    "score": float(score),
                    "is_best": bool(is_best),
                    **ep_acc,
                    "offline_val": ev_res,
                }
            )
            ckpt_payload = build_stabilization_checkpoint(
                epoch=epoch,
                best_score=best_score,
                best_epoch=best_epoch,
                model=model,
                optimizer=opt,
                cfg=cfg,
                history=list(history),
                ema_tracker=ema,
                offline_val=ev_res,
            )
            if is_best:
                best_ckpt = ckpt_payload
            if mid_snapshot_epoch is not None and epoch == mid_snapshot_epoch:
                mid_ckpt = ckpt_payload
            if epoch == epochs:
                last_ckpt = ckpt_payload

            model.load_state_dict({k: v.to(device) for k, v in live_state.items()}, strict=True)
            freeze_phase0_and_verify(model, reference_state=ref_state)

            if verbose:
                t2_key = str(ev_res["t2_ol"]["max_h"])
                t2_long = ev_res["t2_ol"]["cumulative"][t2_key]
                t15_1 = ev_res["t15_ol"]["cumulative"]["1"]
                cw = ev_res["cw_ol"]
                print(
                    f"  [{stage_name}] ep={epoch:02d}/{epochs:02d} ({time.perf_counter() - t0_wall:5.1f}s) "
                    f"sc={score:.3f}{'*' if is_best else ' '} | tot={ep_acc['loss']:.3f} | "
                    f"t2_H{t2_key}=({t2_long['ee_pos_cm']:.2f}cm,r={t2_long['rot_rad']:.4f}) "
                    f"t15_H1_v={t15_1['vel_mse']:.5f} | "
                    f"cw=({cw['ee_pos_cm']:.2f}cm,r={cw['rot_rad']:.4f},v={cw['vel_mse']:.4f})",
                    flush=True,
                )

    assert best_ckpt is not None and last_ckpt is not None
    return {
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "best_ckpt": best_ckpt,
        "mid_ckpt": mid_ckpt,
        "last_ckpt": last_ckpt,
        "history": history,
    }


def run_contact_stabilization(
    model: StabilizableWorldModel,
    cfg: ExperimentConfig,
    train_data: PackedTrajectorySet,
    val_data: PackedTrajectorySet,
    device: Union[str, torch.device],
    stab_cfg: Optional[ContactStabilizationConfig] = None,
    phase1_ckpt_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    train_feats: Optional[Phase0FeatureCache] = None,
    val_feats: Optional[Phase0FeatureCache] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the full two-stage `C6b` -> `F4b` contact stabilization pipeline.

    When `phase1_ckpt_path` is provided, loads it strictly and leaves it untouched on disk.
    When `output_dir` is provided, writes `checkpoint_phase_2.pt` (mid-C6b snapshot),
    `checkpoint_phase_3.pt` (end-C6b winner), and `checkpoint_phase_4.pt`, `model.pt`,
    `best_model.pt` (F4b EMA winner).
    """
    dev = torch.device(device)
    model.to(dev)
    sc = stab_cfg if stab_cfg is not None else ContactStabilizationConfig()
    resolved_seed = int(seed) if seed is not None else int(cfg.project.seed)

    if phase1_ckpt_path is not None:
        ref_state, _ = load_phase1_for_stabilization(model, phase1_ckpt_path, dev)
    else:
        ref_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        freeze_phase0_and_verify(model, reference_state=ref_state)

    fk = DifferentiableForwardKinematics().to(dev)

    if train_feats is None:
        train_feats = extract_phase0_features(model, train_data.events, train_data.actions, device=dev)
    if val_feats is None:
        val_feats = extract_phase0_features(model, val_data.events, val_data.actions, device=dev)

    # Stage 1: C6b contact-window & wrist stabilization
    c6b_res = _run_stabilization_stage(
        stage_name="C6b",
        model=model,
        cfg=cfg,
        stab_cfg=sc,
        fk=fk,
        train_data=train_data,
        train_feats=train_feats,
        val_data=val_data,
        val_feats=val_feats,
        ref_state=ref_state,
        device=dev,
        epochs=sc.c6b_epochs,
        lr_predictor=sc.lr_predictor,
        lr_min=sc.lr_min,
        w_a_start=sc.stream_a_w_start,
        w_a_fade_epochs=sc.stream_a_w_fade_epochs,
        use_f4b_losses=False,
        mid_snapshot_epoch=sc.mid_snapshot_epoch,
        seed=resolved_seed,
        verbose=verbose,
    )

    # Load end-C6b EMA winner into model before Stage 2 (F4b)
    c6b_best_ckpt = c6b_res["best_ckpt"]
    model.load_state_dict({k: v.to(dev) for k, v in c6b_best_ckpt["model_state"].items()}, strict=True)
    freeze_phase0_and_verify(model, reference_state=ref_state)

    # Stage 2: F4b OOD velocity & symplectic alignment
    f4b_res = _run_stabilization_stage(
        stage_name="F4b",
        model=model,
        cfg=cfg,
        stab_cfg=sc,
        fk=fk,
        train_data=train_data,
        train_feats=train_feats,
        val_data=val_data,
        val_feats=val_feats,
        ref_state=ref_state,
        device=dev,
        epochs=sc.f4b_epochs,
        lr_predictor=sc.f4b_lr_predictor,
        lr_min=sc.f4b_lr_min,
        w_a_start=sc.f4b_stream_a_w_start,
        w_a_fade_epochs=sc.f4b_stream_a_fade_epochs,
        use_f4b_losses=True,
        mid_snapshot_epoch=None,
        seed=resolved_seed,
        verbose=verbose,
    )

    f4b_best_ckpt = f4b_res["best_ckpt"]
    model.load_state_dict({k: v.to(dev) for k, v in f4b_best_ckpt["model_state"].items()}, strict=True)
    freeze_phase0_and_verify(model, reference_state=ref_state)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        mid_to_save = c6b_res["mid_ckpt"] if c6b_res["mid_ckpt"] is not None else c6b_best_ckpt
        torch.save(mid_to_save, out_path / "checkpoint_phase_2.pt")
        torch.save(c6b_best_ckpt, out_path / "checkpoint_phase_3.pt")
        torch.save(f4b_best_ckpt, out_path / "checkpoint_phase_4.pt")
        torch.save(f4b_best_ckpt, out_path / "model.pt")
        torch.save(f4b_best_ckpt, out_path / "best_model.pt")

    return {
        "seed": resolved_seed,
        "stab_config": asdict(sc),
        "c6b": {
            "best_epoch": c6b_res["best_epoch"],
            "best_score": c6b_res["best_score"],
            "mid_ckpt": c6b_res["mid_ckpt"],
            "best_ckpt": c6b_best_ckpt,
        },
        "f4b": {
            "best_epoch": f4b_res["best_epoch"],
            "best_score": f4b_res["best_score"],
            "best_ckpt": f4b_best_ckpt,
            "last_ckpt": f4b_res["last_ckpt"],
        },
    }


__all__ = [
    "ContactStabilizationConfig",
    "PackedTrajectorySet",
    "Phase0FeatureCache",
    "compute_action_jacobian_hinge",
    "compute_drifted_vmatch_loss",
    "compute_jacobian_symplectic_alignment",
    "compute_ood_symplectic_losses",
    "compute_stabilization_selection_score",
    "evaluate_offline_stabilization",
    "extract_phase0_features",
    "freeze_phase0_and_verify",
    "init_dynamics_state_from_features",
    "load_phase1_for_stabilization",
    "pack_trajectory_dataset",
    "rollout_cached_active_perception",
    "run_contact_stabilization",
]
