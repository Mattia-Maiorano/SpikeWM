"""
Synchronous Python Client for the Unity 6000.5.7f1 PhysX 4 Closed-Loop Simulation Bridge.

Connects over localhost TCP (4-byte little-endian length-prefixed JSON) to
`SPWM.Robotics.UnityClosedLoopBridge` running in Unity batchmode with Metal GPU rendering
(`RenderTexture` + `EventCameraLogDiff.compute`).

Zero AST Fallbacks & Fail-Fast Contracts strictly enforced.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple, Union
import warnings

import numpy as np
import torch

from spwm.contracts.tensors import C_EVENT, J, assert_tensor_contract


def resolve_unity_executable(unity_exe: Optional[str] = None) -> str:
    """Resolve the Unity 6000.5.7f1 executable path.

    Resolution order:
    1. Explicit ``unity_exe`` argument if provided.
    2. ``UNITY_BIN`` environment variable if set and non-empty.
    3. ``Unity`` on ``PATH`` via ``shutil.which``.
    4. OS-conditional default installation path.
    """
    if unity_exe is not None and str(unity_exe).strip():
        return str(unity_exe).strip()
    if "UNITY_BIN" in os.environ and os.environ["UNITY_BIN"].strip():
        return os.environ["UNITY_BIN"].strip()
    which_unity = shutil.which("Unity")
    if which_unity is not None:
        return which_unity
    if sys.platform == "darwin":
        return "/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
    if sys.platform.startswith("linux"):
        return str(Path.home() / "Unity/Hub/Editor/6000.5.7f1/Editor/Unity")
    if sys.platform == "win32":
        return "C:/Program Files/Unity/Hub/Editor/6000.5.7f1/Editor/Unity.exe"
    raise RuntimeError(
        f"Unsupported OS '{sys.platform}' for default Unity path. "
        "Set the UNITY_BIN environment variable to your Unity 6000.5.7f1 executable."
    )


@dataclass(frozen=True)
class UnityStepObservation:
    """Strict observation returned by Unity PhysX 4 closed-loop bridge."""

    q_phys: np.ndarray                  # [6] float32 joint angles (rad)
    dq_phys: np.ndarray                 # [6] float32 joint velocities (rad/s)
    events: torch.Tensor                # [1, 4, 32, 32] float32 dual-camera neuromorphic events
    ee_pose: np.ndarray                 # [4, 4] float32 homogeneous end-effector pose
    payload_mass: float
    payload_shape: str
    grasp_lock_step: int
    warmup_events: Optional[torch.Tensor] = None  # [1, warmup_steps + 1, 4, 32, 32] float32 if requested


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _read_log_tail(log_path: Path, max_lines: int = 40) -> str:
    if not log_path.is_file():
        return f"<Unity log file missing: {log_path}>"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


class UnityClosedLoopEnv:
    """
    Synchronous closed-loop Unity PhysX 4 Featherstone + 3D neuromorphic event environment.

    Can either launch and own a Unity batchmode bridge process (`launch_unity=True`)
    or attach to an already-running bridge server (`launch_unity=False`, e.g., shared
    across multi-seed/multi-model evaluation runs for fast wall-clock execution).
    """

    def __init__(
        self,
        port: int = 0,
        host: str = "127.0.0.1",
        launch_unity: bool = True,
        unity_exe: Optional[str] = None,
        project_path: Optional[Union[str, Path]] = None,
        log_file: Optional[Union[str, Path]] = None,
        startup_timeout_s: float = 120.0,
        request_timeout_s: float = 30.0,
        use_compute_shader: bool = True,
        sensor_height: int = 32,
        sensor_width: int = 32,
    ) -> None:
        self.host = str(host)
        self.launch_unity = bool(launch_unity)
        self.unity_exe = resolve_unity_executable(unity_exe)
        repo_root = Path(__file__).resolve().parents[2]
        self.project_path = Path(project_path) if project_path is not None else (repo_root / "sim")
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.use_compute_shader = bool(use_compute_shader)
        self.sensor_height = int(sensor_height)
        self.sensor_width = int(sensor_width)

        if self.launch_unity and port == 0:
            self.port = _find_free_port(self.host)
        elif port <= 0 or port > 65535:
            raise ValueError(f"Invalid TCP port: {port}")
        else:
            self.port = int(port)

        self.log_file = (
            Path(log_file)
            if log_file is not None
            else (self.project_path / "Logs" / f"UnityClosedLoopBridge_{self.port}.log")
        )

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sock: Optional[socket.socket] = None
        self._closed = False

        if self.launch_unity:
            self._launch_and_connect()
        else:
            self._connect_existing()

    def __enter__(self) -> "UnityClosedLoopEnv":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _launch_and_connect(self) -> None:
        unity_path = Path(self.unity_exe)
        if not unity_path.is_file():
            raise FileNotFoundError(
                f"Unity executable not found at '{unity_path}'. "
                "Set the UNITY_BIN environment variable or pass unity_exe to point to your Unity 6000.5.7f1 executable."
            )
        if not self.project_path.is_dir():
            raise FileNotFoundError(f"Unity project directory not found at '{self.project_path}'.")

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(unity_path),
            "-batchmode",
            "-projectPath",
            str(self.project_path),
            "-executeMethod",
            "SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge",
            "-bridgePort",
            str(self.port),
            "-logFile",
            str(self.log_file),
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = _read_log_tail(self.log_file)
                raise RuntimeError(
                    f"Unity bridge process exited prematurely with code {self._proc.returncode}.\n"
                    f"Log tail ({self.log_file}):\n{tail}"
                )
            try:
                sock = socket.create_connection((self.host, self.port), timeout=1.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(self.request_timeout_s)
                self._sock = sock
                ping_resp = self._send_recv({"cmd": "ping"})
                if ping_resp["status"] != "ok":
                    raise RuntimeError(f"Unity bridge ping failed: {ping_resp}")
                return
            except OSError:
                if self._sock is not None:
                    self._sock.close()
                    self._sock = None
                time.sleep(0.25)

        self._terminate_proc()
        tail = _read_log_tail(self.log_file)
        raise TimeoutError(
            f"Timed out after {self.startup_timeout_s:.1f}s waiting for Unity bridge on "
            f"{self.host}:{self.port}.\nLog tail ({self.log_file}):\n{tail}"
        )

    def _connect_existing(self) -> None:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.request_timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.request_timeout_s)
            self._sock = sock
            ping_resp = self._send_recv({"cmd": "ping"})
            if ping_resp["status"] != "ok":
                raise RuntimeError(f"Unity bridge ping failed: {ping_resp}")
        except OSError as exc:
            raise ConnectionError(
                f"Failed to connect to existing Unity bridge at {self.host}:{self.port}: {exc}"
            ) from exc

    def _recv_exact(self, n: int) -> bytes:
        if self._sock is None:
            raise RuntimeError("Unity bridge socket is not connected.")
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self._sock.recv(remaining)
            if not chunk:
                tail = _read_log_tail(self.log_file) if self.launch_unity else "<remote server>"
                raise RuntimeError(
                    f"Unity bridge closed connection unexpectedly while reading {n} bytes.\n"
                    f"Log tail:\n{tail}"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _send_recv(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._closed or self._sock is None:
            raise RuntimeError("UnityClosedLoopEnv is closed or disconnected.")
        encoded = json.dumps(payload).encode("utf-8")
        frame = struct.pack("<I", len(encoded)) + encoded
        try:
            self._sock.sendall(frame)
            header = self._recv_exact(4)
            (resp_len,) = struct.unpack("<I", header)
            if resp_len == 0 or resp_len > 64 * 1024 * 1024:
                raise RuntimeError(f"Invalid response frame length from Unity bridge: {resp_len}")
            resp_bytes = self._recv_exact(resp_len)
        except socket.timeout as exc:
            raise TimeoutError(
                f"Unity bridge IPC timed out after {self.request_timeout_s:.1f}s on cmd='{payload['cmd']}'."
            ) from exc

        resp: Dict[str, Any] = json.loads(resp_bytes.decode("utf-8"))
        if resp["status"] != "ok":
            raise RuntimeError(f"Unity bridge returned error for '{payload['cmd']}': {resp['error']}")
        return resp

    def _parse_observation(
        self,
        resp: Dict[str, Any],
        expected_warmup_steps: Optional[int] = None,
    ) -> UnityStepObservation:
        q_phys = np.asarray(resp["q_phys"], dtype=np.float32)
        dq_phys = np.asarray(resp["dq_phys"], dtype=np.float32)
        ee_pose = np.asarray(resp["ee_pose"], dtype=np.float32).reshape(4, 4)

        if q_phys.shape != (J,) or not np.all(np.isfinite(q_phys)):
            raise ValueError(f"Invalid q_phys from Unity bridge: shape={q_phys.shape}, values={q_phys}")
        if dq_phys.shape != (J,) or not np.all(np.isfinite(dq_phys)):
            raise ValueError(f"Invalid dq_phys from Unity bridge: shape={dq_phys.shape}, values={dq_phys}")
        if ee_pose.shape != (4, 4) or not np.all(np.isfinite(ee_pose)):
            raise ValueError(f"Invalid ee_pose from Unity bridge: shape={ee_pose.shape}, values={ee_pose}")

        raw_ev = base64.b64decode(resp["events_b64"])
        ev_np = np.frombuffer(raw_ev, dtype="<f4").copy()
        expected_ev_floats = C_EVENT * self.sensor_height * self.sensor_width
        if ev_np.size != expected_ev_floats:
            raise ValueError(
                f"Expected {expected_ev_floats} event floats ([{C_EVENT}, {self.sensor_height}, {self.sensor_width}]), "
                f"got {ev_np.size}."
            )
        events = torch.from_numpy(ev_np.reshape(1, C_EVENT, self.sensor_height, self.sensor_width)).float()
        assert_tensor_contract(
            events,
            (1, C_EVENT, self.sensor_height, self.sensor_width),
            "UnityClosedLoopEnv.events",
            check_finite=True,
        )

        warmup_events: Optional[torch.Tensor] = None
        if expected_warmup_steps is not None:
            raw_warmup = base64.b64decode(resp["warmup_events_b64"])
            w_np = np.frombuffer(raw_warmup, dtype="<f4").copy()
            t_len = expected_warmup_steps + 1
            if w_np.size != t_len * expected_ev_floats:
                raise ValueError(
                    f"Expected {t_len * expected_ev_floats} warmup event floats, got {w_np.size}."
                )
            warmup_events = torch.from_numpy(
                w_np.reshape(1, t_len, C_EVENT, self.sensor_height, self.sensor_width)
            ).float()
            assert_tensor_contract(
                warmup_events,
                (1, t_len, C_EVENT, self.sensor_height, self.sensor_width),
                "UnityClosedLoopEnv.warmup_events",
                check_finite=True,
            )

        return UnityStepObservation(
            q_phys=q_phys,
            dq_phys=dq_phys,
            events=events,
            ee_pose=ee_pose,
            payload_mass=float(resp["payload_mass"]),
            payload_shape=str(resp["payload_shape"]),
            grasp_lock_step=int(resp["grasp_lock_step"]),
            warmup_events=warmup_events,
        )

    def reset(
        self,
        trajectory_id: int,
        payload_mass_override: Optional[float] = None,
        friction_scale: float = 1.0,
        warmup_steps: int = 0,
        return_warmup_events: bool = False,
        use_compute_shader: Optional[bool] = None,
    ) -> UnityStepObservation:
        if not np.isfinite(friction_scale) or friction_scale <= 0.0:
            raise ValueError(f"friction_scale must be finite and > 0, got {friction_scale}")
        if payload_mass_override is not None and (
            not np.isfinite(payload_mass_override) or payload_mass_override <= 0.0
        ):
            raise ValueError(f"payload_mass_override must be finite and > 0, got {payload_mass_override}")

        shader_flag = self.use_compute_shader if use_compute_shader is None else bool(use_compute_shader)
        req: Dict[str, Any] = {
            "cmd": "reset",
            "trajectory_id": int(trajectory_id),
            "has_payload_mass_override": payload_mass_override is not None,
            "payload_mass_override": float(payload_mass_override) if payload_mass_override is not None else 0.0,
            "friction_scale": float(friction_scale),
            "warmup_steps": int(warmup_steps),
            "return_warmup_events": bool(return_warmup_events),
            "use_compute_shader": shader_flag,
        }
        resp = self._send_recv(req)
        return self._parse_observation(
            resp,
            expected_warmup_steps=int(warmup_steps) if return_warmup_events else None,
        )

    def step(
        self,
        action_u_t: np.ndarray,
        attach_payload: bool,
        dq_target: Optional[np.ndarray] = None,
        stiffness_mult: float = 1.0,
        damping_mult: float = 1.0,
    ) -> UnityStepObservation:
        u_arr = np.asarray(action_u_t, dtype=np.float32).reshape(-1)
        if u_arr.shape != (J,) or not np.all(np.isfinite(u_arr)):
            raise ValueError(f"action_u_t must have shape ({J},) and be finite, got {u_arr}")

        has_dq = dq_target is not None
        if dq_target is not None:
            dq_arr = np.asarray(dq_target, dtype=np.float32).reshape(-1)
            if dq_arr.shape != (J,) or not np.all(np.isfinite(dq_arr)):
                raise ValueError(f"dq_target must have shape ({J},) and be finite, got {dq_arr}")
            dq_list = [float(x) for x in dq_arr]
        else:
            dq_list = [0.0] * J

        req: Dict[str, Any] = {
            "cmd": "step",
            "action_u_t": [float(x) for x in u_arr],
            "attach_payload": bool(attach_payload),
            "has_dq_target": has_dq,
            "dq_target": dq_list,
            "stiffness_mult": float(stiffness_mult),
            "damping_mult": float(damping_mult),
        }
        resp = self._send_recv(req)
        return self._parse_observation(resp)

    def replay_waypoint_step(
        self,
        step_index: int,
        total_steps: int = 105,
    ) -> Tuple[UnityStepObservation, np.ndarray]:
        req: Dict[str, Any] = {
            "cmd": "replay_waypoint_step",
            "step_index": int(step_index),
            "total_steps": int(total_steps),
        }
        resp = self._send_recv(req)
        obs = self._parse_observation(resp)
        u_wp = np.asarray(resp["u_waypoint"], dtype=np.float32)
        return obs, u_wp

    def _terminate_proc(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        self._proc = None

    def close(self) -> None:
        if self._closed:
            return
        try:
            if (
                self._sock is not None
                and self.launch_unity
                and self._proc is not None
                and self._proc.poll() is None
            ):
                try:
                    self._send_recv({"cmd": "shutdown"})
                except (OSError, RuntimeError, TimeoutError) as exc:
                    warnings.warn(f"Unity bridge shutdown handshake error: {exc}", RuntimeWarning)
        finally:
            if self._sock is not None:
                self._sock.close()
                self._sock = None
            if self.launch_unity:
                self._terminate_proc()
            self._closed = True
