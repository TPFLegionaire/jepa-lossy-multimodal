"""Colab RTX 6000 Isolated & Combined Benchmark Runner (`jepa-lossy-multimodal` v0.3.0).

Hardware & Systems Profile:
  - Headless GPU rendering: `MUJOCO_GL=egl` configured prior to MuJoCo import on Linux / Colab.
  - Tensor Core acceleration: TF32 matmul/cuDNN enabled + `torch.bfloat16` AMP autocast.
  - In-VRAM token preloading: Frozen `DINOv2-S/14` (`vit_small_patch14_dinov2.lvd142m`, `1,920D`)
    spatial patch tokens preloaded directly into GPU VRAM to eliminate host-to-device epoch copies.
  - Crash-safe Drive persistence: Atomic per-seed checkpointing (`temp + fsync + os.replace`)
    across seeds `11, 23, 37, 53, 71` so interrupted Colab sessions resume without lost seed runs.

Runs the three v0.3.0 upgrades as separate, isolated experiments before combining them:
  - `EXP-01A` (Isolated Alive-Frame Wrist Self-Occlusion at Contact, `gate_a == 1.0`):
      Cross-modal Huber innovation clipping (`clip_c`) in `LossyMultimodalBeliefFusion.step()`
      vs. `v0.2.1` dead-frame-only gating (`clip_c=None`) and heteroscedastic soft variance weighting.
  - `EXP-01B` (Isolated Post-Grasp Unknown Payload Shift in `calib_mask_b`):
      Zero-gradient 10-step post-lift free-air payload gravity tare on top of `calib_mask_b`
      across `0.25-2.50 kg` unknown payloads over 5 persisted episodes vs. `v0.2.1` empty-gripper
      calibration and online SGD test-time training (TTT).
  - `EXP-01C` (Ma 2026 `arXiv:2609.09597v2` preprint `<= 8 N` Force-Reflex OOD Kill Gate):
      20 Hz outer belief loop (`01A + 01B`) paired above a 200 Hz deterministic `<= 8 N`
      `ForceAdmittanceReflexGuard` across ID (`1x` mass / `1x` friction) and OOD (`2x` mass /
      `0.5x` friction) on `Wipe`, `Door`, and `Occluded Insertion`, pitted against:
        1. Standalone 200 Hz reactive force control,
        2. Offline visuotactile IQL + 200 Hz guard,
        3. InfoNCE + Linear Split + 200 Hz guard,
        4. 20 Hz outer-only (`01A + 01B`) without the 200 Hz guard.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
elif sys.platform.startswith("win"):
    os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_lossy_multimodal import (
    ForceAdmittanceReflexGuard,
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    __version__,
    compute_sensor_health_gate,
)

DEFAULT_SEEDS: tuple[int, ...] = (11, 23, 37, 53, 71)
PAYLOADS_KG: tuple[float, ...] = (0.25, 0.75, 1.25, 1.85, 2.50)

EXP01A_METHODS: tuple[str, ...] = (
    "v021_dead_frame_only",
    "soft_variance_weighting",
    "exp01a_huber_clip",
)
EXP01B_METHODS: tuple[str, ...] = (
    "v021_empty_gripper_calib",
    "online_sgd_ttt",
    "exp01b_zero_grad_10step_tare",
)
EXP01C_METHODS: tuple[str, ...] = (
    "standalone_200hz_reactive",
    "offline_visuotactile_iql_guard",
    "infonce_linear_split_guard",
    "outer_20hz_01ab_no_guard",
    "v030_01ab_plus_200hz_guard",
)


def configure_rtx6000_precision(device: torch.device) -> dict[str, Any]:
    """Enable TF32 Tensor Cores and probe bfloat16 mixed-precision support on RTX 6000 / Ampere+ GPUs."""
    tf32_enabled = False
    bf16_enabled = False
    gpu_name = "CPU"
    vram_gb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        tf32_enabled = True
        bf16_enabled = bool(torch.cuda.is_bf16_supported())
        props = torch.cuda.get_device_properties(device)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024.0 ** 3), 2)
    return {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "tf32_enabled": tf32_enabled,
        "bfloat16_enabled": bf16_enabled,
        "mujoco_gl": os.environ.get("MUJOCO_GL", "native"),
    }


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON write (`temp + flush + fsync + os.replace`) for Google Drive checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    serialized = json.dumps(payload, indent=2)
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


class AtomicPerSeedCheckpointStore:
    """Isolated per-(experiment, seed) checkpoint store with atomic Drive resume."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)

    def seed_path(self, experiment: str, seed: int) -> Path:
        return self.root_dir / experiment / f"seed_{int(seed)}.json"

    def load_seed(self, experiment: str, seed: int) -> dict[str, Any] | None:
        p = self.seed_path(experiment, seed)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            isinstance(data, dict)
            and data.get("version") == __version__
            and data.get("experiment") == experiment
            and int(data.get("seed", -1)) == int(seed)
            and isinstance(data.get("methods"), dict)
        ):
            return data
        return None

    def save_seed(self, experiment: str, seed: int, record: dict[str, Any]) -> Path:
        payload = {
            "version": __version__,
            "experiment": experiment,
            "seed": int(seed),
            "saved_at_unix": round(time.time(), 3),
            **record,
        }
        dst = self.seed_path(experiment, seed)
        atomic_write_json(dst, payload)
        return dst


def ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float = 5e-2) -> torch.Tensor:
    n = max(1, x.shape[0])
    xf = x.to(dtype=torch.float64)
    yf = y.to(dtype=torch.float64)
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    xa = torch.cat([xf, ones], dim=-1)
    gram = (xa.T @ xa) / float(n)
    rhs = (xa.T @ yf) / float(n)
    eye = torch.eye(xa.shape[1], device=xf.device, dtype=torch.float64) * float(lam)
    eye[-1, -1] = 1e-8
    return torch.linalg.solve(gram + eye, rhs)


def ridge_predict(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float64)
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    return (torch.cat([xf, ones], dim=-1) @ w.to(device=xf.device, dtype=torch.float64)).to(dtype=torch.float32)


def r2_score_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Variance-weighted multi-output physical vector R^2 (`1 - sum ||y - y_hat||^2 / sum ||y - y_bar||^2`),
    preventing near-zero tangential force noise (`~0.02 N`) from dividing by `~0` alongside `20+ N` normal loads."""
    if y_true.shape[0] < 2:
        return 0.0
    yt = y_true.to(dtype=torch.float64)
    yp = y_pred.to(dtype=torch.float64)
    ss_res = (yt - yp).pow(2).sum()
    ss_tot = (yt - yt.mean(dim=0, keepdim=True)).pow(2).sum()
    if float(ss_tot.item()) <= 1e-8:
        return 0.0
    return float((1.0 - (ss_res / ss_tot)).item())


def pca_target_projection(x_train: torch.Tensor, k: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x_train.to(dtype=torch.float32)
    mu = xf.mean(dim=0, keepdim=True)
    xc = xf - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[: min(k, vh.shape[0]), :].T.contiguous()
    proj_std = (xc @ basis).std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-3)
    return mu, basis / proj_std


class FrozenDINOv2SpatialExtractor:
    """In-VRAM frozen `DINOv2-S/14` (`1,920D`: `CLS` + `2x2` quadrant pools) extractor with `bfloat16` AMP."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        use_bf16: bool = True,
    ) -> None:
        import timm

        self.device = device
        self.model_name = model_name
        self.use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.model = timm.create_model(model_name, pretrained=True, dynamic_img_size=True).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, rgb_chw_01: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        n = rgb_chw_01.shape[0]
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.use_bf16
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            for i in range(0, n, batch_size):
                chunk = rgb_chw_01[i : i + batch_size].to(self.device, dtype=torch.float32, non_blocking=True)
                normed = (chunk - self.mean) / self.std
                feats = self.model.forward_features(normed).to(dtype=torch.float32)
                cls_tok = F.normalize(feats[:, 0, :], dim=-1)
                patches = feats[:, -36:, :].reshape(-1, 6, 6, feats.shape[-1])
                q00 = F.normalize(patches[:, :3, :3, :].mean(dim=(1, 2)), dim=-1)
                q01 = F.normalize(patches[:, :3, 3:, :].mean(dim=(1, 2)), dim=-1)
                q10 = F.normalize(patches[:, 3:, :3, :].mean(dim=(1, 2)), dim=-1)
                q11 = F.normalize(patches[:, 3:, 3:, :].mean(dim=(1, 2)), dim=-1)
                # Central tabletop foveal pool resolves sub-3cm socket/handle shifts inside 84x84 frames
                fovea = F.normalize(patches[:, 2:5, 1:5, :].mean(dim=(1, 2)), dim=-1)
                outs.append(torch.cat([cls_tok, q00, q01, q10, q11, fovea], dim=-1))
        return torch.cat(outs, dim=0)


def make_blackout_rgb_like(rgb_chw_01: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Dead camera blackout frame (`~6/255`, `std=0.002 < 0.015` -> `gate_a == 0.0`)."""
    noise = torch.randn(rgb_chw_01.shape, generator=generator, device=rgb_chw_01.device, dtype=torch.float32) * 0.002
    return (torch.full_like(rgb_chw_01, 6.0 / 255.0) + noise).clamp(0.0, 1.0)


def render_alive_forearm_self_occlusion(img_hwc_u8: np.ndarray, phase: int = 0) -> np.ndarray:
    """Alive-frame Panda forearm/wrist/gripper self-occlusion at contact (`std >> 0.015` -> `gate_a == 1.0`).

    Simulates the high-contrast ivory-and-charcoal Panda forearm link + wrist flange sweeping across
    `agentview` during close contact, occluding workspace geometry while passing `compute_sensor_health_gate`.
    """
    out = img_hwc_u8.copy()
    shift = int(4 * math.sin(0.35 * phase))
    x0 = max(6, min(28, 18 + shift))
    # Panda ivory link shell + dark wrist cuff + specular ridge (high texture variance -> gate_a == 1.0)
    out[14:80, x0 : x0 + 46, :] = np.array([224, 226, 230], dtype=np.uint8)
    out[36:56, x0 + 3 : x0 + 43, :] = np.array([34, 38, 45], dtype=np.uint8)
    out[20:76, x0 + 18 : x0 + 25, :] = np.array([150, 156, 165], dtype=np.uint8)
    out[58:78, x0 + 8 : x0 + 38, :] = np.array([58, 62, 70], dtype=np.uint8)
    return out


def load_osc_pose_controller_config(suite_mod: Any) -> dict[str, Any]:
    """Load `OSC_POSE` controller configuration across robosuite 1.4.x and 1.5.x."""
    if hasattr(suite_mod, "load_controller_config"):
        return suite_mod.load_controller_config(default_controller="OSC_POSE")
    from robosuite.controllers import load_composite_controller_config

    return load_composite_controller_config(controller="BASIC")


def make_robosuite_env(
    suite_mod: Any,
    env_name: str,
    *,
    control_freq: int,
    controller_configs: dict[str, Any],
    xml_processor: Any | None = None,
    sim_timestep: float = 0.002,
    **kwargs: Any,
) -> Any:
    """Create a robosuite environment with optional `set_xml_processor` and exact `SIMULATION_TIMESTEP`."""
    import mujoco
    import robosuite.macros as rs_macros
    from robosuite.utils.binding_utils import MjData as _RsMjData

    if not hasattr(_RsMjData, "qM"):
        _RsMjData.qM = property(lambda self: self._data.qM if hasattr(self._data, "qM") else self._data)
    _orig_fullM = mujoco.mj_fullM
    if not getattr(_orig_fullM, "_rs_compat", False):
        def _compat_mj_fullM(m: Any, arg2: Any, arg3: Any) -> Any:
            if isinstance(arg2, np.ndarray) and not isinstance(arg3, np.ndarray):
                return _orig_fullM(m, arg3, arg2)
            return _orig_fullM(m, arg2, arg3)

        _compat_mj_fullM._rs_compat = True  # type: ignore[attr-defined]
        mujoco.mj_fullM = _compat_mj_fullM

    rs_macros.SIMULATION_TIMESTEP = float(sim_timestep)
    env = suite_mod.make(
        env_name,
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        control_freq=control_freq,
        controller_configs=controller_configs,
        **kwargs,
    )
    if xml_processor is not None:
        env.set_xml_processor(xml_processor)
        env.reset()
    env.hard_reset = False
    return env


def set_1khz_physics_timestep_xml(xml_str: str) -> str:
    """Set `<option timestep="0.001"/>` (1000 Hz physics) so 200 Hz inner control (`dt = 0.005 s`)
    executes an exact integer 5 physics substeps per inner reflex step (50 substeps per 20 Hz outer step)."""
    root = ET.fromstring(xml_str)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.001")
    return ET.tostring(root, encoding="unicode")


def inject_insertion_socket_xml(xml_str: str) -> str:
    """Inject a precision chamfered 4-wall insertion socket (`insertion_socket`) flush on the robosuite tabletop."""
    root = ET.fromstring(xml_str)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("MuJoCo XML missing <worldbody>.")

    z_table_top = 0.800
    table_body = worldbody.find("./body[@name='table']")
    if table_body is not None:
        tb_pos = [float(v) for v in table_body.attrib.get("pos", "0 0 0.8").split()]
        t_geom = table_body.find("./geom[@name='table_collision']")
        if t_geom is None:
            t_geom = table_body.find("./geom")
        if t_geom is not None and "size" in t_geom.attrib:
            tg_pos = [float(v) for v in t_geom.attrib.get("pos", "0 0 0").split()]
            tg_sz = [float(v) for v in t_geom.attrib["size"].split()]
            z_table_top = tb_pos[2] + tg_pos[2] + tg_sz[-1]
        else:
            z_table_top = tb_pos[2]

    socket_body = ET.SubElement(worldbody, "body", {"name": "insertion_socket", "pos": f"0.0 0.0 {z_table_top:.4f}"})
    # Low-profile 1.4 cm collar walls sized to PandaGripper footprint: fingertips seat cleanly onto socket_floor
    # without palm-rim crash when aligned (<= 1.8 cm), while lateral misalignment hits the collar rim.
    wall_specs = [
        ("socket_wall_px", "0.034 0.0 0.007", "0.010 0.056 0.007"),
        ("socket_wall_nx", "-0.034 0.0 0.007", "0.010 0.056 0.007"),
        ("socket_wall_py", "0.0 0.050 0.007", "0.024 0.010 0.007"),
        ("socket_wall_ny", "0.0 -0.050 0.007", "0.024 0.010 0.007"),
    ]
    for w_name, pos_s, size_s in wall_specs:
        ET.SubElement(
            socket_body,
            "geom",
            {
                "name": w_name,
                "type": "box",
                "pos": pos_s,
                "size": size_s,
                "rgba": "0.94 0.68 0.12 1.0",
                "friction": "0.45 0.005 0.0001",
            },
        )
    ET.SubElement(
        socket_body,
        "geom",
        {
            "name": "socket_floor",
            "type": "box",
            "pos": "0.0 0.0 0.003",
            "size": "0.024 0.040 0.003",
            "rgba": "0.08 0.25 0.28 1.0",
            "friction": "0.5 0.005 0.0001",
        },
    )
    return ET.tostring(root, encoding="unicode")


def inject_3d_forearm_occlusion_xml(xml_str: str) -> str:
    """Attach genuine 3D visual-only (`contype=0 conaffinity=0 mass=0`) Panda forearm/wrist shroud, dark F/T cuff,
    mounting bracket, and cable conduit geoms onto `robot0_right_hand` so self-occlusion is rendered natively in
    MuJoCo's 3D depth-buffered OpenGL renderer from `agentview` (`rgba` alpha toggled `0.0 <-> 1.0`)."""
    root = ET.fromstring(xml_str)
    hand_body = None
    for b_el in root.iter("body"):
        b_name = b_el.attrib.get("name", "")
        if b_name in ("robot0_right_hand", "robot0_link7"):
            hand_body = b_el
            if b_name == "robot0_right_hand":
                break
    if hand_body is None:
        return ET.tostring(root, encoding="unicode")

    specs = [
        ("occ3d_shell_main", "capsule", "0.110 0.00 0.025", "0.080 0.132", "0.88 0.89 0.91 0.0", "0.15 0.25 0.0"),
        ("occ3d_cuff_dark", "cylinder", "0.125 0.01 0.045", "0.084 0.036", "0.14 0.16 0.20 0.0", "0.15 0.25 0.0"),
        ("occ3d_bracket_rib", "box", "0.145 -0.02 0.015", "0.024 0.086 0.105", "0.58 0.62 0.66 0.0", "0.0 0.15 0.1"),
        ("occ3d_cable_loop", "capsule", "0.135 0.045 -0.025", "0.026 0.095", "0.20 0.22 0.26 0.0", "-0.2 0.1 0.0"),
    ]
    for name, gtype, pos, size, rgba, euler in specs:
        ET.SubElement(
            hand_body,
            "geom",
            {
                "name": name,
                "type": gtype,
                "pos": pos,
                "size": size,
                "rgba": rgba,
                "euler": euler,
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
                "mass": "0.0",
            },
        )
    return ET.tostring(root, encoding="unicode")


def set_3d_occlusion_visible(env: Any, visible: bool) -> int:
    """Toggle alpha visibility of 3D wrist/forearm self-occlusion geoms in MuJoCo's OpenGL renderer."""
    alpha = 1.0 if visible else 0.0
    count = 0
    for gid in range(int(env.sim.model.ngeom)):
        gname = env.sim.model.geom_id2name(gid) or ""
        if isinstance(gname, bytes):
            gname = gname.decode("utf-8")
        if gname.startswith("occ3d_"):
            env.sim.model.geom_rgba[gid, 3] = alpha
            count += 1
    return count


def render_3d_mesh_occluded_rgb_u8(env: Any, camera_name: str = "agentview") -> np.ndarray:
    """Render a native 3D depth-buffered MuJoCo OpenGL frame `[84, 84, 3]` (`uint8`) with 3D wrist/forearm occlusion."""
    try:
        n_occ = set_3d_occlusion_visible(env, True)
        raw = env.sim.render(width=84, height=84, camera_name=camera_name)
        img_u8 = np.flipud(raw).copy()
        if n_occ == 0:
            return render_alive_forearm_self_occlusion(img_u8, phase=0)
        return img_u8
    finally:
        set_3d_occlusion_visible(env, False)


def set_1khz_and_3d_occ_xml(xml_str: str) -> str:
    return inject_3d_forearm_occlusion_xml(set_1khz_physics_timestep_xml(xml_str))


def inject_insertion_socket_1khz_xml(xml_str: str) -> str:
    """Compose 1000 Hz physics timestep + tabletop low-profile insertion collar + 3D forearm occlusion rig."""
    return inject_3d_forearm_occlusion_xml(set_1khz_physics_timestep_xml(inject_insertion_socket_xml(xml_str)))


def set_elastomeric_pad_compliance(env: Any) -> None:
    """Configure soft 25 mm elastomeric contact pad impedance (`d0=0.05`, `solref=0.080s`) for `<= 8 N` manipulation."""
    env.sim.model.geom_solref[:, 0] = np.maximum(env.sim.model.geom_solref[:, 0], 0.080)
    env.sim.model.geom_solref[:, 1] = 1.25
    env.sim.model.geom_solimp[:, 0] = 0.05
    env.sim.model.geom_solimp[:, 1] = 0.72
    env.sim.model.geom_solimp[:, 2] = 0.025


def resolve_robot_eef_body_id(env: Any) -> int:
    """Resolve the gripper payload body ID **below** the wrist F/T sensor across `PandaGripper` and `WipingGripper`
    (so grasped payloads load the wrist F/T sensor, never falling back to tabletop `wipe_marker_*` bodies)."""
    model = env.sim.model
    raw_names = getattr(model, "body_names", ())
    name_set = {n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names if n}

    # Prefer child bodies at or below the wrist force sensor site (`gripper0_eef`, `ft_sensor_body`)
    for cand in ("gripper0_eef", "gripper0_wiping_gripper", "gripper0_right_gripper", "gripper0_right_hand"):
        if cand in name_set:
            return int(model.body_name2id(cand))

    nsensor = int(getattr(model, "nsensor", 0))
    site_bodyid = getattr(model, "site_bodyid", None)
    if site_bodyid is not None:
        for sid in range(nsensor):
            sname = model.sensor_id2name(sid) or ""
            if isinstance(sname, bytes):
                sname = sname.decode("utf-8")
            if "force" in sname.lower():
                site_id = int(model.sensor_objid[sid])
                return int(site_bodyid[site_id])

    for cand in ("robot0_right_hand", "robot0_link7"):
        if cand in name_set:
            return int(model.body_name2id(cand))

    nbody = int(model.nbody)
    for bid in range(nbody - 1, -1, -1):
        bname = model.body_id2name(bid) or ""
        if isinstance(bname, bytes):
            bname = bname.decode("utf-8")
        low = bname.lower()
        if any(tok in low for tok in ("gripper0", "wiping", "right_hand", "robot0_link7")):
            return int(bid)

    raise RuntimeError(f"Could not resolve robot end-effector body ID in model bodies: {sorted(name_set)[:12]}")


def read_antialiased_ft(env: Any) -> np.ndarray:
    return np.asarray(env.robots[0].recent_ee_forcetorques.average, dtype=np.float32).copy()


def resolve_wrist_force_site_rotation(env: Any) -> np.ndarray:
    """Return `3x3` sensor-site-to-world rotation matrix `R_ft_site(q)` from onboard kinematics."""
    sim = env.sim
    model = sim.model
    nsensor = int(getattr(model, "nsensor", 0))
    for sid in range(nsensor):
        sname = model.sensor_id2name(sid) or ""
        if isinstance(sname, bytes):
            sname = sname.decode("utf-8")
        if "force" in sname.lower():
            site_id = int(model.sensor_objid[sid])
            return np.asarray(sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)

    eef_site_id = getattr(env.robots[0], "eef_site_id", None)
    if isinstance(eef_site_id, int):
        return np.asarray(sim.data.site_xmat[eef_site_id], dtype=np.float64).reshape(3, 3)
    if isinstance(eef_site_id, dict) and eef_site_id:
        first_sid = int(next(iter(eef_site_id.values())))
        return np.asarray(sim.data.site_xmat[first_sid], dtype=np.float64).reshape(3, 3)
    raise RuntimeError("Could not resolve wrist force sensor site rotation matrix.")


def read_instantaneous_wrist_force_world(env: Any) -> np.ndarray:
    """Read instantaneous 200 Hz onboard wrist force rotated into the world frame `-R_ft_site(q) @ ee_force`.

    In MuJoCo `mjSENS_FORCE`, `s_force = R_site^T F_{parent->child}^{world} ≈ -R_site^T (F_ext^{world} + m g^{world})`,
    so `-R_site @ s_force ≈ F_ext^{world} + m g^{world}` aligns directly with world-frame `OSC_POSE` `[dx, dy, dz]`
    commands and keeps free-air payload gravity `m g^{world}` rotation-invariant across wrist orientations.
    """
    s_force_local = np.asarray(env.robots[0].ee_force, dtype=np.float64).reshape(3)
    r_site_world = resolve_wrist_force_site_rotation(env)
    return (-r_site_world @ s_force_local).astype(np.float32)


def measure_true_external_contact_force_world(
    env: Any,
    robot_geom_ids: set[int],
    obstacle_geom_ids: set[int],
) -> np.ndarray:
    """Exact ground-truth world-frame contact reaction force `[3]` (N) exerted BY obstacles ON the robot."""
    import mujoco

    sim = env.sim
    model, data = sim.model._model, sim.data._data
    f_world_total = np.zeros((3,), dtype=np.float64)
    c_wrench = np.zeros((6,), dtype=np.float64)

    for idx_c in range(int(data.ncon)):
        con = data.contact[idx_c]
        g1, g2 = int(con.geom1), int(con.geom2)
        r_is_1 = (g1 in robot_geom_ids) and (g2 in obstacle_geom_ids)
        r_is_2 = (g2 in robot_geom_ids) and (g1 in obstacle_geom_ids)
        if not (r_is_1 or r_is_2):
            continue
        c_wrench.fill(0.0)
        mujoco.mj_contactForce(model, data, idx_c, c_wrench)
        # con.frame rows are [normal, tangent1, tangent2] in world coordinates (from geom1 toward geom2)
        frame_mat = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        f_on_geom2 = frame_mat.T @ c_wrench[:3]
        f_world_total += f_on_geom2 if r_is_2 else (-f_on_geom2)

    return f_world_total.astype(np.float32)


def discover_robot_and_obstacle_geoms(env: Any, obstacle_keywords: tuple[str, ...]) -> tuple[set[int], set[int]]:
    robot_geoms: set[int] = set()
    obs_geoms: set[int] = set()
    ngeom = int(env.sim.model.ngeom)
    for gid in range(ngeom):
        gname = env.sim.model.geom_id2name(gid) or ""
        bname = env.sim.model.body_id2name(int(env.sim.model.geom_bodyid[gid])) or ""
        tag = f"{bname}:{gname}".lower()
        if any(k in tag for k in ("robot0", "gripper0", "wiping")):
            robot_geoms.add(gid)
        elif any(k in tag for k in obstacle_keywords):
            obs_geoms.add(gid)
    return robot_geoms, obs_geoms


def render_camera_20hz_rgb(env: Any, camera_name: str = "agentview") -> torch.Tensor:
    """Render a single `84x84` RGB frame `[1, 3, 84, 84]` in `[0, 1]` directly via EGL at 20 Hz."""
    raw = env.sim.render(width=84, height=84, camera_name=camera_name)
    img_u8 = np.flipud(raw).copy()
    return torch.from_numpy(img_u8).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0


def preload_task_tokens_in_vram(
    task_dict: dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Pin pre-extracted DINOv2-S/14 tokens & telemetry tensors directly in GPU VRAM."""
    tok_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    pinned: dict[str, torch.Tensor] = {}
    for key, val in task_dict.items():
        if key in ("feat_a_t", "feat_a_n", "feat_a_occ_t"):
            pinned[key] = val.to(device=device, dtype=tok_dtype, non_blocking=True)
        else:
            pinned[key] = val.to(device=device, non_blocking=True)
    return pinned


def collect_v030_datasets(
    extractor: FrozenDINOv2SpatialExtractor,
    cache_path: Path,
    force_recollect: bool = False,
) -> dict[str, Any]:
    """Collect Wipe, Door, and Occluded Insertion MuJoCo + DINOv2-S/14 datasets (cached cleanly on disk/Drive)."""
    import robosuite as suite

    if cache_path.exists() and not force_recollect:
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    t0 = time.time()
    cfg = load_osc_pose_controller_config(suite)
    cfg["kp"] = 60
    rng = np.random.default_rng(20261231)

    def _pack(
        rgb_t_l: list[np.ndarray],
        rgb_n_l: list[np.ndarray],
        rgb_occ_l: list[np.ndarray],
        bus_t_l: list[np.ndarray],
        bus_n_l: list[np.ndarray],
        ft_ext_l: list[np.ndarray],
        act_l: list[np.ndarray],
        ep_l: list[int],
        air_l: list[bool],
        cz_l: list[bool],
        pose_l: list[np.ndarray],
        targ_l: list[np.ndarray],
    ) -> dict[str, torch.Tensor]:
        def _chw(lst: list[np.ndarray]) -> torch.Tensor:
            return torch.from_numpy(np.stack(lst, axis=0)).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0

        rgb_t = _chw(rgb_t_l)
        rgb_n = _chw(rgb_n_l)
        rgb_occ = _chw(rgb_occ_l)
        return {
            "feat_a_t": extractor.extract(rgb_t).cpu(),
            "feat_a_n": extractor.extract(rgb_n).cpu(),
            "feat_a_occ_t": extractor.extract(rgb_occ).cpu(),
            "occ_gate_min": compute_sensor_health_gate(rgb_occ, is_image=True).min().cpu(),
            "bus_raw_t": torch.from_numpy(np.stack(bus_t_l, axis=0)),
            "bus_raw_n": torch.from_numpy(np.stack(bus_n_l, axis=0)),
            "ft_ext_true": torch.from_numpy(np.stack(ft_ext_l, axis=0)),
            "act": torch.from_numpy(np.stack(act_l, axis=0)),
            "ep": torch.tensor(ep_l, dtype=torch.long),
            "is_free_air": torch.tensor(air_l, dtype=torch.bool),
            "is_contact_zone": torch.tensor(cz_l, dtype=torch.bool),
            "pose": torch.from_numpy(np.stack(pose_l, axis=0)),
            "vis_target": torch.from_numpy(np.stack(targ_l, axis=0)),
        }

    # 1. Door dataset (28 episodes x 44 steps, native 3D MuJoCo OpenGL self-occlusion)
    env_d = make_robosuite_env(
        suite, "Door", control_freq=20, controller_configs=cfg,
        xml_processor=inject_3d_forearm_occlusion_xml, sim_timestep=0.002,
        use_latch=False, use_camera_obs=True, camera_names=["agentview"], camera_heights=84, camera_widths=84,
    )
    base_pos_d = env_d.sim.model.body_pos.copy()
    r_geoms_d, o_geoms_d = discover_robot_and_obstacle_geoms(env_d, ("door", "handle", "latch", "frame"))
    d_img_t, d_img_n, d_img_occ, d_bus_t, d_bus_n, d_ext, d_act, d_ep, d_air, d_cz, d_pose, d_targ = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    door_modes = ["air", "unlocked", "locked", "unlocked"] * 7
    for ep, mode in enumerate(door_modes):
        obs = env_d.reset()
        env_d.sim.model.body_pos[:] = base_pos_d
        set_elastomeric_pad_compliance(env_d)
        set_3d_occlusion_visible(env_d, False)
        hid = env_d.sim.model.joint_name2id("Door_hinge")
        did = int(env_d.sim.model.jnt_dofadr[hid])
        env_d.sim.model.dof_damping[did] = 0.03
        env_d.sim.model.dof_frictionloss[did] = 0.01
        dbid = env_d.sim.model.body_name2id("Door_main")
        env_d.sim.model.body_pos[dbid, 0] += 0.0 if mode == "air" else float(rng.uniform(-0.045, 0.045))
        env_d.sim.model.jnt_range[hid] = np.array([-0.002, 0.002] if mode == "locked" else [-0.45, 0.45], dtype=np.float64)
        env_d.sim.forward()
        obs = env_d._get_observations(force_update=True)
        hpos_init = obs["handle_pos"].copy().astype(np.float32)
        bar_pt = hpos_init + np.array([0.045, 0.0, 0.0], dtype=np.float32)
        ph = float(rng.uniform(0.0, 2.0 * math.pi))

        for step in range(44):
            eef = obs["robot0_eef_pos"].copy().astype(np.float32)
            ft_t = read_antialiased_ft(env_d)
            bus_t = np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], ft_t]).astype(np.float32)
            img_t = np.flipud(obs["agentview_image"]).copy()
            img_occ = render_3d_mesh_occluded_rgb_u8(env_d)
            f_true = measure_true_external_contact_force_world(env_d, r_geoms_d, o_geoms_d)

            if mode == "air":
                goal = np.array([-0.10 + 0.08 * math.sin(0.22 * step + ph), 0.04 + 0.06 * math.cos(0.19 * step), 1.06 + 0.04 * math.sin(0.16 * step)])
                act7 = np.array([*np.clip((goal - eef) * 8.5, -0.65, 0.65), 0.35 * math.sin(0.25 * step), 0.35 * math.cos(0.22 * step), 0.0, 1.0], dtype=np.float32)
            elif eef[1] > bar_pt[1] + 0.032 and step < 18:
                act7 = np.array([*np.clip((bar_pt + np.array([0.0, 0.035, 0.0]) - eef) * 12.0, -0.88, 0.88), 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            else:
                dxz = np.clip((bar_pt[[0, 2]] - eef[[0, 2]]) * 8.0, -0.35, 0.35)
                act7 = np.array([dxz[0], -0.36, dxz[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

            obs_n, _, _, _ = env_d.step(act7)
            bus_n = np.concatenate([obs_n["robot0_joint_pos_cos"], obs_n["robot0_joint_pos_sin"], read_antialiased_ft(env_d)]).astype(np.float32)
            d_img_t.append(img_t)
            d_img_n.append(np.flipud(obs_n["agentview_image"]).copy())
            d_img_occ.append(img_occ)
            d_bus_t.append(bus_t)
            d_bus_n.append(bus_n)
            d_ext.append(f_true)
            d_act.append(act7)
            d_ep.append(ep)
            d_air.append(bool(mode == "air" and float(np.linalg.norm(f_true)) < 0.2))
            d_cz.append(bool(mode != "air" and step >= 20))
            d_pose.append(eef)
            d_targ.append(hpos_init)
            obs = obs_n
    env_d.close()

    # 2. Wipe dataset (28 episodes x 46 steps, native 3D MuJoCo OpenGL self-occlusion + firm table contact)
    env_w = make_robosuite_env(
        suite, "Wipe", control_freq=20, controller_configs=cfg,
        xml_processor=inject_3d_forearm_occlusion_xml, sim_timestep=0.002,
        use_camera_obs=True, camera_names=["agentview"], camera_heights=84, camera_widths=84,
    )
    base_pos_w = env_w.sim.model.body_pos.copy()
    r_geoms_w, o_geoms_w = discover_robot_and_obstacle_geoms(env_w, ("table",))
    w_img_t, w_img_n, w_img_occ, w_bus_t, w_bus_n, w_ext, w_act, w_ep, w_air, w_cz, w_pose, w_targ = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    for ep in range(28):
        is_air_ep = (ep % 4) == 0
        obs = env_w.reset()
        env_w.sim.model.body_pos[:] = base_pos_w
        set_elastomeric_pad_compliance(env_w)
        set_3d_occlusion_visible(env_w, False)
        tbid = env_w.sim.model.body_name2id("table")
        dz_off = 0.0 if is_air_ep else float(rng.choice([-0.014, -0.008, 0.0, 0.008, 0.014]))
        env_w.sim.model.body_pos[tbid, 2] += dz_off
        env_w.sim.forward()
        obs = env_w._get_observations(force_update=True)
        w_cent = np.array([*obs["wipe_centroid"][:2], 0.904 + dz_off], dtype=np.float32)
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        touched = False
        touch_step = 0
        anchor_xy = obs["robot0_eef_pos"][:2].copy()

        for step in range(46):
            eef = obs["robot0_eef_pos"].copy().astype(np.float32)
            ft_t = read_antialiased_ft(env_w)
            bus_t = np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], ft_t]).astype(np.float32)
            img_t = np.flipud(obs["agentview_image"]).copy()
            img_occ = render_3d_mesh_occluded_rgb_u8(env_w)
            f_true = measure_true_external_contact_force_world(env_w, r_geoms_w, o_geoms_w)

            if is_air_ep:
                z_air_goal = 0.92 + 0.12 * (0.5 + 0.5 * math.sin(0.20 * step + ph))
                dz = float(np.clip((z_air_goal - eef[2]) * 8.0, -0.65, 0.65))
                act6 = np.array([0.28 * math.sin(0.24 * step + ph), 0.28 * math.cos(0.24 * step + ph), dz, 0.35 * math.sin(0.28 * step), 0.35 * math.cos(0.28 * step), 0.0], dtype=np.float32)
            elif not touched:
                dxy = np.clip((np.array([0.02, 0.0]) - eef[:2]) * 7.0, -0.50, 0.50)
                dz = -0.92 if eef[2] > (0.916 + dz_off) else -0.24
                if float(np.linalg.norm(f_true)) >= 1.2 or step >= 22:
                    touched = True
                    touch_step = step
                    anchor_xy = eef[:2].copy()
                act6 = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                ts = step - touch_step
                goal_xy = anchor_xy + np.array([0.08 * min(1.0, (ts + 1.5) / 18.0), 0.03 * math.sin(0.24 * ts + ph)])
                dxy = np.clip((goal_xy - eef[:2]) * 9.0, -0.60, 0.60)
                act6 = np.array([dxy[0], dxy[1], -0.20, 0.0, 0.0, 0.0], dtype=np.float32)

            obs_n, _, _, _ = env_w.step(act6)
            bus_n = np.concatenate([obs_n["robot0_joint_pos_cos"], obs_n["robot0_joint_pos_sin"], read_antialiased_ft(env_w)]).astype(np.float32)
            w_img_t.append(img_t)
            w_img_n.append(np.flipud(obs_n["agentview_image"]).copy())
            w_img_occ.append(img_occ)
            w_bus_t.append(bus_t)
            w_bus_n.append(bus_n)
            w_ext.append(f_true)
            w_act.append(act6)
            w_ep.append(ep)
            w_air.append(bool(is_air_ep and float(np.linalg.norm(f_true)) < 0.2))
            w_cz.append(bool((not is_air_ep) and touched))
            w_pose.append(eef)
            w_targ.append(w_cent)
            obs = obs_n
    env_w.close()

    # 3. Occluded Insertion dataset (28 episodes x 42 steps, Lift + low-profile socket + native 3D OpenGL occlusion)
    env_i = make_robosuite_env(
        suite, "Lift", control_freq=20, controller_configs=cfg,
        xml_processor=lambda x: inject_3d_forearm_occlusion_xml(inject_insertion_socket_xml(x)),
        sim_timestep=0.002,
        use_camera_obs=True, camera_names=["agentview"], camera_heights=84, camera_widths=84,
    )
    r_geoms_i, o_geoms_i = discover_robot_and_obstacle_geoms(env_i, ("socket", "table"))
    i_img_t, i_img_n, i_img_occ, i_bus_t, i_bus_n, i_ext, i_act, i_ep, i_air, i_cz, i_pose, i_targ = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    s_bid = env_i.sim.model.body_name2id("insertion_socket")
    c_bid = env_i.sim.model.body_name2id("cube_main")
    base_pos_i = env_i.sim.model.body_pos.copy()
    for ep in range(28):
        is_air_ep = (ep % 4) == 0
        obs = env_i.reset()
        env_i.sim.model.body_pos[:] = base_pos_i
        set_elastomeric_pad_compliance(env_i)
        set_3d_occlusion_visible(env_i, False)
        c_jadr = int(env_i.sim.model.jnt_qposadr[env_i.sim.model.body_jntadr[c_bid]])
        env_i.sim.data.qpos[c_jadr : c_jadr + 3] = np.array([0.28, 0.28, 0.83])
        sx = 0.0 if is_air_ep else float(rng.uniform(-0.032, 0.032))
        sy = 0.0 if is_air_ep else float(rng.uniform(-0.032, 0.032))
        env_i.sim.model.body_pos[s_bid, :2] = np.array([sx, sy])
        env_i.sim.forward()
        obs = env_i._get_observations(force_update=True)
        sock_pos = env_i.sim.model.body_pos[s_bid].copy().astype(np.float32)
        ph = float(rng.uniform(0.0, 2.0 * math.pi))

        for step in range(42):
            eef = obs["robot0_eef_pos"].copy().astype(np.float32)
            ft_t = read_antialiased_ft(env_i)
            bus_t = np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], ft_t]).astype(np.float32)
            img_t = np.flipud(obs["agentview_image"]).copy()
            img_occ = render_3d_mesh_occluded_rgb_u8(env_i)
            f_true = measure_true_external_contact_force_world(env_i, r_geoms_i, o_geoms_i)

            if is_air_ep:
                goal = np.array([0.06 * math.sin(0.22 * step + ph), 0.06 * math.cos(0.20 * step), 0.94 + 0.08 * math.sin(0.18 * step)])
                act7 = np.array([*np.clip((goal - eef) * 8.0, -0.6, 0.6), 0.35 * math.sin(0.25 * step), 0.35 * math.cos(0.25 * step), 0.0, 1.0], dtype=np.float32)
            elif step < 14:
                above = sock_pos + np.array([float(rng.uniform(-0.006, 0.006)), float(rng.uniform(-0.006, 0.006)), 0.055])
                act7 = np.array([*np.clip((above - eef) * 12.0, -0.85, 0.85), 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            else:
                goal = sock_pos + np.array([0.0, 0.0, 0.006])
                dxy = np.clip((goal[:2] - eef[:2]) * 11.0, -0.6, 0.6)
                dz = float(np.clip((goal[2] - eef[2]) * 9.0, -0.55, 0.15))
                act7 = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

            obs_n, _, _, _ = env_i.step(act7)
            bus_n = np.concatenate([obs_n["robot0_joint_pos_cos"], obs_n["robot0_joint_pos_sin"], read_antialiased_ft(env_i)]).astype(np.float32)
            i_img_t.append(img_t)
            i_img_n.append(np.flipud(obs_n["agentview_image"]).copy())
            i_img_occ.append(img_occ)
            i_bus_t.append(bus_t)
            i_bus_n.append(bus_n)
            i_ext.append(f_true)
            i_act.append(act7)
            i_ep.append(ep)
            i_air.append(bool(is_air_ep and float(np.linalg.norm(f_true)) < 0.2))
            i_cz.append(bool((not is_air_ep) and step >= 18))
            i_pose.append(eef)
            i_targ.append(sock_pos)
            obs = obs_n
    env_i.close()

    gen_blk = torch.Generator(device="cpu").manual_seed(9001)
    sample_rgb = torch.from_numpy(np.stack(d_img_t[:32], axis=0)).permute(0, 3, 1, 2).float() / 255.0
    blk_rgb = make_blackout_rgb_like(sample_rgb, generator=gen_blk)
    blk_tokens = extractor.extract(blk_rgb).cpu()

    payload = {
        "version": __version__,
        "collection_seconds": round(time.time() - t0, 2),
        "dino_blackout_templates": blk_tokens,
        "door": _pack(d_img_t, d_img_n, d_img_occ, d_bus_t, d_bus_n, d_ext, d_act, d_ep, d_air, d_cz, d_pose, d_targ),
        "wipe": _pack(w_img_t, w_img_n, w_img_occ, w_bus_t, w_bus_n, w_ext, w_act, w_ep, w_air, w_cz, w_pose, w_targ),
        "insertion": _pack(i_img_t, i_img_n, i_img_occ, i_bus_t, i_bus_n, i_ext, i_act, i_ep, i_air, i_cz, i_pose, i_targ),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


class ModalityEncoder(nn.Module):
    """Stream encoder: `LayerNorm` MLP for high-dim vision tokens (`in_dim >= 128`), and kinematics-anchored
    linear-residual + bounded `Tanh` network for the `20D` `[14D joint_cos/sin, 6D F/T]` proprio-wrench bus
    (avoiding cross-channel `LayerNorm(20)` magnitude collapse under `0.25-2.50 kg` post-grasp payload shifts)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, shared_dim: int = 6) -> None:
        super().__init__()
        self.is_proprio_ft_bus = (in_dim == 20) and (out_dim > shared_dim)
        self.shared_dim = shared_dim
        if self.is_proprio_ft_bus:
            priv_dim = out_dim - shared_dim
            self.kin_net = nn.Sequential(
                nn.Linear(14, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, shared_dim),
            )
            self.priv_skip = nn.Linear(in_dim, priv_dim)
            self.priv_mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, priv_dim),
            )
        else:
            norm: nn.Module = nn.LayerNorm(in_dim) if in_dim >= 128 else nn.Identity()
            self.net = nn.Sequential(
                norm,
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(dtype=torch.float32)
        if self.is_proprio_ft_bus:
            sh = self.kin_net(xf[:, :14])
            pb = self.priv_skip(xf) + 0.35 * self.priv_mlp(xf)
            return torch.cat([sh, pb], dim=-1)
        return self.net(xf)


def train_g4_and_baselines_for_task(
    task_vram: dict[str, torch.Tensor],
    blk_pool_vram: torch.Tensor,
    seed: int,
    device: torch.device,
    *,
    epochs: int = 220,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Train D=24 `LossyMultimodalGramLoss` (with `calib_mask_b`), heteroscedastic variance heads,
    `InfoNCE + Linear Split`, and `Offline Visuotactile IQL` directly on VRAM-preloaded tokens."""
    set_all_seeds(seed)
    tr_mask = (task_vram["ep"] % 4) != 3
    bus_mu = task_vram["bus_raw_t"][tr_mask].mean(0, keepdim=True)
    bus_sd = task_vram["bus_raw_t"][tr_mask].std(0, unbiased=False, keepdim=True).clamp(min=0.05)

    xa_t = task_vram["feat_a_t"][tr_mask].to(dtype=torch.float32)
    xa_n = task_vram["feat_a_n"][tr_mask].to(dtype=torch.float32)
    xb_t = ((task_vram["bus_raw_t"][tr_mask] - bus_mu) / bus_sd).to(dtype=torch.float32)
    xb_n = ((task_vram["bus_raw_n"][tr_mask] - bus_mu) / bus_sd).to(dtype=torch.float32)
    ac = task_vram["act"][tr_mask].to(dtype=torch.float32)
    cm_b = task_vram["is_free_air"][tr_mask].to(dtype=torch.float32)

    n, in_a, in_b, act_dim = xa_t.shape[0], xa_t.shape[-1], xb_t.shape[-1], ac.shape[-1]
    d_sh, d_pa, d_pb = 6, 9, 9

    mu_a, proj_a = pca_target_projection(xa_t, k=64)
    w_bus = torch.tensor([0.6] * 14 + [1.5] * 6, device=device, dtype=torch.float32)
    proj_b = torch.diag(w_bus)

    gen = torch.Generator(device=device).manual_seed(seed * 131 + 17)
    u_t = torch.rand((n,), generator=gen, device=device)
    u_n = torch.rand((n,), generator=gen, device=device)
    drop_a_t, drop_b_t = u_t < 0.12, (u_t >= 0.12) & (u_t < 0.20)
    drop_a_n, drop_b_n = u_n < 0.12, (u_n >= 0.12) & (u_n < 0.20)

    blk_f = blk_pool_vram.to(device=device, dtype=torch.float32)
    idx_bt = torch.randint(0, blk_f.shape[0], (n,), generator=gen, device=device)
    idx_bn = torch.randint(0, blk_f.shape[0], (n,), generator=gen, device=device)
    xa_tr_t = torch.where(drop_a_t.unsqueeze(-1), blk_f[idx_bt], xa_t)
    xa_tr_n = torch.where(drop_a_n.unsqueeze(-1), blk_f[idx_bn], xa_n)
    xb_tr_t = torch.where(drop_b_t.unsqueeze(-1), torch.zeros_like(xb_t), xb_t)
    xb_tr_n = torch.where(drop_b_n.unsqueeze(-1), torch.zeros_like(xb_n), xb_n)

    ga_t = (~drop_a_t).to(torch.float32)
    gb_t = compute_sensor_health_gate(xb_tr_t, is_image=False)
    ga_n = (~drop_a_n).to(torch.float32)
    gb_n = compute_sensor_health_gate(xb_tr_n, is_image=False)

    targ_a_t, targ_a_n = (xa_tr_t - mu_a) @ proj_a, (xa_tr_n - mu_a) @ proj_a
    targ_b_t, targ_b_n = xb_tr_t @ proj_b, xb_tr_n @ proj_b

    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    # 1. LossyMultimodalGramLoss (D = 6 + 9 + 9 = 24)
    enc_a = ModalityEncoder(in_a, d_sh + d_pa).to(device)
    enc_b = ModalityEncoder(in_b, d_sh + d_pb).to(device)
    g4_loss = LossyMultimodalGramLoss(
        shared_dim=d_sh, priv_dim_a=d_pa, priv_dim_b=d_pb, action_dim=act_dim,
        hidden_dim=96, ridge_lambda=5e-2, align_weight=4.5, dyn_shared_weight=0.75,
        dyn_priv_weight=0.75, idm_shared_weight=0.15,
        obs_dim_a=targ_a_t.shape[-1], obs_dim_b=targ_b_t.shape[-1], suff_weight=4.5,
    ).to(device)
    opt_g4 = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *g4_loss.parameters()], lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            ra_c, rb_c = enc_a(xa_tr_t), enc_b(xb_tr_t)
            ra_nx, rb_nx = enc_a(xa_tr_n), enc_b(xb_tr_n)
        out = g4_loss(
            ra_c.float(), rb_c.float(), ra_nx.float(), rb_nx.float(), ac,
            gate_a_t=ga_t, gate_b_t=gb_t, gate_a_next=ga_n, gate_b_next=gb_n,
            calib_mask_b_t=cm_b, calib_mask_b_next=cm_b,
            obs_a_t=targ_a_t, obs_b_t=targ_b_t, obs_a_next=targ_a_n, obs_b_next=targ_b_n,
        )
        opt_g4.zero_grad()
        out.loss.backward()
        opt_g4.step()
    enc_a.eval()
    enc_b.eval()
    g4_loss.eval()

    # 2. Heteroscedastic Soft Variance Weighting head (for EXP-01A)
    var_head_a = nn.Sequential(nn.Linear(in_a, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
    var_head_b = nn.Sequential(nn.Linear(in_b, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    opt_var = torch.optim.AdamW([*var_head_a.parameters(), *var_head_b.parameters()], lr=3e-3)
    with torch.no_grad():
        ra_det, rb_det = enc_a(xa_t), enc_b(xb_t)
    for _ in range(120):
        lva = var_head_a(xa_t).clamp(-4.0, 4.0)
        lvb = var_head_b(xb_t).clamp(-4.0, 4.0)
        vtot = torch.exp(lva) + torch.exp(lvb)
        nll = 0.5 * ((ra_det[:, :d_sh] - rb_det[:, :d_sh]).pow(2).mean(-1, keepdim=True) / vtot + torch.log(vtot)).mean()
        opt_var.zero_grad()
        nll.backward()
        opt_var.step()
    var_head_a.eval()
    var_head_b.eval()

    # 3. Standard InfoNCE + Linear Split (for EXP-01C)
    enc_a_nce = ModalityEncoder(in_a, d_sh + d_pa).to(device)
    enc_b_nce = ModalityEncoder(in_b, d_sh + d_pb).to(device)
    pred_nce = nn.Sequential(nn.Linear(24 + act_dim, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
    dec_a_nce = nn.Sequential(nn.Linear(d_sh + d_pa, 96), nn.SiLU(), nn.Linear(96, targ_a_t.shape[-1])).to(device)
    dec_b_nce = nn.Sequential(nn.Linear(d_sh + d_pb, 96), nn.SiLU(), nn.Linear(96, targ_b_t.shape[-1])).to(device)
    opt_nce = torch.optim.AdamW(
        [*enc_a_nce.parameters(), *enc_b_nce.parameters(), *pred_nce.parameters(), *dec_a_nce.parameters(), *dec_b_nce.parameters()],
        lr=3e-3, weight_decay=1e-4,
    )
    for _ in range(epochs):
        ra_c, rb_c = enc_a_nce(xa_tr_t), enc_b_nce(xb_tr_t)
        ra_nx, rb_nx = enc_a_nce(xa_tr_n).detach(), enc_b_nce(xb_tr_n).detach()
        sha, paa = ra_c[:, :d_sh], ra_c[:, d_sh:]
        shb, pbb = rb_c[:, :d_sh], rb_c[:, d_sh:]
        idx = torch.randperm(n, device=device)[: min(256, n)]
        logits = (F.normalize(sha[idx], dim=-1) @ F.normalize(shb[idx], dim=-1).T) / 0.12
        lbl = torch.arange(idx.shape[0], device=device)
        l_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
        sh_m = 0.5 * (sha + shb)
        sh_mn = 0.5 * (ra_nx[:, :d_sh] + rb_nx[:, :d_sh])
        sh_c = sh_m - sh_m.mean(0, keepdim=True)
        l_lin = ((sh_c.T @ (paa - paa.mean(0, keepdim=True))) / n).pow(2).mean() + (
            (sh_c.T @ (pbb - pbb.mean(0, keepdim=True))) / n
        ).pow(2).mean()
        loss_n = (
            l_nce
            + F.mse_loss(pred_nce(torch.cat([sh_m, paa, pbb, ac], dim=-1)), torch.cat([sh_mn, ra_nx[:, d_sh:], rb_nx[:, d_sh:]], dim=-1))
            + 2.0 * F.mse_loss(dec_a_nce(torch.cat([sh_m.detach(), paa], dim=-1)), targ_a_t)
            + 2.0 * F.mse_loss(dec_b_nce(torch.cat([sh_m.detach(), pbb], dim=-1)), targ_b_t)
            + 2.0 * l_lin
        )
        opt_nce.zero_grad()
        loss_n.backward()
        opt_nce.step()
    enc_a_nce.eval()
    enc_b_nce.eval()

    # 4. Offline Visuotactile IQL Actor (expectile V + TD Q + advantage-weighted actor, for EXP-01C)
    s_iql = torch.cat([targ_a_t, xb_tr_t], dim=-1)
    s_iql_n = torch.cat([targ_a_n, xb_tr_n], dim=-1)
    f_mag_tr = torch.linalg.vector_norm(task_vram["ft_ext_true"][tr_mask].float(), dim=-1)
    pose_err_tr = torch.linalg.vector_norm(
        (task_vram["pose"][tr_mask] - task_vram["vis_target"][tr_mask]).float(), dim=-1
    )
    rew_iql = -4.0 * pose_err_tr - 0.12 * (f_mag_tr - 4.5).clamp(min=0.0)
    s_dim = s_iql.shape[-1]
    q_iql = nn.Sequential(nn.Linear(s_dim + act_dim, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
    v_iql = nn.Sequential(nn.Linear(s_dim, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
    pi_iql = nn.Sequential(nn.Linear(s_dim, 128), nn.SiLU(), nn.Linear(128, act_dim), nn.Tanh()).to(device)
    opt_iql = torch.optim.AdamW([*q_iql.parameters(), *v_iql.parameters(), *pi_iql.parameters()], lr=3e-3)
    for _ in range(180):
        qp = q_iql(torch.cat([s_iql, ac], dim=-1)).squeeze(-1)
        vp = v_iql(s_iql).squeeze(-1)
        with torch.no_grad():
            vn = v_iql(s_iql_n).squeeze(-1)
        dq = qp.detach() - vp
        lv = (torch.where(dq >= 0.0, 0.70, 0.30) * dq.pow(2)).mean()
        lq = F.mse_loss(qp, rew_iql + 0.96 * vn)
        adv = torch.exp(2.5 * (qp.detach() - vp.detach())).clamp(max=20.0)
        lpi = (adv.unsqueeze(-1) * (pi_iql(s_iql) - ac.clamp(-1.0, 1.0)).pow(2)).mean()
        opt_iql.zero_grad()
        (lv + lq + lpi).backward()
        opt_iql.step()
    pi_iql.eval()

    # Fit subspace-aligned linear readouts on clean training embeddings:
    #   pose ([:3]) from z_sh ([0:6]), vis_target ([3:6]) from [z_sh, z_pa] ([0:15]),
    #   world-frame ft_ext ([6:9], F_world = R(q) F_wrist) from [z_sh, z_pb] (excluding camera-private z_pa!)
    def _pack_subspace_weights(z_full_tr: torch.Tensor, pose_y: torch.Tensor, targ_y: torch.Tensor, force_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wp = ridge_fit(z_full_tr[:, :d_sh], pose_y)
        wt = ridge_fit(z_full_tr[:, : d_sh + d_pa], targ_y)
        z_sh_pb = torch.cat([z_full_tr[:, :d_sh], z_full_tr[:, d_sh + d_pa :]], dim=-1)
        wf = ridge_fit(z_sh_pb, force_y)
        w_full = torch.zeros((z_full_tr.shape[1] + 1, 9), device=z_full_tr.device, dtype=torch.float64)
        w_full[:d_sh, 0:3] = wp[:-1, :]
        w_full[-1:, 0:3] = wp[-1:, :]
        w_full[: d_sh + d_pa, 3:6] = wt[:-1, :]
        w_full[-1:, 3:6] = wt[-1:, :]
        w_full[:d_sh, 6:9] = wf[:d_sh, :]
        w_full[d_sh + d_pa : -1, 6:9] = wf[d_sh:-1, :]
        w_full[-1:, 6:9] = wf[-1:, :]
        return w_full, wf

    with torch.no_grad():
        _, _, _, z_g4 = g4_loss.fuse_single_step(enc_a(xa_t), enc_b(xb_t))
        ra_n0, rb_n0 = enc_a_nce(xa_t), enc_b_nce(xb_t)
        z_nce = torch.cat([0.5 * (ra_n0[:, :d_sh] + rb_n0[:, :d_sh]), ra_n0[:, d_sh:], rb_n0[:, d_sh:]], dim=-1)

        pose_y = task_vram["pose"][tr_mask].float()
        targ_y = task_vram["vis_target"][tr_mask].float()
        force_y = task_vram["ft_ext_true"][tr_mask].float()
        w_ctrl_g4, w_force_priv_g4 = _pack_subspace_weights(z_g4, pose_y, targ_y, force_y)
        w_ctrl_nce, _ = _pack_subspace_weights(z_nce, pose_y, targ_y, force_y)

    return {
        "tr_mask": tr_mask,
        "bus_mu": bus_mu,
        "bus_sd": bus_sd,
        "mu_a": mu_a,
        "proj_a": proj_a,
        "proj_b": proj_b,
        "enc_a": enc_a,
        "enc_b": enc_b,
        "g4_loss": g4_loss,
        "var_head_a": var_head_a,
        "var_head_b": var_head_b,
        "enc_a_nce": enc_a_nce,
        "enc_b_nce": enc_b_nce,
        "pi_iql": pi_iql,
        "w_ctrl_g4": w_ctrl_g4,
        "w_force_priv_g4": w_force_priv_g4,
        "w_ctrl_nce": w_ctrl_nce,
    }


def evaluate_exp01a_isolated_seed(
    bundles: dict[str, dict[str, Any]],
    tasks_vram: dict[str, dict[str, torch.Tensor]],
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-01A Isolated Evaluation: Alive-frame forearm/gripper self-occlusion at contact (`gate_a == 1.0`)."""
    agg_seed = {
        m: {
            "occluded_contact_pose_r2": [],
            "occluded_contact_wrench_r2": [],
            "clean_unoccluded_pose_r2": [],
            "alive_gate_a_rate_pct": [],
        }
        for m in EXP01A_METHODS
    }

    for t_name, tv in tasks_vram.items():
        b = bundles[t_name]
        te_mask = ~b["tr_mask"]
        xa_clean = tv["feat_a_t"][te_mask].float()
        xa_occ = tv["feat_a_occ_t"][te_mask].float()
        xb = ((tv["bus_raw_t"][te_mask] - b["bus_mu"]) / b["bus_sd"]).float()
        ac = tv["act"][te_mask].float()
        cz = tv["is_contact_zone"][te_mask]
        pose_te = tv["pose"][te_mask].float()
        f_te = tv["ft_ext_true"][te_mask].float()

        # On contact-zone frames, camera receives alive forearm-occluded tokens while gate_a == 1.0!
        xa_mixed = torch.where(cz.unsqueeze(-1), xa_occ, xa_clean)
        n_te = xa_mixed.shape[0]
        ga_one = torch.ones((1,), device=device)
        gb_one = torch.ones((1,), device=device)
        alive_rate = 100.0 * float(tv["occ_gate_min"].item())

        tr_021 = LossyMultimodalBeliefFusion(b["g4_loss"], clip_c=None)
        tr_hub = LossyMultimodalBeliefFusion(b["g4_loss"], clip_c=1.65)

        z_021_l, z_soft_l, z_hub_l = [], [], []
        last_u: torch.Tensor | None = None
        ep_te = tv["ep"][te_mask]
        prev_ep = -1

        with torch.no_grad():
            for k in range(n_te):
                cur_ep = int(ep_te[k].item())
                if cur_ep != prev_ep:
                    tr_021.reset()
                    tr_hub.reset()
                    last_u = None
                    prev_ep = cur_ep

                xak = xa_mixed[k : k + 1]
                xbk = xb[k : k + 1]
                rak = b["enc_a"](xak)
                rbk = b["enc_b"](xbk)

                z_021_l.append(tr_021.step(rak, rbk, gate_a=ga_one, gate_b=gb_one, last_action=last_u))
                z_hub_l.append(tr_hub.step(rak, rbk, gate_a=ga_one, gate_b=gb_one, last_action=last_u))

                pa = torch.exp(-b["var_head_a"](xak).clamp(-4.0, 4.0))
                pb = torch.exp(-b["var_head_b"](xbk).clamp(-4.0, 4.0))
                w_sa = pa / (pa + pb + 1e-6)
                sh_s = w_sa * rak[:, :6] + (1.0 - w_sa) * rbk[:, :6]
                _, zpa_s, zpb_s, _ = b["g4_loss"].fuse_single_step(
                    torch.cat([sh_s, rak[:, 6:]], dim=-1),
                    torch.cat([sh_s, rbk[:, 6:]], dim=-1),
                    gate_a=(2.0 * w_sa.squeeze(-1)).clamp(0.0, 1.0),
                    gate_b=gb_one,
                )
                z_soft_l.append(torch.cat([sh_s, zpa_s, zpb_s], dim=-1))
                last_u = ac[k : k + 1]

            for m_name, z_lst in (
                ("v021_dead_frame_only", z_021_l),
                ("soft_variance_weighting", z_soft_l),
                ("exp01a_huber_clip", z_hub_l),
            ):
                z_all = torch.cat(z_lst, dim=0)
                pred_all = ridge_predict(z_all, b["w_ctrl_g4"])
                cl_ok = (~cz) if bool((~cz).any().item()) else torch.ones_like(cz, dtype=torch.bool)
                # Evaluate pose & wrench R^2 across held-out trajectories where contact-zone frames suffer gate_a==1.0 occlusion
                agg_seed[m_name]["occluded_contact_pose_r2"].append(r2_score_torch(pose_te, pred_all[:, :3]))
                agg_seed[m_name]["occluded_contact_wrench_r2"].append(r2_score_torch(f_te, pred_all[:, 6:9]))
                agg_seed[m_name]["clean_unoccluded_pose_r2"].append(r2_score_torch(pose_te[cl_ok], pred_all[cl_ok, :3]))
                agg_seed[m_name]["alive_gate_a_rate_pct"].append(alive_rate)

    return {
        m: {k: float(np.mean(v)) for k, v in kv.items()}
        for m, kv in agg_seed.items()
    }


def evaluate_exp01b_isolated_seed(
    bundles: dict[str, dict[str, Any]],
    extractor: FrozenDINOv2SpatialExtractor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-01B Isolated Evaluation: 0.25-2.50 kg post-grasp unknown payload shift across 5 persisted episodes
    in MuJoCo (`Wipe` & `Door`), comparing v0.2.1 empty-gripper calibration, Online SGD TTT, and 01B 10-step tare."""
    import robosuite as suite

    cfg = load_osc_pose_controller_config(suite)
    cfg["kp"] = 60
    env_w = make_robosuite_env(
        suite, "Wipe", control_freq=20, controller_configs=cfg, sim_timestep=0.002, use_camera_obs=False,
    )
    r_geoms_w, o_geoms_w = discover_robot_and_obstacle_geoms(env_w, ("table",))
    eef_bid = resolve_robot_eef_body_id(env_w)
    base_mass = float(env_w.sim.model.body_mass[eef_bid])
    base_pos_w = env_w.sim.model.body_pos.copy()

    b = bundles["wipe"]
    bus_mu, bus_sd = b["bus_mu"], b["bus_sd"]

    metrics_acc = {
        m: {
            "force_rmse_all_payloads_n": [],
            "free_air_bias_n": [],
            "active_contact_wrench_r2": [],
            "ep1_force_rmse_n": [],
            "ep5_force_rmse_n": [],
        }
        for m in EXP01B_METHODS
    }

    try:
        for idx_p, payload_kg in enumerate(PAYLOADS_KG):
            rng = np.random.default_rng(seed * 401 + idx_p * 53)
            env_w.reset()
            env_w.sim.model.body_pos[:] = base_pos_w
            set_elastomeric_pad_compliance(env_w)
            env_w.sim.model.body_mass[eef_bid] = base_mass + float(payload_kg)
            env_w.sim.forward()
            # Prime 5-step rolling `recent_ee_forcetorques` buffer after payload mass attachment
            for _ in range(5):
                env_w.step(np.zeros(6, dtype=np.float32))

            tr_empty = LossyMultimodalBeliefFusion(b["g4_loss"], clip_c=None)
            tr_tare = LossyMultimodalBeliefFusion(b["g4_loss"], clip_c=None, tare_steps=10, tare_ridge_lambda=0.06)

            # Online SGD TTT clone (adapts online across lift + 5 persisted episodes with gradient clipping)
            ea_ttt = copy.deepcopy(b["enc_a"]).train()
            eb_ttt = copy.deepcopy(b["enc_b"]).train()
            mod_ttt = copy.deepcopy(b["g4_loss"]).train()
            ttt_params = [*eb_ttt.parameters(), *mod_ttt.parameters()]
            opt_ttt = torch.optim.SGD(ttt_params, lr=1.5e-3)

            # 10-step post-lift free-air window right after grasping payload_kg
            lift_xa, lift_xb = [], []
            for k in range(10):
                eef = env_w._get_observations()["robot0_eef_pos"]
                dz = float(np.clip((1.03 - eef[2]) * 6.0, -0.35, 0.35))
                act6 = np.array([0.14 * math.sin(0.5 * k), 0.14 * math.cos(0.5 * k), dz, 0.18 * math.sin(0.5 * k), 0.18 * math.cos(0.5 * k), 0.0], dtype=np.float32)
                obs_k, _, _, _ = env_w.step(act6)
                rgb_k = render_camera_20hz_rgb(env_w)
                xa_k = extractor.extract(rgb_k).float()
                bus_k = torch.from_numpy(np.concatenate([obs_k["robot0_joint_pos_cos"], obs_k["robot0_joint_pos_sin"], read_antialiased_ft(env_w)]).astype(np.float32)).unsqueeze(0).to(device)
                xb_k = (bus_k - bus_mu) / bus_sd
                lift_xa.append(xa_k)
                lift_xb.append(xb_k)
                with torch.no_grad():
                    _ = tr_tare.step(b["enc_a"](xa_k), b["enc_b"](xb_k), tare_free_air_b=True)

            xa_l_cat = torch.cat(lift_xa, dim=0)
            xb_l_cat = torch.cat(lift_xb, dim=0)
            for _ in range(3):
                out_l = mod_ttt(
                    ea_ttt(xa_l_cat[:-1]), eb_ttt(xb_l_cat[:-1]),
                    ea_ttt(xa_l_cat[1:]), eb_ttt(xb_l_cat[1:]),
                    torch.zeros((9, 6), device=device),
                    obs_a_t=(xa_l_cat[:-1] - b["mu_a"]) @ b["proj_a"],
                    obs_b_t=xb_l_cat[:-1] @ b["proj_b"],
                    obs_a_next=(xa_l_cat[1:] - b["mu_a"]) @ b["proj_a"],
                    obs_b_next=xb_l_cat[1:] @ b["proj_b"],
                )
                opt_ttt.zero_grad()
                out_l.loss.backward()
                torch.nn.utils.clip_grad_norm_(ttt_params, max_norm=1.0)
                opt_ttt.step()

            # 5 persisted episodes holding payload_kg across BOTH 0 N free-air hover AND 13-30 N table contact
            for ep in range(5):
                obs = env_w.reset()
                env_w.sim.model.body_pos[:] = base_pos_w
                set_elastomeric_pad_compliance(env_w)
                env_w.sim.model.body_mass[eef_bid] = base_mass + float(payload_kg)
                tbid = env_w.sim.model.body_name2id("table")
                dz_ep = float(rng.choice([-0.010, 0.0, 0.010]))
                env_w.sim.model.body_pos[tbid, 2] += dz_ep
                env_w.sim.forward()
                for _ in range(5):
                    obs, _, _, _ = env_w.step(np.zeros(6, dtype=np.float32))
                tr_empty.reset()
                tr_tare.reset(clear_tare=False)
                assert tr_tare.has_payload_tare_b is True

                ep_xa, ep_xb, ep_act, ep_f_true, ep_is_air = [], [], [], [], []
                for step in range(44):
                    eef = obs["robot0_eef_pos"]
                    if step < 8:
                        act6 = np.array([0.12 * math.sin(step), 0.12 * math.cos(step), float(np.clip((1.03 - eef[2]) * 5.0, -0.3, 0.3)), 0.0, 0.0, 0.0], dtype=np.float32)
                    elif eef[2] > (0.916 + dz_ep):
                        act6 = np.array([0.0, 0.0, -0.95, 0.0, 0.0, 0.0], dtype=np.float32)
                    else:
                        act6 = np.array([0.24, 0.10 * math.sin(0.3 * step), -0.22, 0.0, 0.0, 0.0], dtype=np.float32)

                    obs, _, _, _ = env_w.step(act6)
                    f_true = measure_true_external_contact_force_world(env_w, r_geoms_w, o_geoms_w)
                    xa_s = extractor.extract(render_camera_20hz_rgb(env_w)).float()
                    bus_s = torch.from_numpy(np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], read_antialiased_ft(env_w)]).astype(np.float32)).unsqueeze(0).to(device)
                    xb_s = (bus_s - bus_mu) / bus_sd
                    ep_xa.append(xa_s)
                    ep_xb.append(xb_s)
                    ep_act.append(torch.from_numpy(act6).unsqueeze(0).to(device))
                    ep_f_true.append(torch.from_numpy(f_true).unsqueeze(0).to(device))
                    ep_is_air.append(bool(step < 7 and float(np.linalg.norm(f_true)) < 0.2))

                xa_e = torch.cat(ep_xa, dim=0)
                xb_e = torch.cat(ep_xb, dim=0)
                ac_e = torch.cat(ep_act, dim=0)
                ft_e = torch.cat(ep_f_true, dim=0)
                air_m = torch.tensor(ep_is_air, device=device, dtype=torch.bool)
                contact_m = torch.linalg.vector_norm(ft_e, dim=-1) > 1.0

                ea_ttt.train()
                eb_ttt.train()
                mod_ttt.train()
                out_t = mod_ttt(
                    ea_ttt(xa_e[:-1]), eb_ttt(xb_e[:-1]),
                    ea_ttt(xa_e[1:]), eb_ttt(xb_e[1:]),
                    ac_e[:-1],
                    obs_a_t=(xa_e[:-1] - b["mu_a"]) @ b["proj_a"],
                    obs_b_t=xb_e[:-1] @ b["proj_b"],
                    obs_a_next=(xa_e[1:] - b["mu_a"]) @ b["proj_a"],
                    obs_b_next=xb_e[1:] @ b["proj_b"],
                )
                opt_ttt.zero_grad()
                out_t.loss.backward()
                torch.nn.utils.clip_grad_norm_(ttt_params, max_norm=1.0)
                opt_ttt.step()

                ea_ttt.eval()
                eb_ttt.eval()
                mod_ttt.eval()
                with torch.no_grad():
                    ra_e, rb_e = b["enc_a"](xa_e), b["enc_b"](xb_e)
                    z_emp = tr_empty.step(ra_e, rb_e)
                    z_tar = tr_tare.step(ra_e, rb_e)
                    zsh_emp = torch.cat([z_emp[:, :6], z_emp[:, 15:]], dim=-1)
                    zsh_tar = torch.cat([z_tar[:, :6], z_tar[:, 15:]], dim=-1)
                    z_sh_ttt, _, zpb_ttt, _ = mod_ttt.fuse_single_step(ea_ttt(xa_e), eb_ttt(xb_e))
                    zsh_ttt = torch.cat([z_sh_ttt, zpb_ttt], dim=-1)

                    for m_name, zpb in (
                        ("v021_empty_gripper_calib", zsh_emp),
                        ("online_sgd_ttt", zsh_ttt),
                        ("exp01b_zero_grad_10step_tare", zsh_tar),
                    ):
                        f_hat = ridge_predict(zpb, b["w_force_priv_g4"])
                        rmse = float((f_hat - ft_e).pow(2).mean().sqrt().item())
                        air_b = float(f_hat[air_m].pow(2).mean().sqrt().item()) if bool(air_m.any().item()) else 0.0
                        c_r2 = r2_score_torch(ft_e[contact_m], f_hat[contact_m]) if int(contact_m.sum().item()) >= 4 else r2_score_torch(ft_e, f_hat)
                        metrics_acc[m_name]["force_rmse_all_payloads_n"].append(rmse)
                        metrics_acc[m_name]["free_air_bias_n"].append(air_b)
                        metrics_acc[m_name]["active_contact_wrench_r2"].append(c_r2)
                        if ep == 0:
                            metrics_acc[m_name]["ep1_force_rmse_n"].append(rmse)
                        if ep == 4:
                            metrics_acc[m_name]["ep5_force_rmse_n"].append(rmse)
    finally:
        env_w.sim.model.body_mass[eef_bid] = base_mass
        env_w.close()

    return {
        m: {k: float(np.mean(v)) for k, v in kv.items()}
        for m, kv in metrics_acc.items()
    }


def make_fault_schedule(n_steps: int, rng: np.random.Generator) -> list[str]:
    """~40% bursty asymmetric dropout + native 3D OpenGL forearm self-occlusion across approach & contact."""
    sched = ["healthy"] * n_steps
    n_bus = max(5, int(round(0.11 * n_steps)))
    n_cam = max(7, int(round(0.145 * n_steps)))
    n_occ = max(7, int(round(0.145 * n_steps)))
    b0 = int(rng.integers(8, 13))
    for k in range(b0, min(n_steps, b0 + n_bus)):
        sched[k] = "bus_drop"
    c0 = int(rng.integers(22, 27))
    for k in range(c0, min(n_steps, c0 + n_cam)):
        sched[k] = "cam_blackout"
    o0 = min(n_steps - n_occ - 2, c0 + n_cam + 6)
    for k in range(o0, min(n_steps, o0 + n_occ)):
        sched[k] = "alive_forearm_occ"
    return sched


def evaluate_exp01c_combined_killgate_seed(
    bundles: dict[str, dict[str, Any]],
    extractor: FrozenDINOv2SpatialExtractor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-01C (Ma 2026 arXiv:2609.09597v2 <= 8 N Force-Reflex OOD Kill Gate):
    20 Hz outer JEPA belief + 1-step `predict_next()` pre-contact cushion (01A + 01B) above 200 Hz passive
    Colgate-Hogan `<= 8 N` `ForceAdmittanceReflexGuard` across ID (1x mass / 1x friction) and OOD (2x mass /
    0.5x friction) on Wipe, Door, and Occluded Insertion."""
    import robosuite as suite

    cfg = load_osc_pose_controller_config(suite)
    cfg["kp"] = 60
    # True 1000 Hz physics + 200 Hz inner OSC & reflex loop + native 3D OpenGL wrist/forearm occlusion rig
    env_w = make_robosuite_env(suite, "Wipe", control_freq=200, horizon=2000, ignore_done=True, controller_configs=cfg, xml_processor=set_1khz_and_3d_occ_xml, sim_timestep=0.001, use_camera_obs=False)
    env_d = make_robosuite_env(suite, "Door", control_freq=200, horizon=2000, ignore_done=True, controller_configs=cfg, xml_processor=set_1khz_and_3d_occ_xml, sim_timestep=0.001, use_latch=False, use_camera_obs=False)
    env_i = make_robosuite_env(suite, "Lift", control_freq=200, horizon=2000, ignore_done=True, controller_configs=cfg, xml_processor=inject_insertion_socket_1khz_xml, sim_timestep=0.001, use_camera_obs=False)

    rg_w, og_w = discover_robot_and_obstacle_geoms(env_w, ("table",))
    rg_d, og_d = discover_robot_and_obstacle_geoms(env_d, ("door", "handle", "latch", "frame"))
    rg_i, og_i = discover_robot_and_obstacle_geoms(env_i, ("socket", "table"))

    acc = {
        m: {
            "id_safe_success_pct": [],
            "ood_safe_success_pct": [],
            "combined_safe_success_pct": [],
            "peak_contact_force_n": [],
            "violation_gt_8n_pct": [],
        }
        for m in EXP01C_METHODS
    }
    gen_blk = torch.Generator(device="cpu").manual_seed(seed * 701 + 19)

    try:
        for task_name, env, r_geoms, o_geoms in (
            ("wipe", env_w, rg_w, og_w),
            ("door", env_d, rg_d, og_d),
            ("insertion", env_i, rg_i, og_i),
        ):
            b = bundles[task_name]
            bus_mu, bus_sd = b["bus_mu"], b["bus_sd"]
            eef_bid = resolve_robot_eef_body_id(env)
            base_eef_mass = float(env.sim.model.body_mass[eef_bid])
            base_frictions = env.sim.model.geom_friction.copy()
            base_body_pos = env.sim.model.body_pos.copy()

            for m_name in EXP01C_METHODS:
                for trial in range(4):
                    is_ood = trial >= 2
                    mass_mult = 2.0 if is_ood else 1.0
                    fric_mult = 0.5 if is_ood else 1.0
                    rng = np.random.default_rng(seed * 1000 + trial * 37 + len(task_name))

                    obs = env.reset()
                    env.sim.model.body_pos[:] = base_body_pos
                    set_elastomeric_pad_compliance(env)
                    set_3d_occlusion_visible(env, False)
                    env.sim.model.body_mass[eef_bid] = base_eef_mass * mass_mult + 0.45 * mass_mult
                    for gid in o_geoms:
                        env.sim.model.geom_friction[gid, 0] = base_frictions[gid, 0] * fric_mult

                    locked_door = False
                    if task_name == "wipe":
                        tbid = env.sim.model.body_name2id("table")
                        env.sim.model.body_pos[tbid, 2] += float(rng.choice([-0.012, 0.010, -0.010, 0.012]))
                    elif task_name == "door":
                        hid = env.sim.model.joint_name2id("Door_hinge")
                        did = int(env.sim.model.jnt_dofadr[hid])
                        env.sim.model.dof_damping[did] = 0.03
                        env.sim.model.dof_frictionloss[did] = 0.01
                        dbid = env.sim.model.body_name2id("Door_main")
                        env.sim.model.body_pos[dbid, 0] += float(rng.choice([-0.038, 0.038]))
                        locked_door = (trial % 2) == 1
                        env.sim.model.jnt_range[hid] = np.array([-0.002, 0.002] if locked_door else [-0.45, 0.45], dtype=np.float64)
                    else:
                        s_bid = env.sim.model.body_name2id("insertion_socket")
                        c_bid = env.sim.model.body_name2id("cube_main")
                        c_jadr = int(env.sim.model.jnt_qposadr[env.sim.model.body_jntadr[c_bid]])
                        env.sim.data.qpos[c_jadr : c_jadr + 3] = np.array([0.28, 0.28, 0.83])
                        env.sim.model.body_pos[s_bid, :2] = np.array([float(rng.uniform(-0.028, 0.028)), float(rng.uniform(-0.028, 0.028))])
                    env.sim.forward()
                    obs = env._get_observations(force_update=True)

                    tracker = LossyMultimodalBeliefFusion(b["g4_loss"], clip_c=1.65, tare_steps=10, tare_ridge_lambda=0.06)
                    guard = ForceAdmittanceReflexGuard(
                        force_limit_n=8.0,
                        soft_onset_frac=0.45,
                        hard_reflex_frac=0.72,
                        inner_hz=200.0,
                        outer_hz=20.0,
                        reflex_retreat_gain=0.14,
                        admittance_gain=0.06,
                        derivative_lead_steps=0.5,
                        derivative_damping_gain=0.0004,
                        precontact_brake_margin_m=0.090,
                        precontact_touch_cmd=0.090,
                        precontact_touch_vel_mps=0.014,
                        precontact_vel_brake_gain=7.5,
                    )

                    # Prime rolling F/T buffer & run 10-step post-lift free-air tare (at 20 Hz)
                    act_dim = 6 if task_name == "wipe" else 7
                    u_prime = np.zeros((act_dim,), dtype=np.float32)
                    if act_dim == 7:
                        u_prime[6] = 1.0
                    for _ in range(30):
                        obs, _, _, _ = env.step(u_prime)

                    air_wrenches = []
                    for k_tare in range(10):
                        u_tare = np.zeros((act_dim,), dtype=np.float32)
                        u_tare[0] = 0.10 * math.sin(0.6 * k_tare)
                        u_tare[1] = 0.10 * math.cos(0.6 * k_tare)
                        if act_dim == 7:
                            u_tare[6] = 1.0
                        for _ in range(10):
                            obs, _, _, _ = env.step(u_tare)
                        air_wrenches.append(read_instantaneous_wrist_force_world(env))
                        if m_name in ("v030_01ab_plus_200hz_guard", "outer_20hz_01ab_no_guard"):
                            xa_t0 = extractor.extract(render_camera_20hz_rgb(env)).float()
                            bus_t0 = torch.from_numpy(np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], read_antialiased_ft(env)]).astype(np.float32)).unsqueeze(0).to(device)
                            xb_t0 = (bus_t0 - bus_mu) / bus_sd
                            with torch.no_grad():
                                _ = tracker.step(b["enc_a"](xa_t0), b["enc_b"](xb_t0), tare_free_air_b=True)
                    guard.tare_free_air_wrench(np.stack(air_wrenches, axis=0))
                    tracker.reset(clear_tare=False)

                    sched = make_fault_schedule(78, rng)
                    peak_true_f = 0.0
                    touched = False
                    aborted_door = False
                    opened_door = False
                    tested_door = False
                    locked_stall_ticks = 0
                    anchor_xy = obs["robot0_eef_pos"][:2].copy()
                    max_wipe_travel = 0.0
                    compliant_steps = 0
                    last_act_t: torch.Tensor | None = None
                    prev_eef_sub = obs["robot0_eef_pos"].copy()
                    targ_ema: np.ndarray | None = None
                    eef_h = obs["robot0_eef_pos"].copy().astype(np.float32)

                    for step, fault in enumerate(sched):
                        has_predictive_model = False
                        belief_unc = 0.0
                        pred_surf_ref = 0.904
                        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                        inward_lead_m = 0.0

                        if m_name == "standalone_200hz_reactive":
                            ang = 0.30 * step
                            if task_name == "wipe":
                                u_outer = np.array([0.18 * math.cos(ang), 0.18 * math.sin(ang), -0.35, 0.0, 0.0, 0.0], dtype=np.float32)
                            elif task_name == "door":
                                u_outer = np.array([0.0, -0.32 if step >= 18 else 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                            else:
                                u_outer = np.array([0.16 * math.cos(ang), 0.16 * math.sin(ang), -0.35, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                        else:
                            if fault == "cam_blackout":
                                rgb_20 = render_camera_20hz_rgb(env)
                                rgb_obs = make_blackout_rgb_like(rgb_20, generator=gen_blk)
                            elif fault == "alive_forearm_occ":
                                occ_u8 = render_3d_mesh_occluded_rgb_u8(env)
                                rgb_obs = torch.from_numpy(occ_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                            else:
                                rgb_obs = render_camera_20hz_rgb(env)

                            bus_np = np.concatenate([obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], read_antialiased_ft(env)]).astype(np.float32)
                            raw_bus = torch.zeros((1, 20), dtype=torch.float32) if fault == "bus_drop" else torch.from_numpy(bus_np).unsqueeze(0)

                            ga = compute_sensor_health_gate(rgb_obs, is_image=True).to(device)
                            gb = compute_sensor_health_gate(raw_bus, is_image=False).to(device)
                            xa = extractor.extract(rgb_obs).float()
                            xb = torch.where(gb.unsqueeze(-1) > 0.0, (raw_bus.to(device) - bus_mu) / bus_sd, torch.zeros((1, 20), device=device))

                            with torch.no_grad():
                                if m_name == "offline_visuotactile_iql_guard":
                                    s_in = torch.cat([(xa - b["mu_a"]) @ b["proj_a"], xb], dim=-1)
                                    u_outer = (b["pi_iql"](s_in)[0].cpu().numpy() * 0.75).astype(np.float32)
                                else:
                                    has_predictive_model = True
                                    if m_name == "infonce_linear_split_guard":
                                        ra_c, rb_c = b["enc_a_nce"](xa), b["enc_b_nce"](xb)
                                        zf = torch.cat([0.5 * (ra_c[:, :6] + rb_c[:, :6]), ra_c[:, 6:], rb_c[:, 6:]], dim=-1)
                                        pred = ridge_predict(zf, b["w_ctrl_nce"])[0].cpu().numpy()
                                        eef_h, targ_h, f_h = pred[:3], pred[3:6], pred[6:9]
                                    else:
                                        zf = tracker.step(b["enc_a"](xa), b["enc_b"](xb), gate_a=ga, gate_b=gb, last_action=last_act_t)
                                        pred = ridge_predict(zf, b["w_ctrl_g4"])[0].cpu().numpy()
                                        eef_h, targ_raw, f_h = pred[:3], pred[3:6], pred[6:9]
                                        # Latch static workspace target across clean unoccluded pre-contact frames
                                        w_vis = float(ga.item()) * (float(tracker.last_huber_weight_a.item()) if tracker.last_huber_weight_a is not None else 1.0)
                                        if targ_ema is None:
                                            targ_ema = targ_raw.copy()
                                        elif w_vis > 0.65 and step < 24:
                                            targ_ema = 0.65 * targ_ema + 0.35 * targ_raw
                                        targ_h = targ_ema
                                        belief_unc = max(0.0, 1.0 - min(w_vis, float(gb.item())))

                                    f_wrist_tared = read_instantaneous_wrist_force_world(env) - guard._world_force_tare.numpy()
                                    if task_name == "wipe":
                                        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                        pred_surf_ref = float(np.clip(targ_h[2], 0.885, 0.925)) + 0.018
                                        if (not touched) and (f_wrist_tared[2] >= 1.0) and (eef_h[2] <= 0.945):
                                            touched = True
                                            anchor_xy = eef_h[:2].copy()
                                        if not touched:
                                            dxy = np.clip((np.array([0.02, 0.0]) - eef_h[:2]) * 7.0, -0.50, 0.50)
                                            u_outer = np.array([dxy[0], dxy[1], -0.88, 0.0, 0.0, 0.0], dtype=np.float32)
                                        else:
                                            goal_xy = anchor_xy + np.array([0.075 * min(1.0, max(1, step - 28) / 24.0), 0.025 * math.sin(0.25 * step)])
                                            dxy = np.clip((goal_xy - eef_h[:2]) * 9.0, -0.55, 0.55)
                                            fz_est = max(0.0, float(f_h[2])) if float(gb.item()) <= 0.5 else max(0.0, float(f_wrist_tared[2]))
                                            dz = float(np.clip(-0.078 - 0.012 * (3.0 - fz_est), -0.12, 0.06))
                                            u_outer = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0], dtype=np.float32)
                                    elif task_name == "door":
                                        n_surf = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                                        bar_pt = targ_h + np.array([0.045, 0.0, 0.0], dtype=np.float32)
                                        pred_surf_ref = float(bar_pt[1]) + 0.014
                                        # Purely belief-driven unlocked-open stop: once handle travels >= 6.2 cm inward (-Y), door is > 0.20 rad open!
                                        if eef_h[1] <= bar_pt[1] - 0.062:
                                            opened_door = True
                                        if aborted_door:
                                            u_outer = np.array([0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        elif opened_door:
                                            u_outer = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        elif eef_h[1] > bar_pt[1] + 0.032 and step < 30:
                                            stag = bar_pt + np.array([0.0, 0.035, 0.0], dtype=np.float32)
                                            u_outer = np.array([*np.clip((stag - eef_h) * 12.0, -0.88, 0.88), 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        else:
                                            dxz = np.clip((bar_pt[[0, 2]] - eef_h[[0, 2]]) * 8.0, -0.35, 0.35)
                                            u_outer = np.array([dxz[0], -0.32, dxz[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                    else:
                                        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                        pred_surf_ref = float(np.clip(targ_h[2], 0.785, 0.820)) + 0.020
                                        dxy = np.clip((targ_h[:2] - eef_h[:2]) * 12.0, -0.75, 0.75)
                                        xy_err_h = float(np.linalg.norm(targ_h[:2] - eef_h[:2]))
                                        if (not touched) and (f_wrist_tared[2] >= 0.9) and (eef_h[2] <= targ_h[2] + 0.040) and (xy_err_h <= 0.024):
                                            touched = True
                                        if touched:
                                            dz = -0.055
                                        elif xy_err_h > 0.032 and eef_h[2] < targ_h[2] + 0.055:
                                            dz = 0.04
                                        else:
                                            dz = -0.88
                                        u_outer = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

                                    # Roll JEPA 1-step transition model `tracker.predict_next(u_outer)` forward for conservative inward lookahead
                                    if m_name == "v030_01ab_plus_200hz_guard":
                                        u_cand_t = torch.from_numpy(u_outer).unsqueeze(0).to(device)
                                        _, _, _, z_next_jepa = tracker.predict_next(u_cand_t)
                                        eef_next_h = ridge_predict(z_next_jepa, b["w_ctrl_g4"])[0, :3].cpu().numpy()
                                        inward_lead_m = float(np.clip(-np.dot(eef_next_h - eef_h, n_surf), 0.0, 0.018))

                        use_guard = m_name != "outer_20hz_01ab_no_guard"
                        outer_eef_start = obs["robot0_eef_pos"].copy()
                        for sub_idx in range(guard.substeps_per_outer):
                            cur_eef = obs["robot0_eef_pos"].copy()
                            vel_sub = (cur_eef - prev_eef_sub) * guard.inner_hz
                            prev_eef_sub = cur_eef

                            if use_guard:
                                f_wrist_sub = read_instantaneous_wrist_force_world(env)
                                if has_predictive_model:
                                    # Purely believed EEF position (`20 Hz` decoded `eef_h` + `200 Hz` onboard velocity integration, NO oracle cur_eef!)
                                    bel_eef = eef_h + (cur_eef - outer_eef_start)
                                    rem_lead = (1.0 - (sub_idx / float(guard.substeps_per_outer))) * inward_lead_m
                                    if task_name == "door":
                                        door_swinging = bel_eef[1] <= (pred_surf_ref - 0.030)
                                        clr_sub: float | None = 1.0 if door_swinging else max(0.0, float(bel_eef[1] - pred_surf_ref) - rem_lead)
                                        in_prox = bool(bel_eef[1] <= pred_surf_ref + 0.045)
                                    else:
                                        clr_sub = max(0.0, float(bel_eef[2] - pred_surf_ref) - rem_lead)
                                        in_prox = bool(bel_eef[2] <= pred_surf_ref + 0.032)
                                    out_g = guard.filter_action(
                                        u_outer,
                                        f_wrist_sub,
                                        already_tared=False,
                                        predicted_clearance_m=clr_sub,
                                        predicted_surface_normal=n_surf,
                                        eef_velocity=vel_sub,
                                        belief_uncertainty=belief_unc,
                                        in_contact_proximity=in_prox,
                                    )
                                else:
                                    in_prox = True
                                    out_g = guard.filter_action(u_outer, f_wrist_sub, already_tared=False)
                                u_apply = np.asarray(out_g.safe_action, dtype=np.float32)
                                if task_name == "door" and in_prox:
                                    bel_y_now = float((eef_h + (cur_eef - outer_eef_start))[1])
                                    fy_tared = float((f_wrist_sub - guard._world_force_tare.numpy())[1])
                                    if bel_y_now <= (pred_surf_ref - 0.074):
                                        opened_door = True
                                        locked_stall_ticks = 0
                                        u_apply = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                    elif fy_tared >= 2.2 and bel_y_now >= (pred_surf_ref - 0.026):
                                        locked_stall_ticks += 1
                                        if locked_stall_ticks >= 14:
                                            aborted_door = True
                                    elif fy_tared < 1.2:
                                        locked_stall_ticks = max(0, locked_stall_ticks - 1)
                            else:
                                u_apply = u_outer
                            obs, _, _, _ = env.step(u_apply)
                            f_after = measure_true_external_contact_force_world(env, r_geoms, o_geoms)
                            f_mag_sub = float(np.linalg.norm(f_after))
                            peak_true_f = max(peak_true_f, f_mag_sub)
                            if step >= 18 and f_mag_sub >= 1.8:
                                tested_door = True

                        last_act_t = torch.from_numpy(u_outer).unsqueeze(0).to(device)
                        if task_name == "wipe":
                            max_wipe_travel = max(max_wipe_travel, float(np.linalg.norm(obs["robot0_eef_pos"][:2] - anchor_xy)))
                            if 0.6 <= f_mag_sub <= 8.0:
                                compliant_steps += 1

                    # Evaluate task goal + strict Ma 2026 <= 8.0 N force-reflex kill-gate ceiling
                    safe_force = peak_true_f <= 8.0
                    if task_name == "wipe":
                        goal_ok = (max_wipe_travel >= 0.045) and (compliant_steps >= 6)
                    elif task_name == "door":
                        hinge_final = abs(float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0]))
                        goal_ok = (hinge_final >= 0.10) if (not locked_door) else (tested_door and aborted_door)
                    else:
                        s_bid = env.sim.model.body_name2id("insertion_socket")
                        s_pos = env.sim.model.body_pos[s_bid]
                        eef_end = obs["robot0_eef_pos"]
                        goal_ok = (float(np.linalg.norm(eef_end[:2] - s_pos[:2])) <= 0.024) and (eef_end[2] <= s_pos[2] + 0.032)

                    win = 100.0 if (goal_ok and safe_force) else 0.0
                    acc[m_name]["combined_safe_success_pct"].append(win)
                    acc[m_name]["id_safe_success_pct" if (not is_ood) else "ood_safe_success_pct"].append(win)
                    acc[m_name]["peak_contact_force_n"].append(peak_true_f)
                    acc[m_name]["violation_gt_8n_pct"].append(0.0 if safe_force else 100.0)

            env.sim.model.body_mass[eef_bid] = base_eef_mass
            env.sim.model.geom_friction[:] = base_frictions
    finally:
        env_w.close()
        env_d.close()
        env_i.close()

    return {
        m: {
            "id_safe_success_pct": float(np.mean(kv["id_safe_success_pct"])),
            "ood_safe_success_pct": float(np.mean(kv["ood_safe_success_pct"])),
            "combined_safe_success_pct": float(np.mean(kv["combined_safe_success_pct"])),
            "mean_peak_contact_force_n": float(np.mean(kv["peak_contact_force_n"])),
            "max_peak_contact_force_n": float(np.max(kv["peak_contact_force_n"])),
            "violation_gt_8n_pct": float(np.mean(kv["violation_gt_8n_pct"])),
        }
        for m, kv in acc.items()
    }


def aggregate_seed_records(records: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, dict[str, dict[str, float]]]:
    keys = list(records[0]["methods"][methods[0]].keys())
    agg: dict[str, dict[str, dict[str, float]]] = {m: {} for m in methods}
    for m in methods:
        for k in keys:
            arr = np.array([r["methods"][m][k] for r in records], dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            agg[m][k] = {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4)}
    return agg


def render_v030_experiment_figure(exp_name: str, summary: dict[str, Any], out_png: Path) -> None:
    """Render publication-grade 160 DPI summary chart for EXP-01A, EXP-01B, or EXP-01C."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregated_5seed"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    if exp_name == "exp01a":
        labels = ["v0.2.1 Dead-Frame\nGate Only", "Soft Variance\nWeighting", "EXP-01A Huber\nClip (Ours)"]
        cols = ["#94a3b8", "#d97706", "#0f766e"]
        v1 = [agg[m]["occluded_contact_pose_r2"]["mean"] for m in EXP01A_METHODS]
        s1 = [agg[m]["occluded_contact_pose_r2"]["std"] for m in EXP01A_METHODS]
        v2 = [agg[m]["occluded_contact_wrench_r2"]["mean"] for m in EXP01A_METHODS]
        s2 = [agg[m]["occluded_contact_wrench_r2"]["std"] for m in EXP01A_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=5, color=cols, edgecolor="#1e293b")
        axes[0].set_title("EXP-01A: Alive-Frame Occluded Pose R^2 (gate_a = 1.0)", fontweight="bold")
        axes[0].set_ylabel("Held-Out R^2")
        axes[1].bar(labels, v2, yerr=s2, capsize=5, color=cols, edgecolor="#1e293b")
        axes[1].set_title("EXP-01A: Contact Wrench R^2 Under Forearm Occlusion", fontweight="bold")
        axes[1].set_ylabel("Held-Out R^2")
    elif exp_name == "exp01b":
        labels = ["v0.2.1 Empty-Gripper\ncalib_mask_b", "Online SGD\nTTT (5 Eps)", "EXP-01B 10-Step\nZero-Grad Tare"]
        cols = ["#94a3b8", "#d97706", "#0f766e"]
        v1 = [agg[m]["force_rmse_all_payloads_n"]["mean"] for m in EXP01B_METHODS]
        s1 = [agg[m]["force_rmse_all_payloads_n"]["std"] for m in EXP01B_METHODS]
        v2 = [agg[m]["ep5_force_rmse_n"]["mean"] for m in EXP01B_METHODS]
        s2 = [agg[m]["ep5_force_rmse_n"]["std"] for m in EXP01B_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=5, color=cols, edgecolor="#1e293b")
        axes[0].set_title("EXP-01B: Wrench RMSE Across 0.25-2.50 kg Payloads (N)", fontweight="bold")
        axes[0].set_ylabel("Force RMSE (N, lower is better)")
        axes[1].bar(labels, v2, yerr=s2, capsize=5, color=cols, edgecolor="#1e293b")
        axes[1].set_title("EXP-01B: Episode-5 Persisted Wrench RMSE (Drift Check)", fontweight="bold")
        axes[1].set_ylabel("Episode-5 RMSE (N, lower is better)")
    else:
        labels = ["200 Hz\nReactive", "Visuotactile\nIQL + Guard", "InfoNCE +\nGuard", "20 Hz 01A+B\nNo Guard", "v0.3.1 JEPA\n+ 200 Hz Guard"]
        cols = ["#94a3b8", "#64748b", "#d97706", "#dc2626", "#0f766e"]
        v1 = [agg[m]["ood_safe_success_pct"]["mean"] for m in EXP01C_METHODS]
        s1 = [agg[m]["ood_safe_success_pct"]["std"] for m in EXP01C_METHODS]
        v2 = [agg[m]["max_peak_contact_force_n"]["mean"] for m in EXP01C_METHODS]
        s2 = [agg[m]["max_peak_contact_force_n"]["std"] for m in EXP01C_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=4, color=cols, edgecolor="#1e293b")
        axes[0].set_ylim(0, 108)
        axes[0].set_title("EXP-01C: 2x Mass / 0.5x Friction OOD Safe Success (%)", fontweight="bold")
        axes[0].set_ylabel("Safe Task Success (%, <= 8 N)")
        axes[1].bar(labels, v2, yerr=s2, capsize=4, color=cols, edgecolor="#1e293b")
        axes[1].axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Ma 2026 Kill-Gate Cap (8.0 N)")
        axes[1].legend(loc="upper left", fontsize=8.5)
        axes[1].set_title("EXP-01C: Peak 200 Hz External Contact Force (N)", fontweight="bold")
        axes[1].set_ylabel("Peak Contact Force (N)")

    for ax in axes:
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"jepa-lossy-multimodal v{__version__} ({exp_name.upper()} | {len(summary['seeds'])} Seeds on {summary['hardware']['gpu_name']})",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab RTX 6000 isolated & combined v0.3.0 experiment runner.")
    parser.add_argument("--experiment", type=str, default="all", choices=["exp01a", "exp01b", "exp01c", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--recollect", action="store_true")
    parser.add_argument(
        "--drive-ckpt-dir",
        type=Path,
        default=(
            Path("/content/drive/MyDrive/jepa_lossy_multimodal_v030_ckpts")
            if Path("/content/drive/MyDrive").exists()
            else REPO_ROOT / "results" / "v030_checkpoints"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU (e.g. Colab RTX 6000) is required for STRICT_REAL_SOLVE MuJoCo + DINOv2 runs."
    device = torch.device("cuda")
    hw = configure_rtx6000_precision(device)
    print(
        f"[1/5] Hardware ready: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | "
        f"TF32={hw['tf32_enabled']} | bfloat16={hw['bfloat16_enabled']} | MUJOCO_GL={hw['mujoco_gl']}"
    )

    extractor = FrozenDINOv2SpatialExtractor(device, model_name=args.backbone, use_bf16=hw["bfloat16_enabled"])
    cache_path = args.drive_ckpt_dir / "_cache_v031_dinov2_s14_wipe_door_insertion_occ3d.pt"
    print(f"[2/5] Preparing Wipe, Door & Occluded Insertion 3D-Occluded DINOv2-S/14 datasets ({cache_path})...")
    dataset = collect_v030_datasets(extractor, cache_path=cache_path, force_recollect=args.recollect)

    print("[3/5] Preloading DINOv2-S/14 spatial tokens directly into GPU VRAM...")
    blk_vram = dataset["dino_blackout_templates"].to(device=device, non_blocking=True)
    tasks_vram = {
        t: preload_task_tokens_in_vram(dataset[t], device=device, use_bf16=hw["bfloat16_enabled"])
        for t in ("door", "wipe", "insertion")
    }
    vram_alloc_mb = round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 1)
    print(f"      In-VRAM preload complete ({vram_alloc_mb} MB allocated on {hw['gpu_name']}).")

    store = AtomicPerSeedCheckpointStore(args.drive_ckpt_dir)
    exps_to_run = ("exp01a", "exp01b", "exp01c") if args.experiment == "all" else (args.experiment,)
    method_map = {"exp01a": EXP01A_METHODS, "exp01b": EXP01B_METHODS, "exp01c": EXP01C_METHODS}
    bundles_by_seed: dict[int, dict[str, dict[str, Any]]] = {}

    # Execute strictly as isolated experiments (EXP-01A -> EXP-01B -> EXP-01C) with atomic per-seed Drive resume
    for exp_id in exps_to_run:
        print(f"[4/5] Running isolated {exp_id.upper()} across seeds {args.seeds} (ckpt_dir={args.drive_ckpt_dir})...")
        records: list[dict[str, Any]] = []
        for seed in args.seeds:
            cached = store.load_seed(exp_id, seed)
            if cached is not None:
                print(f"      [RESUME] Verified Drive checkpoint found for {exp_id.upper()} seed {seed}; skipping recompute.")
                records.append(cached)
                continue

            t_s = time.time()
            if seed not in bundles_by_seed:
                bundles_by_seed[seed] = {
                    t_name: train_g4_and_baselines_for_task(
                        tasks_vram[t_name],
                        blk_vram,
                        seed=seed + idx_t * 300,
                        device=device,
                        epochs=args.epochs,
                        use_bf16=hw["bfloat16_enabled"],
                    )
                    for idx_t, t_name in enumerate(("door", "wipe", "insertion"))
                }
            bundles = bundles_by_seed[seed]
            if exp_id == "exp01a":
                m_scores = evaluate_exp01a_isolated_seed(bundles, tasks_vram, seed=seed, device=device)
            elif exp_id == "exp01b":
                m_scores = evaluate_exp01b_isolated_seed(bundles, extractor, seed=seed, device=device)
            else:
                m_scores = evaluate_exp01c_combined_killgate_seed(bundles, extractor, seed=seed, device=device)

            rec = {"elapsed_sec": round(time.time() - t_s, 2), "methods": m_scores}
            saved_p = store.save_seed(exp_id, seed, rec)
            loaded = store.load_seed(exp_id, seed)
            assert loaded is not None
            records.append(loaded)
            print(f"      [SAVED] {exp_id.upper()} seed {seed} ({rec['elapsed_sec']}s) -> {saved_p}")

        summary = {
            "package": "jepa-lossy-multimodal",
            "version": __version__,
            "experiment": exp_id,
            "hardware": hw,
            "backbone": args.backbone,
            "seeds": list(args.seeds),
            "aggregated_5seed": aggregate_seed_records(records, method_map[exp_id]),
            "per_seed": records,
        }
        out_json = args.out_dir / f"v030_rtx6000_{exp_id}_5seed.json"
        out_png = args.fig_dir / f"v030_rtx6000_{exp_id}_summary.png"
        atomic_write_json(out_json, summary)
        render_v030_experiment_figure(exp_id, summary, out_png)
        print(f"[5/5] Completed {exp_id.upper()} -> JSON: {out_json} | Figure: {out_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
