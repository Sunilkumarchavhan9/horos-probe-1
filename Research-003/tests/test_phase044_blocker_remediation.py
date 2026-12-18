"""Phase 0.4.4 Blocker Remediation Regression Tests (B-02 through B-07).

Verifies software fixes, controller limits, DLS IK singularity rejection,
body-index resolution, rigid peg-to-hand transform math, live PhysX query
fail-closed behavior, single-process backend lifecycle, and Modal EULA preflight
gates. Mocked tests do NOT constitute live Isaac Sim physical evidence.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
    NOMINAL_HOLE_CENTER_XY,
    compute_dls_ik_step,
)
from probe1_3d.isaac_live_scene import (
    PegHandAttachmentSpec,
    compute_expected_peg_pose_from_hand,
    verify_peg_hand_attachment,
)
from probe1_3d.trajectory_collector import (
    EpisodeCollectionSpec,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
    extract_live_physx_effective_config,
    resolve_body_index,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal_sim_app  # noqa: E402


class _LifecycleMockBackend:
    def __init__(self, *, fail_on_ep: int = -1) -> None:
        self.start_count = 0
        self.close_count = 0
        self.run_count = 0
        self.fail_on_ep = fail_on_ep

    def start(self) -> None:
        self.start_count += 1

    def close(self) -> None:
        self.close_count += 1

    def run_episode(self, ep_spec: EpisodeCollectionSpec, scene_spec: Any) -> Dict[str, Any]:
        if self.run_count == self.fail_on_ep:
            raise RuntimeError("Simulated episode crash")
        self.run_count += 1
        dt = 1.0 / float(ep_spec.control_hz)
        steps = []
        for idx in range(10):
            steps.append(
                {
                    "timestep": idx,
                    "timestamp_s": float((idx + 1) * dt),
                    "joint_positions_rad": FRANKA_HOME_Q_RAD.copy(),
                    "joint_velocities_rad_s": np.zeros((7,), dtype=np.float32),
                    "ee_pos_m": np.array([0.50, 0.0, 0.25], dtype=np.float32),
                    "ee_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "ee_vel_m_s": np.zeros((3,), dtype=np.float32),
                    "obj_pos_m": np.array([0.50, 0.0, 0.12], dtype=np.float32),
                    "obj_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "obj_lin_vel_m_s": np.zeros((3,), dtype=np.float32),
                    "obj_ang_vel_rad_s": np.zeros((3,), dtype=np.float32),
                    "action_type": "joint_pos_target_rad",
                    "action_values": FRANKA_HOME_Q_RAD.copy(),
                    "task_stage": "approach",
                    "operational_mode": 0,
                    "contact_net_force_n": None,
                    "sensor_availability": {
                        "joint_efforts_nm": "UNAVAILABLE",
                        "contact_net_force_n": "UNAVAILABLE",
                        "wrench_6d": "NOT_IMPLEMENTED",
                        "tactile_forces": "NOT_IMPLEMENTED",
                        "rgb": "UNAVAILABLE",
                        "depth": "UNAVAILABLE",
                    },
                }
            )
        ctx = ep_spec.physical_context
        return {
            "simulation_version": "mocked_lifecycle_test",
            "effective_config": {
                "object_mass_kg": ctx.object_mass_kg,
                "static_friction": ctx.static_friction,
                "dynamic_friction": ctx.dynamic_friction,
                "peg_radius_m": ctx.peg_radius_m,
                "peg_length_m": ctx.peg_length_m,
                "hole_radius_m": ctx.hole_radius_m,
                "initial_alignment_offset_m": ctx.initial_alignment_offset_m,
            },
            "steps": steps,
            "success": False,
            "termination_reason": "horizon_reached_no_insertion",
        }


def test_b02_single_process_lifecycle_and_safe_cleanup(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot")[:3]
    backend = _LifecycleMockBackend()
    res = collect_franka_peginhole_trajectories(
        specs,
        output_dir=tmp_path / "ok",
        execute_live=True,
        nvidia_eula_accepted=True,
        sim_backend=backend,
    )
    assert len(res["episodes"]) == 3
    assert backend.start_count == 1
    assert backend.close_count == 1
    assert backend.run_count == 3

    failing = _LifecycleMockBackend(fail_on_ep=1)
    with pytest.raises(RuntimeError, match="Simulated episode crash"):
        collect_franka_peginhole_trajectories(
            specs,
            output_dir=tmp_path / "fail",
            execute_live=True,
            nvidia_eula_accepted=True,
            sim_backend=failing,
        )
    assert failing.start_count == 1
    assert failing.close_count == 1


def test_b03_peg_hand_rigid_attachment_transform_and_drift_detection() -> None:
    att = PegHandAttachmentSpec(offset_pos_m=(0.0, 0.0, 0.1334))
    hand_pos = np.array([0.50, 0.0, 0.30], dtype=np.float32)
    # 90 deg rotation around Z: [cos(pi/4), 0, 0, sin(pi/4)]
    hand_quat = np.array([0.70710677, 0.0, 0.0, 0.70710677], dtype=np.float32)
    peg_pos, peg_quat = compute_expected_peg_pose_from_hand(hand_pos, hand_quat, att)

    ok = verify_peg_hand_attachment(hand_pos, hand_quat, peg_pos, peg_quat, att)
    assert ok["attached"] is True
    assert ok["pos_err_m"] < 1e-5

    # Simulate peg dropping under gravity (decoupled) -> must fail verification
    fallen_peg = peg_pos + np.array([0.0, 0.0, -0.05], dtype=np.float32)
    bad = verify_peg_hand_attachment(hand_pos, hand_quat, fallen_peg, peg_quat, att)
    assert bad["attached"] is False
    assert bad["pos_err_m"] > 0.04


def test_b04_live_physx_effective_config_queries_sim_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing root_physx_view -> fail closed
    with pytest.raises(RuntimeError, match="root_physx_view"):
        extract_live_physx_effective_config(
            peg=SimpleNamespace(root_physx_view=None),
            hole_center_xy=NOMINAL_HOLE_CENTER_XY,
            stage=object(),
        )

    # Stub pxr.UsdGeom / pxr.UsdPhysics / pxr.UsdShade matching Isaac Lab v2.3.2
    pxr_mod = types.ModuleType("pxr")
    usd_mod = types.ModuleType("pxr.Usd")
    usd_geom = types.ModuleType("pxr.UsdGeom")
    usd_phys = types.ModuleType("pxr.UsdPhysics")
    usd_shade = types.ModuleType("pxr.UsdShade")

    class _Attr:
        def __init__(self, v: Any) -> None:
            self._v = v

        def Get(self) -> Any:
            return self._v

    class _Prim:
        def __init__(self, path: str, data: Dict[str, Any]) -> None:
            self._path = path
            self._data = data

        def IsValid(self) -> bool:
            return True

        def GetPath(self) -> str:
            return self._path

        def GetAttribute(self, name: str) -> Any:
            if name == "xformOp:scale" and "scale" in self._data:
                return _Attr(self._data["scale"])
            return None

    class _Cylinder:
        def __init__(self, prim: _Prim) -> None:
            self._prim = prim

        def GetRadiusAttr(self) -> _Attr:
            return _Attr(self._prim._data["radius"])

        def GetHeightAttr(self) -> _Attr:
            return _Attr(self._prim._data["height"])

    class _Cube:
        def __init__(self, prim: _Prim) -> None:
            self._prim = prim

        def GetSizeAttr(self) -> _Attr:
            return _Attr(self._prim._data["size"])

    class _Xformable:
        def __init__(self, prim: _Prim) -> None:
            self._prim = prim

        def ComputeLocalToWorldTransform(self, _tc: Any) -> Any:
            tx = self._prim._data["tx"]
            return SimpleNamespace(ExtractTranslation=lambda: (tx, 0.0, 0.0))

    class _MatAPI:
        def __init__(self, prim: _Prim) -> None:
            self._prim = prim

        def GetStaticFrictionAttr(self) -> _Attr:
            return _Attr(self._prim._data["static_mu"])

        def GetDynamicFrictionAttr(self) -> _Attr:
            return _Attr(self._prim._data["dynamic_mu"])

    class _MatBindingAPI:
        def __init__(self, prim: _Prim) -> None:
            self._prim = prim

        def GetDirectBinding(self, purpose: str = "") -> Any:
            mat_prim = self._prim._data.get("bound_mat") if purpose in ("physics", "") else None
            return SimpleNamespace(GetMaterial=lambda: SimpleNamespace(GetPrim=lambda: mat_prim) if mat_prim else None)

    usd_mod.TimeCode = SimpleNamespace(Default=lambda: 0)  # type: ignore[attr-defined]
    usd_geom.Cylinder = _Cylinder  # type: ignore[attr-defined]
    usd_geom.Cube = _Cube  # type: ignore[attr-defined]
    usd_geom.Xformable = _Xformable  # type: ignore[attr-defined]
    usd_phys.MaterialAPI = _MatAPI  # type: ignore[attr-defined]
    usd_shade.MaterialBindingAPI = _MatBindingAPI  # type: ignore[attr-defined]
    pxr_mod.Usd = usd_mod  # type: ignore[attr-defined]
    pxr_mod.UsdGeom = usd_geom  # type: ignore[attr-defined]
    pxr_mod.UsdPhysics = usd_phys  # type: ignore[attr-defined]
    pxr_mod.UsdShade = usd_shade  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pxr", pxr_mod)
    monkeypatch.setitem(sys.modules, "pxr.Usd", usd_mod)
    monkeypatch.setitem(sys.modules, "pxr.UsdGeom", usd_geom)
    monkeypatch.setitem(sys.modules, "pxr.UsdPhysics", usd_phys)
    monkeypatch.setitem(sys.modules, "pxr.UsdShade", usd_shade)

    mat_prim = _Prim("/World/envs/env_0/Peg/physicsMaterial", {"static_mu": 0.50, "dynamic_mu": 0.45})
    prims = {
        "/World/envs/env_0/Peg": _Prim(
            "/World/envs/env_0/Peg", {"radius": 0.010, "height": 0.060, "bound_mat": mat_prim}
        ),
        "/World/envs/env_0/HoleFixture/wall_pos_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_pos_x", {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.535225}
        ),
        "/World/envs/env_0/HoleFixture/wall_neg_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_neg_x", {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.464775}
        ),
    }
    stage = SimpleNamespace(GetPrimAtPath=lambda p: prims.get(p))
    peg = SimpleNamespace(
        root_physx_view=SimpleNamespace(get_masses=lambda: np.array([[0.350]], dtype=np.float32)),
        data=SimpleNamespace(root_pos_w=np.array([[0.504, 0.0, 0.120]], dtype=np.float32)),
    )
    eff = extract_live_physx_effective_config(peg=peg, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage)
    assert eff["object_mass_kg"] == pytest.approx(0.350)
    assert eff["static_friction"] == pytest.approx(0.50)
    assert eff["hole_radius_m"] == pytest.approx(0.01045, abs=1e-5)
    assert eff["initial_alignment_offset_m"][0] == pytest.approx(0.004, abs=1e-5)


@pytest.mark.parametrize(
    "job_kind",
    ["phase03g_qualification", "phase043_smoke_collection", "phase043_pilot_collection"],
)
def test_b05_modal_cli_blocks_missing_eula_timestamp_before_app_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], job_kind: str
) -> None:
    app_run_called = False

    class _FakeApp:
        def run(self) -> Any:
            nonlocal app_run_called
            app_run_called = True
            raise AssertionError("app.run() must never be entered when EULA record is invalid.")

    monkeypatch.setattr(modal_sim_app, "modal", object())
    monkeypatch.setattr(modal_sim_app, "app", _FakeApp(), raising=False)

    rc = modal_sim_app.main(
        [
            "--job-id",
            f"test-{job_kind}",
            "--job-kind",
            job_kind,
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "AUDIT_USER",
        ]
    )
    assert rc == 1
    assert app_run_called is False
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED"


def test_b06_resolve_body_index_selects_panda_hand_and_rejects_missing() -> None:
    art = SimpleNamespace(
        body_names=["panda_link0", "panda_hand", "panda_leftfinger", "panda_rightfinger"],
        find_bodies=lambda name: ([1] if name == "panda_hand" else [], [name] if name == "panda_hand" else []),
    )
    assert resolve_body_index(art, "panda_hand") == 1

    with pytest.raises(ValueError, match="Expected exactly 1 body"):
        resolve_body_index(art, "missing_ee_link")


def test_b07_safe_controller_limits_and_singularity_rejection() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(42)

    # Normal step produces finite bounded target inside Franka limits
    res = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=50,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.12], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=(0.50, 0.0, 0.035),
        contact_force_n=None,
        action_scale=0.015,
        dt_s=0.01,
    )
    assert res.rejected is False
    assert bool(np.all(res.q_target >= FRANKA_JOINT_LOWER_RAD))
    assert bool(np.all(res.q_target <= FRANKA_JOINT_UPPER_RAD))

    # Velocity / position clipping is explicitly recorded
    near_upper = FRANKA_JOINT_UPPER_RAD.copy()
    near_upper[3] = FRANKA_JOINT_UPPER_RAD[3]
    res_clip = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=50,
        q_curr=near_upper,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.12], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=(0.50, 0.0, 0.035),
        contact_force_n=None,
        action_scale=0.15,
        dt_s=0.001,
    )
    assert bool(np.all(res_clip.q_target <= FRANKA_JOINT_UPPER_RAD))

    # Singular Jacobian must be rejected explicitly (never silently clamped)
    singular_j = np.zeros((3, 7), dtype=np.float32)
    dq, sv, reason = compute_dls_ik_step(singular_j, np.array([0.0, 0.0, -0.01]))
    assert dq is None
    assert sv == 0.0
    assert reason is not None and "singular_jacobian" in reason

    with pytest.raises(ValueError, match="rejected"):
        ctrl.compute_action(
            step_idx=0,
            num_steps=50,
            q_curr=FRANKA_HOME_Q_RAD,
            peg_tip_pos_m=np.array([0.50, 0.0, 0.12], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
            hole_center_xyz=(0.50, 0.0, 0.035),
            contact_force_n=None,
            action_scale=0.015,
            jacobian=singular_j,
        )
