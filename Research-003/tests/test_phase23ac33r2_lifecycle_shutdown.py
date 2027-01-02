"""AC.33R2 — Deterministic offline lifecycle & shutdown remediation tests.

Covers all 17 scenarios required by AC.33R2 without Isaac Sim, Modal, or GPU.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend


def _fake_franka() -> Any:
    return SimpleNamespace(
        joint_names=[f"panda_joint{i + 1}" for i in range(7)],
        data=SimpleNamespace(
            joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
            applied_torque=None,
            computed_torque=None,
        ),
        set_joint_position_target=lambda _t: None,
    )


def _make_backend(
    *,
    ctx: Any = None,
    app: Any = None,
    call_sim_ctx_stop: bool = False,
    shutdown_on_owner_thread: bool = False,
    shutdown_timeout_seconds: float = 0.25,
    on_start: Callable[[], None] | None = None,
    franka: Any = None,
) -> IsaacLabFrankaBackend:
    if ctx is None:
        ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: None)
    if app is None:
        app = SimpleNamespace(close=lambda: None)

    def _create(_spec: Any) -> Dict[str, Any]:
        if on_start is not None:
            on_start()
        return {
            "sim_app": app,
            "sim_ctx": ctx,
            "scene": None,
            "franka": franka if franka is not None else _fake_franka(),
        }

    return IsaacLabFrankaBackend(
        headless=True,
        call_sim_ctx_stop=call_sim_ctx_stop,
        shutdown_on_owner_thread=shutdown_on_owner_thread,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        runtime_hooks={"create_runtime": _create},
    )


def test_01_normal_shutdown_strategy_b_and_ownership_metadata() -> None:
    events: List[str] = []
    b = _make_backend(
        ctx=SimpleNamespace(stop=lambda: events.append("stop")),
        app=SimpleNamespace(close=lambda: events.append("close")),
    )
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is True
    assert sd["shutdown_timed_out"] is False
    assert sd["shutdown_mode"] == "GRACEFUL"
    assert sd["call_sim_ctx_stop"] is False
    assert sd["cross_thread_teardown"] is True  # default daemon thread
    assert sd["worker_alive"] is False
    assert sd["stop_duration_seconds"] is None
    assert sd["close_duration_seconds"] is not None
    assert sd["owner_thread_id"] == threading.get_ident()
    assert sd["shutdown_exec_thread_id"] != threading.get_ident()
    assert events == ["close"]


def test_02_stop_before_close_ordering_when_enabled() -> None:
    events: List[str] = []
    b = _make_backend(
        call_sim_ctx_stop=True,
        ctx=SimpleNamespace(stop=lambda: events.append("stop")),
        app=SimpleNamespace(close=lambda: events.append("close")),
    )
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is True
    assert events == ["stop", "close"]
    assert sd["stop_duration_seconds"] is not None
    assert sd["close_duration_seconds"] is not None


def test_03_repeated_shutdown_is_idempotent_and_sticky_on_failure() -> None:
    calls = {"close": 0}

    def _boom() -> None:
        calls["close"] += 1
        raise RuntimeError("close failed")

    b = _make_backend(app=SimpleNamespace(close=_boom))
    b.start()
    sd1 = b.shutdown()
    sd2 = b.shutdown()
    assert calls["close"] == 1
    assert sd1["shutdown_ok"] is False
    assert sd2["shutdown_ok"] is False
    assert sd2["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"
    assert sd2["already_shutdown"] is True
    assert sd2["shutdown_attempt"] == 2
    assert any("close failed" in e for e in sd2["errors"])


def test_04_concurrent_shutdown_attempts_never_falsely_report_ok() -> None:
    entered = threading.Event()
    release = threading.Event()
    calls = {"close": 0}

    def _slow_close() -> None:
        calls["close"] += 1
        entered.set()
        release.wait(timeout=2.0)

    b = _make_backend(app=SimpleNamespace(close=_slow_close), shutdown_timeout_seconds=1.0)
    b.start()
    results: Dict[str, Dict[str, Any]] = {}
    t1 = threading.Thread(target=lambda: results.__setitem__("t1", b.shutdown()))
    t1.start()
    assert entered.wait(timeout=1.0)
    results["t2"] = b.shutdown()
    release.set()
    t1.join(timeout=2.0)
    assert calls["close"] == 1
    assert results["t2"]["shutdown_ok"] is False
    assert results["t2"]["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"
    assert any("concurrent shutdown" in e for e in results["t2"]["errors"])
    assert results["t1"]["shutdown_ok"] is True


def test_05_worker_thread_termination_observed() -> None:
    b = _make_backend(app=SimpleNamespace(close=lambda: None))
    b.start()
    sd = b.shutdown()
    assert sd["worker_alive"] is False
    assert sd["shutdown_ok"] is True


def test_06_and_11_hanging_worker_times_out_and_stays_sticky_incomplete() -> None:
    entered = threading.Event()
    release = threading.Event()

    def _hang() -> None:
        entered.set()
        release.wait(timeout=3.0)

    b = _make_backend(app=SimpleNamespace(close=_hang), shutdown_timeout_seconds=0.05)
    b.start()
    sd1 = b.shutdown()
    try:
        assert entered.is_set()
        assert sd1["shutdown_ok"] is False
        assert sd1["shutdown_timed_out"] is True
        assert sd1["worker_alive"] is True
        assert sd1["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"
        assert sd1["close_duration_seconds"] is None
        sd2 = b.shutdown()
        assert sd2["shutdown_ok"] is False
        assert sd2["shutdown_timed_out"] is True
        assert sd2["already_shutdown"] is True
    finally:
        release.set()


def test_07_stop_exception_still_attempts_close() -> None:
    events: List[str] = []

    def _stop_boom() -> None:
        events.append("stop")
        raise RuntimeError("stop boom")

    b = _make_backend(
        call_sim_ctx_stop=True,
        ctx=SimpleNamespace(stop=_stop_boom),
        app=SimpleNamespace(close=lambda: events.append("close")),
    )
    b.start()
    sd = b.shutdown()
    assert events == ["stop", "close"]
    assert sd["shutdown_ok"] is False
    assert any("stop boom" in e for e in sd["errors"])


def test_08_close_exception_fails_closed() -> None:
    def _close_boom() -> None:
        raise RuntimeError("close boom")

    b = _make_backend(app=SimpleNamespace(close=_close_boom))
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is False
    assert sd["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"
    assert any("close boom" in e for e in sd["errors"])


def test_09_both_stop_and_close_failing_preserves_both_errors() -> None:
    def _stop_boom() -> None:
        raise RuntimeError("stop failure")

    def _close_boom() -> None:
        raise RuntimeError("close failure")

    b = _make_backend(
        call_sim_ctx_stop=True,
        ctx=SimpleNamespace(stop=_stop_boom),
        app=SimpleNamespace(close=_close_boom),
    )
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is False
    assert any("stop failure" in e for e in sd["errors"])
    assert any("close failure" in e for e in sd["errors"])
    assert len(sd["errors"]) == 2


def test_10_and_16_artifact_or_rpc_failure_distinct_from_shutdown_status() -> None:
    b = _make_backend(app=SimpleNamespace(close=lambda: None))
    b.start()
    artifact_error: str | None = None
    try:
        raise RuntimeError("simulated RPC transport / serialization failure")
    except RuntimeError as exc:
        artifact_error = str(exc)
    finally:
        sd = b.shutdown()
    assert artifact_error is not None
    assert "RPC transport" in artifact_error
    assert sd["shutdown_ok"] is True
    assert sd["shutdown_mode"] == "GRACEFUL"


def test_12_owner_thread_mode_rejects_cross_thread_shutdown_and_allows_owner() -> None:
    closed = {"count": 0}
    b = _make_backend(
        shutdown_on_owner_thread=True,
        app=SimpleNamespace(close=lambda: closed.__setitem__("count", closed["count"] + 1)),
    )
    b.start()
    cross_res: Dict[str, Any] = {}
    t = threading.Thread(target=lambda: cross_res.update(b.shutdown()))
    t.start()
    t.join(timeout=2.0)
    assert cross_res["shutdown_ok"] is False
    assert cross_res["cross_thread_teardown"] is True
    assert any("ownership violation" in e for e in cross_res["errors"])
    assert closed["count"] == 0

    owner_res = b.shutdown()
    assert owner_res["shutdown_ok"] is True
    assert owner_res["cross_thread_teardown"] is False
    assert owner_res["shutdown_exec_thread_id"] == owner_res["owner_thread_id"]
    assert closed["count"] == 1


def test_13_shutdown_interruption_base_exception_recorded_fail_closed() -> None:
    def _interrupt() -> None:
        raise KeyboardInterrupt("simulated SIGINT")

    b = _make_backend(shutdown_on_owner_thread=True, app=SimpleNamespace(close=_interrupt))
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is False
    assert sd["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"
    assert any("KeyboardInterrupt" in e for e in sd["errors"])


def test_14_partial_initialization_cleans_up_and_preserves_original_error() -> None:
    bad_franka = SimpleNamespace(joint_names=["only_one_joint"], data=SimpleNamespace())
    closed = {"count": 0}
    b = _make_backend(
        franka=bad_franka,
        app=SimpleNamespace(close=lambda: closed.__setitem__("count", closed["count"] + 1)),
    )
    with pytest.raises(RuntimeError, match="Franka articulation requires"):
        b.start()
    assert closed["count"] == 1


def test_15_and_17_cleanup_after_simulation_failure_preserves_original_exception() -> None:
    events: List[str] = []
    b = _make_backend(
        app=SimpleNamespace(close=lambda: (events.append("close"), (_ for _ in ()).throw(RuntimeError("close secondary")))),
    )
    b.start()
    sd: Dict[str, Any] = {}
    with pytest.raises(ValueError, match="primary simulation error"):
        try:
            raise ValueError("primary simulation error")
        finally:
            sd = b.shutdown()
    assert events == ["close"]
    assert sd["shutdown_ok"] is False
    assert any("close secondary" in e for e in sd["errors"])
