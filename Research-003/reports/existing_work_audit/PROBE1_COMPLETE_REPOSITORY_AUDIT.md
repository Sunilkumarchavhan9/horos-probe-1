# PROBE-1 — Complete Repository Audit

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Audit Mode:** Strictly read-only (no source code edits, no GPU/Modal jobs, no gate changes).

## Top-Level Inventory
- **Root manuscripts (21):** `00-research-objective.md` – `20-peer-review-and-submission-dossier.md`, `HOROS_PROBE-1_Research_Paper.pdf` (26 pp., `sunil@horoslab.org`), `arxiv_submission/` (LaTeX + 7 figure PDF/PNG pairs + 4 archives).
- **`Research-002/`:** Earlier `15-D` state / `6-D` action contact/compliance program — holds the **only 33 trained `.pt` checkpoints** in the repo, **12 audited Phase 3.4/3.7.2 `.npz` archives** (`700` episodes, `22,993` transitions), `1,000` `stage3_production` `.npz` files, and the HCTT-256 backbone (`src/world_model_vnext/hctt.py`).
- **`Research-003/`:** Active Franka Panda 7-DoF Isaac Sim 5.1.0 / Isaac Lab v2.3.2 program:
  - `src/probe1_3d/` (33 modules): controllers (`v1`, `v2`, `v2_1`), `isaac_live_scene.py`, `modal_sim_infra.py`, analytical plants (`coupled_franka_plant.py`, `franka_rigid_body_dynamics.py`), and a **second** PyTorch world-model stack (`probe1_pytorch_world_model.py`, `probe1_training_pipeline.py`, `probe1_data_adapter.py`, `probe1_evaluation.py`).
  - `src/probe1_world_model/` (25 modules): `franka_hctt_world_model.py`, `baselines_and_eval.py`, `dataset_adapter.py`, `predict.py`, `training_preflight.py`, `phase21_episode_collector.py`, `phase23p_single_episode_collector.py`, `phase23ac8_qualification_spec.py`, `phase23ac14_runtime_preflight.py`, `phase23ac15_launch_gate.py`.
  - `scripts/modal_sim_app.py`, `docker/Dockerfile.isaaclab23`, `configs/phase23ac13_v21_telemetry_01.json`.
  - `tests/`: **`618 passed, 8 skipped`** (offline CPU suite verified as of AC.15).
  - `experiments/` (local untracked): `ep00`, `ep01`, `smoke_22/24/26`, plant calibration artifacts.

## Recent Phase Timeline (Git History)
- `cfdf4fb` — AC.11: owner-approval boundary audit (all 7 thresholds fail-closed).
- `ecba466` / `bb08e0d` — AC.12: real V2.1 telemetry (`probe1_p23p_single_episode_v1.1`, 500 Hz substep wall forces, continuous peg orientation, post-step altitude, production qualification call path).
- `94b1f4a` / `60c1cf3` — AC.13: 200-step diagnostic config `phase23ac13_v21_telemetry_01.json`, impulse vs peak-force naming fix.
- `bbbf91f` / `931deb5` — AC.14: fail-closed offline runtime preflight (`10–11 PASS`, `0 FAIL`, `4–5 NOT_VERIFIED`).
- `d897ec8` — AC.15: strict launch authorization gate.
- `3536284` — AC.16: identified repo-documented pinned image `im-wL9XuJayzChwRHFFcTmd43` and `~/.modal.toml`.
- `20be7ab` — AC.17: installed Modal SDK `1.7.1` in isolated `%USERPROFILE%\.venvs\horos-modal`, verified workspace `sunilkumarchavhan9`, confirmed `horos-ngc-credentials` missing, `hydrate()` unsupported.
- `4532c12` — AC.18: `modal image logs` / `names list` empty (`NOT_VERIFIED`); proved `HOROS_USE_NGC_RUNTIME_SECRET` defaults to unset (`secrets: []`).
