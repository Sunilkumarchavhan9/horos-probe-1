# P63.8 — Stage 4 Experiment Manifest Specification (Template Only)

**Status:** **`TEMPLATE_SPECIFICATION_ONLY`** (no experiment run created; `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`)

---

## 1. JSON Schema Template

```json
{
  "manifest_schema_version": "horos_stage4_experiment_manifest_v1.0",
  "experiment_identity": {
    "experiment_id": "<REQUIRED_STRING>",
    "track": "HCTT-256",
    "milestone": "<REQUIRED_STRING>"
  },
  "authorization_references": {
    "training_permitted_flag": 0,
    "execution_authorized_flag": 0,
    "human_signoff_decisions_required": ["D-01", "D-02", "D-03", "D-04"],
    "signoff_status": "PENDING_HUMAN_SIGN_OFF"
  },
  "dataset_and_split_provenance": {
    "training_dirs": ["<REQUIRED_PATHS>"],
    "split_manifest_path": "<REQUIRED_PATH>",
    "split_manifest_sha256": "<REQUIRED_SHA256>",
    "holdout_excluded": true
  },
  "model_configuration": {
    "architecture_id": "HOROS-WM-vNext-alpha",
    "config_ref": "LOCKED_HCTT_CONFIG"
  },
  "objective_and_loss_configuration": {
    "objective_profile": "<D-04_SIGNED_PROFILE>",
    "weights": {"sim_dynamics": 1.0, "mode_focal": 0.5, "sys_id": 0.25, "distill": "<0.10_OR_0.0>"}
  },
  "reproducibility_settings": {
    "training_seed": "<REQUIRED_INT>",
    "deterministic_cudnn": true
  },
  "evaluator_and_bootstrap": {
    "evaluator_class": "HCTTReadOnlyEvaluator",
    "bootstrap_replicates": 10000,
    "bootstrap_seed": 42,
    "quantile_method": "linear",
    "resampling_unit": "episode"
  },
  "metrics_and_acceptance_criteria": {
    "macro_f1_metric": "macro_f1_all_5",
    "acceptance_targets_ref": "<D-02_D-03_SIGNED_CONTRACT>"
  },
  "checkpoint_provenance": {
    "checkpoint_sha256": "<REQUIRED_SHA256>",
    "signed_eval_manifest_ref": "<REQUIRED_ED25519_MANIFEST_OR_NULL>"
  },
  "environment_and_dependencies": {
    "python_version": "<RECORDED_AT_RUN>",
    "torch_version": "<RECORDED_AT_RUN>",
    "numpy_version": "<RECORDED_AT_RUN>",
    "git_commit_sha": "<RECORDED_AT_RUN>"
  },
  "execution_and_artifact_provenance": {
    "report_digest_sha256": "<COMPUTED_POST_EVAL>",
    "created_utc": "<ISO8601_UTC>"
  }
}
```

## 2. Validation Rules
- All `<REQUIRED_*>` placeholders MUST be populated by an authorized Stage 4 runner before execution; placeholder strings are invalid at runtime.
- `authorization_references.training_permitted_flag == 1` and `D-01`..`D-04` sign-off are mandatory prerequisites before any training run.
