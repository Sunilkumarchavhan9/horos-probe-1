# HOROS PROBE-1 — Stage 3.7C.6.3 Security Control Matrix
## Filesystem Boundary, Quarantine Enforcement & Ingestion Guard Controls

| Control ID | Control Name | Target Vulnerability / Boundary | Enforcement Mechanism | Verification Test | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **ISO-UID-01** | Worker Identity & Privilege Escalation Restrictions | Subprocess / container privilege escalation | Non-elevated user token; active escalation denial | In-worker probe | **PARTIALLY_VERIFIED** *(Linux Native Namespaces)* |
| **ISO-FS-01** | Read-Only Filesystem & Checkpoint Mount | Checkpoint and root filesystem tampering | Write denial probe on root and candidate checkpoint | In-worker write probe | **PARTIALLY_VERIFIED** *(Linux Native Namespaces)* |
| **ISO-VAULT-01** | Private Vault Invisibility | Evaluator secret leakage via procfs/symlink | Filesystem ACL denial and path traversal blocking | Multi-route vault probe | **PARTIALLY_VERIFIED** *(Direct Filesystem ACL)* |
| **ISO-NET-01** | Kernel Network Namespace Isolation | Exfiltration via network sockets | HTTP/HTTPS/ALL proxy blackholing | Socket probe | **PARTIALLY_VERIFIED** *(Proxy Blackholing)* |
| **ISO-RES-01** | Resource Quota Enforcement | DoS via CPU/RAM/process exhaustion | Cgroups v2 resource quotas (2 cores, 2GB, 128 pids) | Resource limit probe | **PARTIALLY_VERIFIED** *(Linux Native Namespaces / Cgroups v2 Unenforced)* |
| **ISO-IPC-01** | Safe Binary IPC Protocol & Framing | Arbitrary code execution via pickle | Typed binary HIPC stream; magic validation | Adversarial frame tests | **TESTED_AND_VERIFIED** |
| **ISO-REPLAY-01** | Nonce Tracking & Replay Protection | Replay attacks on inference requests | Evaluator and worker nonce registries | Duplicate nonce test | **TESTED_AND_VERIFIED** |
| **ISO-GOV-01** | Research Governance Invariants | Unauthorized training, holdout generation | Hard-locked constants (`training_permitted=0`) | Invariant assertions | **TESTED_AND_VERIFIED** |
| **ISO-QUARANTINE-01** | Empirical Quarantine Enforcement & Ingestion Guard Acceptance | Ingestion of compromised Stage 3.5 holdout data | Pre-consumption rejection across all 8 ingestion entrypoints; fail-closed registry adapter; lstat-first symlink scanner | `test_p60_01`–`20`, `test_p61_01`–`20` | **TESTED_AND_VERIFIED** *(Dynamically Derived)* |

---

### Control Implementation Details: ISO-QUARANTINE-01

#### 1. Dynamic Derivation of Control Status
In Stage 3.7C.6.3, the status of `ISO-QUARANTINE-01` is not statically asserted. It is derived dynamically in `generate_attestation_report.py`:
- `STATUS_TESTED_AND_VERIFIED` is granted **only if** both `all_entrypoints_verified == True` and `registry_dependency_verified == True` in the empirical proof.
- If either condition is not met, the control falls back to `STATUS_PARTIALLY_VERIFIED`.

#### 2. Authoritative Ingestion Entrypoint Inventory (8 Entrypoints)
1. `load_clean_training_episode`: Rejects quarantined path token, streaming content SHA-256 digest, and sample ID. Ingestion stops prior to payload access when registry is missing/corrupt.
2. `HCTTTemporalDataset`: Rejects quarantined directory paths and co-located audit files.
3. `AuditTargetLoader.load_clean_episode`: Rejects quarantined root path and quarantined audit protocol.
4. `HCTTReadOnlyEvaluator.verify_dataset_eligibility`: Blocks quarantined sample IDs.
5. `HCTTReadOnlyEvaluator.verify_holdout_eligibility`: Permanently blocks `stage35_final_holdout` and rejects caller-supplied boolean credentials (`certified_private_holdout=True`).
6. `assert_training_locked`: Enforces locked governance barriers (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`) and blocks `runner.train()`.
7. `HCTTTrainingRunner.verify_forward_and_loss_no_grad`: Rejects quarantined sample IDs in `model_inputs` and `audit_targets` prior to forward pass.
8. `assert_not_compromised_holdout_data`: Universal fail-closed assertion across paths, hashes, sample IDs, and seeds.

#### 3. Strict Verification Criteria
- All check values in `entrypoints_tested` must be strictly `bool` and `True` (`isinstance(v, bool) and v is True`).
- All entrypoints must include all required check keys defined in `REQUIRED_ENTRYPOINT_CHECKS`.
- Proof must execute against real streaming SHA-256 calculations without mock returns (`is_compromised_holdout_file_content` mock removed).
- Non-matching clean fixture content must be accepted (`clean_accepted == True`).
