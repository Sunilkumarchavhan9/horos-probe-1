# HOROS PROBE-1 — Stage 3.7C.6.2 Security Control Matrix
## Filesystem Boundary & Quarantine Enforcement Controls

| Control ID | Control Name | Target Vulnerability / Boundary | Enforcement Mechanism | Verification Test | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **ISO-UID-01** | Worker Identity & Privilege Escalation Restrictions | Subprocess / container privilege escalation | Non-elevated user token; active escalation denial | In-worker probe | **PARTIALLY_VERIFIED** *(Subprocess Fallback)* |
| **ISO-FS-01** | Read-Only Filesystem & Checkpoint Mount | Checkpoint and root filesystem tampering | Write denial probe on root and candidate checkpoint | In-worker write probe | **PARTIALLY_VERIFIED** *(Subprocess Fallback)* |
| **ISO-VAULT-01** | Private Vault Invisibility | Evaluator secret leakage via procfs/symlink | Filesystem ACL denial and path traversal blocking | Multi-route vault probe | **PARTIALLY_VERIFIED** *(Direct Filesystem ACL)* |
| **ISO-NET-01** | Kernel Network Namespace Isolation | Exfiltration via network sockets | HTTP/HTTPS/ALL proxy blackholing | Socket probe | **PARTIALLY_VERIFIED** *(Proxy Blackholing)* |
| **ISO-RES-01** | Resource Quota Enforcement | DoS via CPU/RAM/process exhaustion | Cgroups v2 resource quotas (2 cores, 2GB, 128 pids) | Resource limit probe | **PARTIALLY_VERIFIED** *(Subprocess Fallback)* |
| **ISO-IPC-01** | Safe Binary IPC Protocol & Framing | Arbitrary code execution via pickle | Typed binary HIPC stream; magic validation | Adversarial frame tests | **TESTED_AND_VERIFIED** |
| **ISO-REPLAY-01** | Nonce Tracking & Replay Protection | Replay attacks on inference requests | Evaluator and worker nonce registries | Duplicate nonce test | **TESTED_AND_VERIFIED** |
| **ISO-GOV-01** | Research Governance Invariants | Unauthorized training, holdout generation | Hard-locked constants (`training_permitted=0`) | Invariant assertions | **TESTED_AND_VERIFIED** |
| **ISO-QUARANTINE-01** | Empirical Quarantine Enforcement & Ingestion Guard Acceptance | Ingestion of compromised Stage 3.5 holdout data | Pre-consumption rejection across all 7 entrypoints; lstat-first symlink scanner | `test_p60_01`–`test_p60_20` | **TESTED_AND_VERIFIED** |

---

### Control Implementation Details: ISO-QUARANTINE-01

1. **Lstat-First Scanner:** Original unresolved paths inspected with `os.lstat()` before `.resolve()`. Symlinks leaving search roots or pointing to invalid targets fail `scan_complete` with zero target data read.
2. **Comprehensive Entrypoint Coverage:**
   - `load_clean_training_episode`: path token, content SHA-256, sample ID rejection.
   - `HCTTTemporalDataset`: path token and co-located audit file rejection.
   - `AuditTargetLoader`: root path and audit protocol rejection.
   - `HCTTReadOnlyEvaluator`: dataset and holdout eligibility rejection.
   - `HCTTTrainingRunner`: training execution locked at zero updates.
   - `assert_not_compromised_holdout_data`: universal assertion fail-closed.
3. **Cryptographic Evidence Anchoring:** Empirical proof results hashed via canonical SHA-256 and bound into the signed attestation report.
