# HOROS PROBE-1 — Stage 3.7C.6.3 Threat Model
## Filesystem Boundary Integrity, TOCTOU Limitations & Quarantine Proof Integrity

### 1. Scope & Threat Environment

Stage 3.7C.6.3 (P61) addresses adversarial threats targeting filesystem boundaries, cryptographic attestation anchoring, and holdout quarantine enforcement in the HOROS PROBE-1 research system.

**Adversarial Threat Vectors Addressed:**
1. **Symlink Escape & Path Traversal:** Adversaries creating symlinks (files or directories) pointing outside approved repository roots to leak host secrets or ingest quarantined data.
2. **Cyclic Symlink Denial-of-Service:** Recursive symlinks (`link_a -> link_b -> link_a` or self-referencing links) designed to trigger unbounded recursion or unhandled `RuntimeError` / `OSError` (ELOOP) crashes during automated scans.
3. **Time-of-Check to Time-of-Use (TOCTOU) Races:** Malicious processes altering symlink targets between scanning inspection (`lstat`) and subsequent file operations (`open`/`read`).
4. **Mock Bypass / False Verification:** Supplying mock implementations or unauthenticated boolean assertions (`controls_active=True`, `certified_private_holdout=True`) to simulate verification without evaluating genuine security boundaries.
5. **Fail-Open Ingestion via Registry Failure:** Attempting to ingest compromised data when the authoritative quarantine registry is absent, corrupted, or inaccessible.
6. **Unevidenced Governance Claims:** Attempting to claim verified quarantine controls in cryptographic attestation records while omitting or stripping mandatory empirical proof evidence.

---

### 2. Threat Vector & Remediation Analysis

| Threat ID | Threat Vector | Attack Mechanism | Implemented Mitigation | Verification Test |
| :--- | :--- | :--- | :--- | :--- |
| **THREAT-P61-01** | Mocked Quarantine Ingestion | Ingestion proof mocks content matcher returning `True`, masking broken streaming digest logic. | Removed mock bypass; implemented `temporary_synthetic_quarantine_digest` context manager testing real streaming SHA-256 calculation and lookup; verified `clean_accepted=True`. | `test_p61_06` |
| **THREAT-P61-02** | Unverified Model Data Consumption | Model training runner consumes quarantined data during forward/loss evaluation. | Added `HCTTTrainingRunner.verify_forward_and_loss_no_grad` to `REQUIRED_INGESTION_ENTRYPOINTS`, rejecting compromised sample IDs and audit targets before forward pass. | `test_p61_09` |
| **THREAT-P61-03** | Truthy / Non-Boolean Evidence Spoofing | Adversary injects truthy values (`1`, `"true"`, `{}`) into proof checks to pass naive truthiness checks. | Enforced strict boolean validation (`isinstance(v, bool) and v is True`) and mandated presence of all required checks per entrypoint. | `test_p61_10`, `test_p61_11` |
| **THREAT-P61-04** | Fail-Open Ingestion on Corrupted Registry | Missing or malformed quarantine registry causes ingestion adapters to proceed with payload access. | Enforced fail-closed behavior in ingestion adapters (`load_clean_training_episode`); verified execution aborts prior to calling `np.load` or accessing payload bytes. | `test_p61_01` |
| **THREAT-P61-05** | TOCTOU Filesystem Mutation | Symlink target mutated between initial `lstat` inspection and resolution/read. | Implemented sequential `lstat` and `readlink` reinspection; flagged mutating targets as unreadable and failed `scan_complete`. Acknowledged inherent check-to-use window limitations. | `test_p61_04` |
| **THREAT-P61-06** | Cyclic Symlink Scanner Crash | Cyclic symlinks cause `resolve()` to raise `RuntimeError` (Python 3.12+) or `OSError` (ELOOP), crashing the evaluation pipeline. | Wrapped target resolution in `try...except (OSError, RuntimeError)`; classified cyclic links as `cyclic_symlink_loop`, recorded in `broken_symlinks`, and set `scan_complete=False` cleanly. | `test_p61_14` |
| **THREAT-P61-07** | Pseudo-Temp Path Traversal Escape | Symlinks target paths containing substring `temp` outside approved directories (`/tmp_evil`). | Enforced strict path containment via `Path.is_relative_to(approved_root)` for repository root and system temp directory, rejecting pseudo-substring matches. | `test_p61_15` |
| **THREAT-P61-08** | Unscanned Directory Target Escapes | Directory symlinks point to repository directories outside the scanned search roots. | Classified directory targets outside active search roots as `unscanned_directory_target`, setting `scan_complete=False`. | `test_p61_16` |
| **THREAT-P61-09** | Dual Classification of Compromised Symlinks | Symlink with compromised sample ID recorded under findings but also counted as `internal_valid`. | Added mutual exclusivity via `continue`; exposed symlink targets are strictly quarantined and never marked `internal_valid`. | `test_p61_17` |
| **THREAT-P61-10** | Unevidenced Quarantine Claims | Attestation record claims verified quarantine control without providing empirical proof. | Mandated `dataset_ingestion_guard_verification` matching `verify_ingestion_quarantine_evidence()` when `record["controls"]` claims verified quarantine enforcement. | `test_p61_18` |

---

### 3. Detailed Analysis of TOCTOU Filesystem Race Limitations

#### Nature of the Vulnerability
In a non-sandboxed or concurrent user environment, a Time-of-Check to Time-of-Use (TOCTOU) race condition exists whenever a file or symlink path is validated with `os.lstat()` and later opened or resolved by an application. An unprivileged concurrent process could replace an approved symlink target with a symlink pointing to a sensitive file (e.g., private evaluation holdout or cryptographic key vault) after `os.lstat()` succeeds but before `open()` or `np.load()` reads data.

#### Scope of Mitigation & Residual Limitations
1. **Reinspection Check (`test_p61_04`):** The scanner inspects unresolved links via `os.lstat()` and `os.readlink()`. If the link target mutates across subsequent inspection calls during the scan, the scanner records the event in `unreadable_files`, classifies the link as a mutating link, and sets `scan_complete = False`.
2. **Inherent Architectural Limitation:** Userspace path validation cannot eliminate the kernel-level TOCTOU window between validation and subsequent access. Full elimination of TOCTOU race conditions requires kernel-enforced read-only bind mounts (`mount -o ro`) or opening directory descriptors with `O_PATH` / `O_NOFOLLOW` / `openat2(..., RESOLVE_NO_SYMLINKS)`.
3. **Application to Ingestion Pipeline:** Ingestion entrypoints (such as `load_clean_training_episode` and `ProductionTrainingDataloader`) verify streaming file digests before ingestion, but reopen the target path with `np.load`, retaining a check-to-use window against concurrent filesystem mutation; the model runner checks sample identifiers rather than recomputing input tensor content digests. Strong cryptographic protection against concurrent substitution is only guaranteed where validation and consumption bind to the exact same immutable bytes or file descriptor.
