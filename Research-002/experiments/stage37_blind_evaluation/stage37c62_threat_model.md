# HOROS PROBE-1 — Stage 3.7C.6.2 Threat Model
## Filesystem Boundary Integrity & Quarantine Enforcement

### 1. Scope & Adversarial Assumptions

Stage 3.7C.6.2 addresses adversarial threats targeting the evaluation boundary, filesystem integrity, and holdout quarantine enforcement in the HOROS PROBE-1 research system.

**Adversary Capabilities Assumed:**
1. May introduce symlinks (relative or absolute) pointing outside the repository, into private vaults, or into quarantined holdouts.
2. May modify symlink targets during scanning (Time-of-Check to Time-of-Use / TOCTOU race conditions).
3. May attempt to supply unauthenticated boolean flags (`controls_active=True`, `certified_private_holdout=True`) to bypass cryptographic or empirical checks.
4. May attempt to ingest quarantined Stage 3.5 holdout data through auxiliary or untested data loaders.
5. May corrupt, delete, or substitute the authoritative quarantine registry to cause fail-open ingestion.

---

### 2. Threat Vector Analysis

| Threat ID | Threat Vector | Attack Mechanism | Mitigation Implemented | Verification Test |
| :--- | :--- | :--- | :--- | :--- |
| **THREAT-P60-01** | Symlink Identity Hiding | Scanner resolves path before checking `is_symlink()`, traversing external targets. | Inspect original unresolved path via `os.lstat()` before any `.resolve()` call. | `test_p60_01` |
| **THREAT-P60-02** | External Target Leakage | Symlink points outside approved root to host secret or quarantined artifact. | Reject external links before reading bytes; classify as `external_symlinks`; mark scan incomplete. | `test_p60_04` |
| **THREAT-P60-03** | Broken Link Obfuscation | Dangling symlink conceals deleted, tampered, or moved sensitive artifacts. | Detect non-existent target, record in `broken_symlinks`, fail scan completeness. | `test_p60_05` |
| **THREAT-P60-04** | TOCTOU Target Mutation | Symlink target mutated between initial inspection and data consumption. | Re-inspect `os.lstat` and `os.readlink` sequentially; fail closed on target mismatch. | `test_p60_06` |
| **THREAT-P60-05** | Directory Symlink Evasion | Symlinked directory used to bypass `followlinks=False` accounting or escape roots. | Explicitly inspect `dirs` in `os.walk` via `os.lstat()`, record in `directory_symlinks`, and reject external targets. | `test_p60_03` |
| **THREAT-P60-06** | Unauthenticated Boolean Bypass | Adversary supplies `{"controls_active": True}` to claim enforcement without proof. | Reject bare boolean assertions; require complete empirical proof record and registry SHA. | `test_p60_12` |
| **THREAT-P60-07** | Partial Ingestion Infiltration | Compromised holdout ingested through unverified auxiliary data loader or adapter. | Formally inventory all 7 ingestion entrypoints; empirically verify fail-closed guards on all. | `test_p60_10` |
| **THREAT-P60-08** | Registry Tampering / Deletion | Removing or modifying quarantine registry causes loaders to fail open. | Loader calls `read_and_verify_quarantine_registry()`, which fails closed with `QuarantineRegistryCorruptedError`. | `test_p60_11` |
| **THREAT-P60-09** | Snapshot False Claim | Caller claims permanent quarantine enforcement based solely on clean directory scan. | Decouple physical exclusion from permanent enforcement; require verified independent controls. | `test_p60_14` |

---

### 3. Residual Risk Assessment

* **Container Isolation:** In the active subprocess fallback tier on Windows host, containerized network namespaces and read-only bind mounts cannot be enforced at the OS kernel level. The attestation accurately reports `subprocess_fallback` without overclaiming container guarantees.
* **Symlink Creation on Unprivileged Hosts:** On Windows systems where unprivileged user tokens cannot create native symlinks, tests use deterministic mocking to verify scanner behavior. On Linux runners (GitHub Actions), native symlinks are exercised directly.
