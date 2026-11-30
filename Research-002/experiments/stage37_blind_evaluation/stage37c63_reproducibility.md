# HOROS PROBE-1 — Stage 3.7C.6.3 Reproducibility Guide
## Independent Verification & Execution Protocol

### 1. Prerequisites & Execution Environment

* **Python:** 3.10+ (tested on Python 3.10.12 in Ubuntu 22.04 LTS / WSL2)
* **Dependencies:** PyTorch, Cryptography, NumPy, SciPy, Pytest
* **Operating System:** Linux / WSL2 (Ubuntu 22.04 recommended for namespace isolation & PyTorch native support)
* **Base Commit:** `04be866d02f146ed5841c9e6c61ff46100ca339d` (Merged PR #49)
* **Feature Branch:** `fix/probe1-stage37c63-p60-review-remediation`

---

### 2. Step-by-Step Reproduction Instructions

#### Step 1: Clone Repository and Checkout Branch
```bash
git clone https://github.com/Sunilkumarchavhan9/horos-probe-1.git
cd horos-probe-1
git checkout fix/probe1-stage37c63-p60-review-remediation
```

#### Step 2: Set Python Search Path
On Linux / WSL2 (Bash):
```bash
export PYTHONPATH="Research-002/src"
```
On Windows (PowerShell):
```powershell
$env:PYTHONPATH="Research-002/src"
```

#### Step 3: Run Targeted P61 Review Remediation Test Suite
```bash
python3 -m pytest Research-002/tests/test_p61_stage37c63_review_remediation.py -v
```
**Expected Result:** 20 passed in ~5 minutes (exercises full streaming SHA-256 matcher, PyTorch RNG preservation, symlink cyclic loop handling, entrypoint inventory, and fail-closed adapter tests).

#### Step 4: Run Targeted P60 Quarantine Proof Test Suite
```bash
python3 -m pytest Research-002/tests/test_p60_stage37c62_quarantine_proof.py -v
```
**Expected Result:** 20 passed in ~1 minute.

#### Step 5: Regenerate Security Attestation Report
```bash
python3 Research-002/scripts/generate_attestation_report.py
```

#### Step 6: Validate Regenerated Attestation Programmatically
Because each run generates a unique UUID `attestation_id`, proof UUID, and ISO 8601 UTC timestamp that are cryptographically bound into the canonical payload, **the computed evidence digest and signature will vary with every execution**.

Do not assert exact string equality against a previous run's digest or signature. Instead, validate the regenerated record using the programmatic verification engine:

```bash
python3 -c "
import json
from world_model_vnext.security_attestation import verify_test_attestation_acceptance

with open('Research-002/experiments/stage37_blind_evaluation/security_attestation_report.json') as f:
    record = json.load(f)

is_valid = verify_test_attestation_acceptance(record)
assert is_valid is True
print('Attestation record cryptographically verified and structurally accepted!')
"
```

**Run-Specific Example Output (Informational Only):**
```text
Saved verified security attestation report to .../security_attestation_report.json
Evidence Digest SHA-256 (Example): 0bd9c20eed75b8819d81efea6a30d6b591a3fb8b152ddef79d84ffd3915d1e60
Attestation Signature (Ed25519, Example): 981a4dca9a12eb02c904f80c5bfb2fcaaea905b0786fc0414c16f45bcbee0814...
```

---

### 3. Key Invariant Hashes & Constants

* **Authoritative Quarantine Registry SHA-256 (Constant across runs):**
  `f46319f0dcbf37ccb336807287ff7ea7cfae25f96150f0e747c32cd9d61a3f8c`
* **Canonical Quarantine Registry Path:**
  `Research-002/experiments/stage36_holdout_quarantine/holdout_quarantine_record.json`
* **Compromised Holdout Identifier:**
  `stage35_final_holdout`
* **Compromised Holdout Protocol:**
  `HOROS-P1-R002-STAGE3.5-FINAL_HOLDOUT`
* **Compromised Holdout Status:**
  `COMPROMISED_PUBLIC_EXPOSURE`
