# HOROS PROBE-1 — Stage 3.7C.6.2 Reproducibility Guide
## Independent Verification & Execution Protocol

### 1. Prerequisites & Environment

* **Python:** 3.12+
* **Dependencies:** PyTorch, Cryptography, NumPy, SciPy, Pytest
* **Operating System:** Cross-platform (Windows / Linux / macOS)
* **Base Commit:** `7fedd9b36c357330557942a678540e97814581fe`
* **Feature Branch:** `fix/probe1-stage37c62-quarantine-proof`

---

### 2. Step-by-Step Reproduction Instructions

#### Step 1: Clone Repository and Checkout Branch
```bash
git clone https://github.com/Sunilkumarchavhan9/horos-probe-1.git
cd horos-probe-1
git checkout fix/probe1-stage37c62-quarantine-proof
```

#### Step 2: Set Python Search Path
On Windows (PowerShell):
```powershell
$env:PYTHONPATH="Research-002/src"
```
On Linux / macOS (Bash):
```bash
export PYTHONPATH="Research-002/src"
```

#### Step 3: Run Targeted P60 Quarantine Proof Test Suite
```bash
python -m pytest Research-002/tests/test_p60_stage37c62_quarantine_proof.py -v
```
**Expected Result:** 20 passed in ~6 seconds.

#### Step 4: Run Targeted P59 Regression Test Suite
```bash
python -m pytest Research-002/tests/test_p59_stage37c6_postmerge_trust_fixes.py -v
```
**Expected Result:** 19 passed in ~24 seconds.

#### Step 5: Run Full Repository Test Suite
```bash
python -m pytest Research-002/tests -q
```
**Expected Result:** 608 passed, 0 failures.

#### Step 6: Regenerate Security Attestation Report
```bash
python Research-002/scripts/generate_attestation_report.py
```
**Expected Output:**
```text
Saved verified security attestation report to .../security_attestation_report.json
Evidence Digest SHA-256: 4f581885be5a96b18d502ac4002d5ed35a537204a09eccee653f070051812976
Attestation Signature (Ed25519): fb7f6a0b0b4636ca6fdc342c302dac29...
```

---

### 3. Key Invariant Hashes

* **Authoritative Quarantine Registry SHA-256:**
  `f46319f0dcbf37ccb336807287ff7ea7cfae25f96150f0e747c32cd9d61a3f8c`
* **Canonical Quarantine Registry Path:**
  `Research-002/experiments/stage36_holdout_quarantine/holdout_quarantine_record.json`
