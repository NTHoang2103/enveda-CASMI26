# Data Provenance & NIST-Clean Compliance Audit

This document records the data provenance, competition-rule compliance, license boundaries, and automated verification checks for every notebook in this repository.

---

## 1. Competition Rules & Compliance Summary

1. **No Redistribution of Competition Data (Rules 2.4b / CC BY-NC 4.0):**
   - This repository ships **zero competition data** (`train.parquet`, `test.parquet`, or derived structure tables). All notebooks read directly from `/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/` inside Kaggle's runtime.
2. **Strictly NIST-Clean (`Zero NIST`):**
   - Every submission notebook hard-enforces **`EXTLIB_NIST_CLEAN = True`** and **`ENABLE_EXTLIB2 = False`** (automatically verified by `scripts/verify_repo.py`).
   - Zero commercial spectral libraries (NIST, Wiley) and zero NIST-trained weights or derived lookup tables are used anywhere in the pipeline.
3. **Offline Execution:**
   - Every notebook is verified with **`isInternetEnabled = False`** and runs completely offline on Kaggle GPU using mounted public datasets and offline wheels (`rdkit 2026.3.3`).
4. **No Private Data or Undisclosed External Checkpoints:**
   - All 26 inputs of `Plan R2` / `Plan H2-Pure` / `Plan A` and the 27th input (`DreaMS`) of `Plan D2` / `Debug Benchmark` are 100% publicly available Kaggle competition datasets/models disclosed on the competition forums before the external-data deadline.

---

## 2. Complete Inventory of Mounted Public Kaggle Inputs

### A. Core 26 Public Inputs (Used by `Plan R2`, `Plan H2-Pure`, and `0.532` Base)

| Category | Public Kaggle Dataset / Kernel | Role in Pipeline |
| :--- | :--- | :--- |
| **Competition Data** | `enveda-CASMI26-molecule-id-mass-spectra` | Official `train.parquet` and `test.parquet` |
| **NIST-Clean Spectral Libraries** | `CASMI 2026 Spectral Library (MassBank, harmonized)` | Harmonized public MassBank reference spectra |
| | `CASMI26 extlib rebuilt from GNPS (provenance)` | Provenance-audited GNPS external library (NIST-clean) |
| **Structure Stores & Priors** | `CASMI26 PubChem Popularity Prior` | PubChem documentation & candidate index |
| | `CASMI26 Natural Product Knowledge Table` | Curated open-license natural product reference table |
| | `CASMI26 Natural-Product Panel Benchmark` | Local evaluation panel (`enveda-np-examples` splits) |
| | `CASMI26 Catalogue Experiment Artifacts` | Upstream retrieval artifacts |
| | `CASMI26 Public Models and Candidate Sets` | Public candidate pool & retrieval metadata |
| **Virtual NP Tier (`VT0`)** | `CASMI26 Virtual Natural-Product Tier (47.7M)` | 47.7M 1-step natural-product derivatives store |
| | `CASMI26 Virtual Tier: Parent Structures` | Parent pool index for `parent_spectrum` matching |
| | `CASMI26 Virtual Tier: Learned Prior` | `vt_lp_e1.npy` natural-product derivative prior |
| **Upstream & 4P Physical Models** | `casmi_spectrum_model_v1` | Lightweight spectrum-structure scorer |
| | `CASMI26 scorer v2 model` | `v2` neural scorer (`VT0` reranking) |
| | `CASMI26 scorer train v80` | Training/staged scorer checkpoints |
| | `CASMI26 Spectrum-Structure Scorer (x1full)` | `x1full` neural scorer (`VT0` reranking) |
| | `CASMI26 Fold-Safe FPNet: Training and Checkpoints` | Fold-safe molecular fingerprint predictor |
| | `CASMI26 FR 3-25 reranker (train-set weights)` | Early-stage Rank 3–25 reranker |
| | `CASMI26 Scorer V7 CrossPhys` | `V7-CrossPhys` peak-atom cleavage cross-attention |
| | `CASMI26 Scorer V7-XInst (Cross-Inst + 2D GNN)` | Cross-instrument graph backbone (`v7_g_xinst`) |
| | `casmi26-scorer-v9-fwdfrag` | `V9-FwdFrag` forward fragmentation model (#1 `timsTOF` single model) |
| | `CASMI26 Scorer V10 FwdFrag GPS Rearrange` | `V10-FwdFrag` GPS 2-seed models (#2 `timsTOF` single model) |
| | `CASMI26 Scorer V11 MultiSpec IsomerCrossPhys GPS` | `V11` multi-spectrum isomer cross-physics 2-seed models |
| **Forward Simulators** | `casmi26-iceberg` | `ICEBERG 2.1` (`ms-pred`, MIT license) |
| | `casmi26-glacier` | `GLACIER H1N1` (`ms-pred`, MIT license) |
| **8 Orthogonal Neural Scorers** | `CASMI26 Neural Scorers — LB 0.532 Checkpoint Pack` | 8 `cosmorin` checkpoints (`EM-FPFormer`, `SpecConvResNet`, `CrossAttn-v3`, `IsoSet-v2`, `MolGraph-2D`, `AtomPeak-Bridge`, `FragDiff-EMFormer`, `FragDiff-Bridge`) |
| **Offline Dependency** | `rdkit 2026.3.3 wheel` | Offline RDKit installation wheel matching evaluation metric |

### B. 27th Public Input (Used Only by `Plan D2` & `Debug Benchmark`)
| Category | Public Kaggle Dataset | Role & License |
| :--- | :--- | :--- |
| **SSL Spectral Embeddings** | `hengck23-dreams-enveda-casmi26` | Pretrained `DreaMS` self-supervised encoder (MIT / CC-BY-4.0 on GeMS/MassIVE) + NIST-clean MassSpecGym index (231,104 spectra) |

---

## 3. Automated Compliance & Integrity Verification

Run the bundled verifier from the repository root:

```bash
python scripts/verify_repo.py
```

The verifier asserts:
1. Exact `SHA-256` match against `SHA256SUMS` for every frozen notebook.
2. Clean Python `ast.parse` across every code cell in every notebook and all scripts in `scripts/`.
3. `EXTLIB_NIST_CLEAN = True`, `ENABLE_EXTLIB2 = False`, and `isInternetEnabled = False` on every submission notebook.
4. Stripped-output notebook source size strictly **< 1,048,576 bytes (< 1 MB)** for Kaggle commit compatibility.
5. Zero personal/school identifiers or hardcoded local filesystem paths anywhere in the repository.
