# enveda-CASMI26

**Enveda CASMI 2026 — Molecule ID From Mass Spectra** (Kaggle Featured Competition, 7,425 teams, evaluation metric: `MRR@25` on tautomer-canonical InChIKey-14).

This repository documents my **first Kaggle competition** — including frozen notebooks, reproducible build scripts, a **622-molecule offline ground-truth Debug Benchmark** across 16 models, and an honest post-mortem of the historic `0.532 -> 0.370` Public-to-Private shake-up.

> **Transparency note:** I did **not** win an official medal in this competition. My two selected final submissions both scored **`0.370`** on the 69% Private LB (inside the 797-team public-notebook wall), while **two of my unselected runs — `Plan R2` (`0.378`) and `Plan H2-Pure` (`0.375`) — both cleared the finalized Bronze medal cutoff (`> 0.374`)**. I am publishing this repository to share our architecture, controlled ablations, negative results, and the validation lessons learned from falling into the Public-LB popularity trap.

- **Detailed Technical Methods & All Ablations:** [METHODS.md](METHODS.md)
- **Data Provenance & NIST-Clean Audit:** [DATA_PROVENANCE_NIST_AUDIT.md](DATA_PROVENANCE_NIST_AUDIT.md)
- **Kaggle Competition Writeup (English):** [WRITEUP_EN.md](WRITEUP_EN.md)
- **Vietnamese Full Writeup (Tiếng Việt):** [WRITEUP_VN.md](WRITEUP_VN.md)

---

## System Architecture Overview

![End-to-End Multi-Stage Pipeline Architecture](assets/pipeline_architecture_1280x720.png)

### Interactive Architecture Flow (Mermaid)

```mermaid
flowchart LR
    Q["Query MS/MS Bag\n(Multi-CE, POS & NEG,\n400 Test Molecules)"] --> S1

    subgraph S1["Stage 1: Candidate Retrieval & Priors"]
        E1["Engine 1 + NIST-clean ExtLib\n(GNPS / MassBank)"]
        FP["Fold-Safe FPNet +\nPubChem Popularity Prior"]
        AN["Analog Channel\n(Top-12 Spectral Neighbors)"]
        E1 --> FP --> AN
    end

    S1 --> S2["Stage 2: Virtual NP Tier\n(VT0 47.7M + AGREE)\nPlan A opt: notrestpos only\n(-45 to 60 min CPU)"]
    S2 --> S3

    subgraph S3["Stage 3: e160 6-Paradigm + STRAT + c2a (0.531 Base)"]
        P6["6 Models: V10 (2s), V9, CP,\nV11 (2s), ICEBERG, GLACIER"]
        ST["STRAT (weak restore) +\nc2a (ICE-blind 4/4 R1 swap, cap=15)"]
        P6 --> ST
    end

    S3 --> S4["Stage 4: Cell 41 12-Arch Fusion\n8 cosmorin (55%) + 4P (45%)\nHybrid Z-RRF, KEEP1=True\n(Public 0.532 -> Private 0.370)"]

    S4 --> S5

    subgraph S5["Stage 5 (Our Contribution): Cell 42 Rank-1 Unlock"]
        H2["Plan H2-Pure (CAP=8)\nUltra-Strict Tri-Family Gate\n0.532 Pub | 0.375 Priv"]
        R2["Plan R2 (CAP=12)\n3-Arm Nonweak 12-Arch Swap\n0.530 Pub | 0.378 Priv"]
    end

    H2 --> OUT["Top-25 Ranked SMILES\n(MRR@25, Bronze > 0.374)"]
    R2 --> OUT
```

---

## Public vs. Private LB Shake-Up & OOD Signal

![Public vs Private LB Shake-Up and OOD Signal](assets/casmi26_shakeup_chart_1280x720.png)

One of the sharpest empirical patterns from our runs was a clean **monotonic Private LB progression** as we relaxed the `KEEP1=True` popularity lock (`0.370 -> 0.375 -> 0.378`) — moving in the **exact opposite direction** of the 31% Public LB (`0.532 -> 0.532 -> 0.530`):

| Role | Notebook | Rank-1 Strategy (`KEEP1`) | Public LB (31%) | **Private LB (69%)** | Selected Final? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Best Private LB** *(Bronze zone)* | [`casmi26_planR2_nonweak_12arch_swap.ipynb`](notebooks/top_private/casmi26_planR2_nonweak_12arch_swap.ipynb) | Unlock `KEEP1` strictly on `nonweak` (3 arms, `CAP=12`) | `0.530` | **`0.378`** *(+0.008)* | No |
| **2nd Best Private LB** *(Bronze zone)* | [`casmi26_planH2_pure_12arch_swap.ipynb`](notebooks/top_private/casmi26_planH2_pure_12arch_swap.ipynb) | Ultra-strict Tri-Family Rank-1 unlock (`CAP=8`) | `0.532` | **`0.375`** *(+0.005)* | No |
| **Final Pick 1** | [`casmi26_planD2_dreams80_rescue.ipynb`](notebooks/selected_final/casmi26_planD2_dreams80_rescue.ipynb) | Strict `KEEP1=True` + `DreaMS 0.80` Class-1 rescue | `0.532` | `0.370` | Yes |
| **Final Pick 2** | [`casmi26_planA_fast_fullbudget.ipynb`](notebooks/selected_final/casmi26_planA_fast_fullbudget.ipynb) | Strict `KEEP1=True` (`0.531` clean, fast `VT0`) | `0.531` | `0.370` | Yes |
| **Offline Benchmark** | [`casmi26_debug_benchmark_timstof_622mols.ipynb`](notebooks/benchmark/casmi26_debug_benchmark_timstof_622mols.ipynb) | Ground-truth eval of all **16 models** on **622 molecules** | — *(0 subs)* | — | Eval |

---

## Navigating This Repo

### Repository Layout

| Path | Contents |
| :--- | :--- |
| `README.md` | High-level overview, pipeline diagrams, Public vs. Private results, and reproduction guide |
| `METHODS.md` | Deep technical breakdown: all 16 models, `Plan A` speedup, 622-mol Debug Benchmark (Reports 1–6), `Plan R2` / `Plan H2-Pure` decision gates, and full negative-result ablations |
| `DATA_PROVENANCE_NIST_AUDIT.md` | Complete inventory of the 26 (+1) public Kaggle inputs, CC BY-NC 4.0 data rules, and NIST-clean audit |
| `WRITEUP_EN.md` / `WRITEUP_VN.md` | Personal competition writeup & first-time lessons (English & Vietnamese) |
| `assets/` | Minimalist publication-style figures (`pipeline_architecture_1280x720.png`, `swap_gate_architecture_1280x720.png`, `casmi26_shakeup_chart_1280x720.png`, `casmi26_thumbnail_560x280.png`) |
| `notebooks/top_private/` | Frozen Bronze-zone notebooks (`Plan R2` `0.378` and `Plan H2-Pure` `0.375`) with detailed Markdown walkthroughs, untouched code, original Kaggle Commit logs, and `SHA256SUMS` |
| `notebooks/selected_final/` | Frozen selected submissions (`Plan D2` `0.370` and `Plan A` `0.370`) and `SHA256SUMS` |
| `notebooks/benchmark/` | Offline 622-molecule Debug Benchmark notebook (`timsTOF` + `MassBank OOD`) with full printed reports and `SHA256SUMS` |
| `scripts/` | Reproducible notebook builders (`build_plan_r1_r2.py`, `build_plan_h2_pure.py`, `build_plan_d2_dreams80.py`, `build_debug_benchmark.py`) and one-command repo verifier (`verify_repo.py`) |

---

## Key Ideas & Findings

1. **Unlocking `KEEP1=True` with orthogonal model families beat the 797-team public wall by `+0.008`:**
   - The `0.532` public chain combines 12 strong models (`8 cosmorin` + `V10/V9/CP/V11`) in Cell 41 but enforces strict **`KEEP1 = True`**, leaving Rank 1 controlled by popularity-biased upstream retrieval.
   - Our Cell 42 decision layers (**`Plan H2-Pure`** with `CAP=8` Tri-Family consensus and **`Plan R2`** with `CAP=12` 3-arm `nonweak` swap + `timsTOF` ppm gate) selectively override Rank 1 on low-library molecules (`lib_max < 0.80`), lifting Private LB from `0.370` to **`0.375`** and **`0.378`**.
2. **Why our local Debug Benchmark revealed (and initially fooled us on) the popularity trap:**
   - On `enveda-np-examples` `REM` (211 real `timsTOF` molecules where PubChem popularity alone gets ~67% Rank-1 accuracy), 12-Arch Rank-1 swaps scored **`0.0%` precision (`0/24`)**.
   - On **`MassBank OOD`** (100 molecules with zero Enveda/GNPS overlap and no popularity memorization), the exact same swaps scored **`89.5%–94.1%` precision (`+15` net wins)**.
   - When the 69% Private LB proved far harder and far less popularity-biased than Public LB (`0.532 -> 0.370`), the `OOD_MB` signal turned out to be the true predictor of Private performance.
3. **Runtime Engineering (`Plan A` Fast `VT0`):**
   - Pre-filtering the 47.7M virtual natural-product tier (`VT0`) to the active `notrestpos` stratum (~130/400 molecules) before running `vt_runner.py` cut **45–60 minutes** off the near-9h Kaggle runtime with exact 0-diff parity, giving downstream stages ample safety margin.
4. **Honest Documentation of Negative Results:**
   - We also document everything that *did not* work on Kaggle: `Plan H1` (14-Arch KEEP1 dilution, `0.531`), `Plan H3` (c2a veto, `0.529`), `Plan R1` (Engine-1 outsider recall expansion R26–60, `0.527`, `0/211` truths), `Plan V1/V2` (reranking `VT0` virtual NPs with `V9/V10`, `0.512` / `0.527`), and `Plan C2-Cap25` (`c2a` cap `15 -> 25`, `0.530`). Full breakdown in [METHODS.md](METHODS.md).

---

## Data Provenance & Compliance

- **No competition data redistributed:** No rows from `train.parquet` or `test.parquet` are included in this repo (compliant with CC BY-NC 4.0 / Rules 2.4b).
- **Strictly NIST-clean:** Every submission notebook enforces `EXTLIB_NIST_CLEAN = True`, `ENABLE_EXTLIB2 = False`, and `isInternetEnabled = False`.
- Full dataset inventory and compliance checks are in [DATA_PROVENANCE_NIST_AUDIT.md](DATA_PROVENANCE_NIST_AUDIT.md).

---

## Setup & Verification

### 1. Local Repository Integrity Verification
Run a single command from the repository root to verify all `SHA256SUMS`, Python AST validity across every notebook cell and builder script, NIST-clean flags, `isInternetEnabled = False`, stripped-output `< 1 MB` Kaggle compliance, and privacy hygiene:

```bash
python scripts/verify_repo.py
```

### 2. Reproducing on Kaggle
- **Environment:** Kaggle Notebook, **GPU On** (P100 / T4), **Internet Off**, within Kaggle's standard GPU session limit.
- **Inputs:** Attach the 26 public datasets for `Plan R2` / `Plan H2-Pure` (or 27 with `hengck23-dreams-enveda-casmi26` for `Plan D2` / `Debug Benchmark`). Full list in [DATA_PROVENANCE_NIST_AUDIT.md](DATA_PROVENANCE_NIST_AUDIT.md).
- **Before committing:** Run **Clear All Outputs** so each notebook stays under Kaggle's 1 MB source limit (`935–965 KB`, verified by `scripts/verify_repo.py`).
