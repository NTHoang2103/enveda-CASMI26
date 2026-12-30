# Technical Method Description & Complete Ablation Ledger (`METHODS.md`)

This document provides the complete technical details of our CASMI 2026 pipeline, model inventory, runtime engineering, **622-molecule offline ground-truth Debug Benchmark**, **Cell 42 Rank-1 Unlock architectures (`Plan R2` and `Plan H2-Pure`)**, negative-result ablations, and post-mortem analysis.

---

## 1. Problem Setup & Complete Experiment Ledger

- **Task:** Given a multi-spectrum MS/MS bag for an unknown small molecule (variable collision energies, positive and/or negative ionization modes on Enveda `timsTOF`), output a ranked list of up to **25 candidate SMILES**.
- **Metric:** Mean Reciprocal Rank at 25 (**`MRR@25`**) evaluated on tautomer-canonical InChIKey-14 connectivity.
- **Test Split:** ~31% Public LB (~124 molecules) / ~69% Private LB (~276 molecules). Finalized Bronze medal cutoff: **`> 0.374`** Private LB.

### Complete Run Ledger (Every Controlled Experiment on Kaggle)

| Category | Experiment | Core Modification vs. `0.531` / `0.532` Base | Public LB | **Private LB** | Outcome / Takeaway |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Top Private (Unselected)** | **`Plan R2`** (`nonweak-12arch-swap`) | Unlock `KEEP1` strictly on `nonweak & lib<0.80` (3 calibrated arms, `CAP=12`, zero `weak` swaps, no `c2a` veto) | `0.530` | **`0.378`** | **+0.008 above public wall (`0.370`), +0.004 above Bronze** |
| **Top Private (Unselected)** | **`Plan H2-Pure`** (`trifamily-swap`) | Unlock `KEEP1` via ultra-strict Tri-Family unanimous gate (`CAP=8`), exact `0.532` R2–25 math | `0.532` | **`0.375`** | **+0.005 above public wall, preserved `0.532` Public, Bronze zone** |
| **Selected Final #1** | **`Plan D2`** (`dreams80-rescue`) | Exact `0.532` (`KEEP1=True`) + `DreaMS` MassSpecGym Class-1 rescue (`sim>=0.80, ppm<=12`, no Layer-2 NN) | `0.532` | `0.370` | Safe on Public, failed to break `KEEP1=True` wall on Private |
| **Selected Final #2** | **`Plan A`** (`0.531-fast-fullbudget`) | Verbatim `0.531` (no Cell 41 `cosmorin`) + `notrestpos` `VT0` pre-filter (-45 to 60 min CPU) | `0.531` | `0.370` | Confirmed `0.531` & `0.532` both collapsed to `0.370` |
| Public Baseline | `0.532` base (`iter17-keep1`) | Public 12-Arch `KEEP1=True` (`w_log=0.31`, `alpha_jn=0.45`, `rrf=0.25`) | `0.532` | `0.370` | 797 teams stacked on this exact point |
| Ablation | `Plan D1` (`dreams-13th`) | `DreaMS 0.88` rescue + Layer-2 `DreaMS-NN (w=0.08)` | `0.532` | — | `w=0.08` too small vs. `-log1p(ix)` gap (`0.4055`) |
| Ablation | `Plan H1` (`14arch-keep1`) | Mix `ICEBERG` + `GLACIER` directly into Cell 41 `KEEP1=True` | `0.531` | — | Diluted Cell 41 scores (`-0.001` Public) |
| Ablation | `Plan H3` (`14arch-veto-swap`) | Looser swap thresholds + veto on `c2a` Rank-1 swaps | `0.529` | — | Vetoing `c2a` hurt (`-0.003` Public) |
| Ablation | `Plan R1` (`weak-recall-expand`) | Inject Engine-1 outsiders (R26–60) into `weak` Top-25 via 8 `cosmorin` | `0.527` | — | Report 4 proved `0/211` truths in R26–60 + `VT0` budget bug |
| Ablation | `Plan V1` (`vt0-sota-rerank`) | Rerank `VT0` Top-40 with `V9+V10 (0.65) + 8-cosmorin (0.35)`, R1 unlocked | `0.512` | — | Overrode `vt_lp_e1` NP prior & flipped 17% of VT R1 (`-0.020`) |
| Ablation | `Plan V2` (`vt0-keep1-frag`) | Strict Rank-1 lock on `VT0`, gentle `V9+V10 (0.25)` on `fill=[3,8]` only | `0.527` | — | Still disrupted `vt_lp_e1` & downstream `vanilla_fc` (`-0.005`) |
| Ablation | `Plan C2-Cap25` | Widen `c2a` Arm-A `C2_CAP['a']` from `15 -> 25` + `alpha_jn=0.25` | `0.530` | — | Marginal `#16..#25` swaps had negative net precision (`-0.002`) |

---

## 2. Base Pipeline Lineage & Model Architecture Inventory

Our work builds cleanly on top of the 100% NIST-clean public lineage (`EXTLIB_NIST_CLEAN = True`, `ENABLE_EXTLIB2 = False`) while isolating and evaluating **16 distinct production scoring models** grouped into **4 orthogonal paradigm families**:

```mermaid
flowchart TB
    subgraph F0["Upstream Candidate Generation & Priors (Cells 2–35)"]
        R["Engine 1 + NIST-clean ExtLib\n(GNPS / MassBank)"]
        P["Fold-Safe FPNet +\nPubChem Popularity Prior"]
        A["Analog Neighbor Channel\n(TOP_NEIGHBOURS = 12)"]
        V["VT0 Virtual NP Tier (47.7M)\nPlan A pre-filter: notrestpos\nvt_lp_e1 + parent spectrum + AGREE"]
    end

    subgraph F1["Family 1: 4P Physical Cleavage Models (e160, Cell 37)"]
        V10["V10-FwdFrag GPS (2-seed)\nWeight in 4P: 0.48"]
        V9["V9-FwdFrag\nWeight in 4P: 0.22"]
        CP["V7-CrossPhys (CP)\nWeight in 4P: 0.16"]
        V11["V11-IsomerCross GPS (2-seed)\nWeight in 4P: 0.14"]
    end

    subgraph F2["Family 2: Forward Spectrum Simulators (e160, Cell 37)"]
        ICE["ICEBERG 2.1\n(Subformula DAG Fragmentation)"]
        GL["GLACIER H1N1\n(15.1M-param Transformer Simulator)"]
    end

    subgraph F3["Family 3: 8 Orthogonal cosmorin Neural Scorers (Cell 41)"]
        C1["EM-FPFormer (0.19) & SpecConvResNet (0.15)"]
        C2["CrossAttn-SpecMol v3 (0.10) & IsoSet-CrossAttn v2 (0.07)"]
        C3["MolGraph-2D v2 (0.07) & AtomPeak-Bridge v1 (0.11)"]
        C4["FragDiff-EMFormer v2 (0.21) & FragDiff-Bridge v1 (0.10)"]
    end

    subgraph F4["External Cross-Instrument Embedding (Plan D2 / Benchmark)"]
        DR["DreaMS SSL Transformer\n(231,104 MassSpecGym Spectra)"]
    end

    F0 --> F1 & F2
    F1 & F2 --> STRAT["STRAT (weak restore) +\nc2a (ICE-blind 4/4 R1 swap, cap=15)"]
    STRAT --> F3
    F3 --> C42["Cell 42: Our Rank-1 Unlock Layer\nPlan H2-Pure (0.375) / Plan R2 (0.378)"]
```

### Detailed Stage-by-Stage Architecture

1. **Stage 1 — Candidate Generation, Library Matching & Priors (`Cells 2–33`):**
   - Builds the candidate pool per molecule from mass-matched structures (`Engine 1`), direct spectral matching against NIST-clean GNPS & MassBank libraries (`ExtLib`, computing `lib_max`), Fold-Safe FPNet fingerprint logits, PubChem documentation/popularity priors, and the mass-shifted `analog` neighbor channel (`TOP_NEIGHBOURS = 12`).
2. **Stage 2 — Virtual Natural-Product Tier (`Cell 34 VT0` + `Cell 35 AGREE`):**
   - Enumerates 1-step natural-product derivatives across a 47.7M virtual structure store (`casmi26-vt0`), scored by `f.z + learned_prior (vt_lp_e1.npy) + parent_spectrum (ps)` plus 3 lightweight neural rerankers (`v2=0.125`, `x1full=0.375`, `ours_bundle=0.15`) on Top-40, merged via calibrated `vt_core.merge` (`c=1.0, c1=1.5, kmax=1, fill=[3,8]`).
   - `AGREE` applies an additive agreement bonus when both `VT0` and the `analog` channel propose the same derivative.
3. **Stage 3 — `e160` 6-Paradigm Fusion, `STRAT`, and `c2a` (`Cells 36–40`, `0.531` Base):**
   - Scores Top-25 candidates with `V10-FwdFrag` (2 seeds), `V9-FwdFrag`, `V7-CrossPhys`, `V11-IsomerCross` (2 seeds), `ICEBERG 2.1`, and `GLACIER H1N1`, exporting all per-candidate scores in `_C2_E160_STATE`.
   - `STRAT` restores the pre-`e160` snapshot for the `weak` (`restpos`, POS-only) stratum (~270/400 molecules).
   - `c2a` (Arm A) performs a high-precision same-formula Rank-1 swap on up to `C2_CAP = 15` ICE-blind (predominantly negative-mode) molecules when all 4/4 physical models (`V10, V9, CP, V11`) unanimously rank a challenger above Rank 1 (`lib_guard = 0.825`).
4. **Stage 4 — Cell 41 `12-Arch` Hybrid Z-RRF Fusion (`0.532` Base):**
   - Combines the **8 `cosmorin` architectures** (`55%` weight) with zero-cost cached **4P scores** (`45%` weight) via Hybrid Z-RRF (`0.75 * z_lin + 0.25 * z_rrf(k=4)`), re-ordering **Ranks 2–25 only** using `-log1p(ix) + 0.31 * sig` under strict **`KEEP1 = True`** (`lib_shield_tau = 0.80`).
   - In our modified `Plan R2` and `Plan H2-Pure` notebooks, Cell 41 is kept **100% mathematically identical** to `0.532` while exporting `_NEON17_STATE` (all per-model z-scores and combined `sig_12`) to Cell 42.

---

## 3. Runtime Optimization (`Plan A`: Fast Full-Budget `VT0`)

The verbatim `0.532` notebook runs right up against Kaggle's **9-hour GPU wall-clock limit** (~8.5–9.0 hours on hidden rerun), leaving zero headroom for additional stages and risking `VT0` / `e160` / Cell 41 session-guard skips.

- **Bottleneck identified:** `Cell 34 (VT0)` ran `vt_runner.py` across all 400 test molecules even though `VT_RULE['strat'] == 'notrestpos'` immediately discarded `~270` `weak` (`restpos`) molecules during the merge step!
- **Fix (`Plan A`):** Compute the exact `notrestpos` stratum set (`~130` of 400 molecules) *before* launching `vt_runner.py` and pass `ONLY_MIDS = sorted(strat)`.
- **Measured Impact:** Cuts **~45–60 minutes** of CPU/GPU runtime on rerun while maintaining **100% byte-for-byte parity** on every active molecule (verified on both Commit dry-run and live Kaggle submissions).

---

## 4. 622-Molecule Offline Ground-Truth Debug Benchmark

Notebook: [`notebooks/benchmark/casmi26_debug_benchmark_timstof_622mols.ipynb`](notebooks/benchmark/casmi26_debug_benchmark_timstof_622mols.ipynb) | Builder: [`scripts/build_debug_benchmark.py`](scripts/build_debug_benchmark.py)

To stop iterating blindly against 9-hour Kaggle reruns, we built a self-contained **34.5-minute GPU benchmark** evaluating all **16 production models** against exact `inchikey14` ground truth across **4 diagnostic splits**:

| Split | N Molecules | Construction & Purpose | Base MRR@25 | KEEP1 Oracle Ceiling |
| :--- | :---: | :--- | :---: | :---: |
| **`REM`** | `211` | Real Enveda `timsTOF` (`enveda-np-examples`) with true structure removed from candidate pool | `0.37907` | `0.38626` |
| **`REM (lib < 0.80)`** | `167` | Active non-shielded subset of `REM` (where Cell 41 operates) | `0.35030` | `0.35329` *(only +0.003 room!)* |
| **`INPOOL`** | `220` | Structure present in pool, no direct reference spectrum | `0.97709` | `0.98182` |
| **`SAME_FORMULA`** | `91` | Hard same-formula isomer disambiguation on real Enveda `timsTOF` | `0.59665` | `0.70330` |
| **`OOD_MB`** | `100` | MassBank spectra with **zero Enveda / GNPS overlap** (free of popularity memorization) | `0.50142` | `0.63000` |

### Report 1 — Recall Anatomy on Real `timsTOF` (`REM`, N = 211)
- `R1 = 75`, `R2–5 = 12`, `R6–25 = 1`, **`OUTSIDERS (R26–60) = 0`**, `Miss (out of pool) = 123` (`58.3%`).
- Under `KEEP1 = True` on `REM lib < 0.80`, maximum theoretical gain from perfecting Ranks 2–25 is **less than `+0.003` MRR** — proving why tweaking R2–25 weights hits a hard wall.

### Report 2 — Standalone 16-Model Leaderboard (Full-List MRR@25)

| Model | Paradigm Family | `REM_ALL` | `REM_POS` | `REM_NEG` | `SAME_F` | `OOD_MB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`V9-FwdFrag`** | 4P Physical | **`0.3261`** | **`0.2813`** | **`0.3370`** | **`0.8769`** | `0.7751` |
| **`V10-FwdFrag` (2-seed)** | 4P Physical | **`0.3014`** | `0.2335` | **`0.3220`** | **`0.8726`** | `0.7743` |
| **`GLACIER H1N1`** | Forward Simulator | `0.2748` | `0.2596` | `0.2669` | `0.7782` | `0.5635` |
| **`ICEBERG 2.1`** | Forward Simulator | `0.2701` | `0.2692` | `0.2697` | `0.7652` | `0.5462` |
| **`V7-CrossPhys (CP)`** | 4P Physical | `0.2468` | `0.2399` | `0.2603` | `0.7875` | `0.8048` |
| **`DreaMS` (clean / raw)** | SSL Embedding | `0.2235` / `0.3591` | `0.2500` / `0.2935` | `0.2202` / `0.3684` | `0.5376` / `0.8338` | `0.6274` / `0.7488` |
| **`fragdiff_emformer`** | `cosmorin` (8-Arch) | `0.2041` | `0.1936` | `0.2246` | `0.6480` | **`0.9244`** |
| **`em_fpformer`** | `cosmorin` (8-Arch) | `0.2030` | `0.1747` | `0.2321` | `0.6935` | `0.8689` |
| **`V11-IsomerCross`** | 4P Physical | `0.2007` | `0.1536` | `0.2286` | `0.6888` | `0.8115` |
| **`cross_attn v3`** | `cosmorin` (8-Arch) | `0.1916` | `0.1885` | `0.1979` | `0.6455` | **`0.9109`** |
| **`specconv`** | `cosmorin` (8-Arch) | `0.1845` | `0.1868` | `0.1885` | `0.6486` | `0.8475` |
| **`isoset_crossattn v2`** | `cosmorin` (8-Arch) | `0.1805` | `0.1762` | `0.1838` | `0.6309` | **`0.9122`** |
| **`atompeak_bridge v1`** | `cosmorin` (8-Arch) | `0.1703` | `0.1320` | `0.1850` | `0.6693` | `0.7869` |
| **`molgraph_2d v2`** | `cosmorin` (8-Arch) | `0.1676` | `0.1437` | `0.1909` | `0.6469` | `0.8029` |
| **`fragdiff_bridge v1`** | `cosmorin` (8-Arch) | `0.1535` | `0.1541` | `0.1534` | `0.6077` | `0.8610` |

- **Orthogonality verified:** On 155 real `timsTOF` same-formula isomers, pairwise correlation between `cosmorin` models and `V10`/`V9`/`ICEBERG`/`GLACIER` was only **`r = 0.59 – 0.66`** — confirming genuine cross-family diversity.

### Report 3, 4 & 5 Highlights
- **Report 3 (`KEEP1=True` 18-config sweep):** `Post-e160` (`0.531`, no Cell 41) beat `0.532` by `+0.0012` on `REM`, while `0.532` beat `0.531` on `SAME_F` (`+0.0055`) and `OOD_MB` (`+0.0313`). All 18 hyperparameter/ICE-GL/DreaMS-NN variations failed to meaningfully outperform `0.532`.
- **Report 4 (`Plan R1` recall expansion):** `rescued_new = 0` across all 5 bonus schedules; demoted 5 existing truths (`-0.00315`).
- **Report 5 (`DreaMS` exact-mass precision on 250 real `timsTOF`):** `sim >= 0.80, ppm <= 12` gave `142` hits at **`92.2%`** precision; `sim >= 0.85, ppm <= 12` gave `112` hits at **`95.5%`** precision.

### Report 6 — The Smoking Gun: Rank-1 Swap Precision on `REM` vs. `OOD_MB`

| Split | `dz_12` Threshold | Fired | `TRUE` | `FALSE` | Neutral | **Active Precision** | **Net Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `REM_ALL` (`enveda-np`, popularity-biased) | `>= 0.35` | 92 | 0 | 24 | 68 | **`0.0%`** | `-24` |
| `REM_ALL` (`enveda-np`, popularity-biased) | `>= 0.80` | 64 | 0 | 12 | 52 | **`0.0%`** | `-12` |
| `REM_ALL` (`enveda-np`, popularity-biased) | `>= 1.10` | 51 | 0 | 8 | 43 | **`0.0%`** | `-8` |
| **`OOD_MB` (MassBank OOD, zero-prior)** | `>= 0.35` | 37 | 17 | 4 | 16 | **`81.0%`** | **`+13`** |
| **`OOD_MB` (MassBank OOD, zero-prior)** | `>= 0.55` | 33 | 17 | 2 | 14 | **`89.5%`** | **`+15`** |
| **`OOD_MB` (MassBank OOD, zero-prior)** | `>= 1.10` | 29 | 16 | 1 | 12 | **`94.1%`** | **`+15`** |

---

## 5. Cell 42 Rank-1 Unlock Layer: Plan H2-Pure (`0.375`) & Plan R2 (`0.378`)

![Cell 42 Decision-Gate Architecture](assets/swap_gate_architecture_1280x720.png)

Both **`Plan H2-Pure`** and **`Plan R2`** preserve **100% of the exact `0.532` Ranks 2–25 scoring math** (zero dilution of Cell 41, zero veto on `c2a`), then append a guarded, fail-closed **Cell 42** that promotes a single challenger from Ranks 2–25 to Rank 1 (shifting the previous Rank 1 to Rank 2) only when orthogonal model families override the popularity-biased leader.

### Shared Safety Shields (Applied Before Either Branch)
1. **Direct Library Shield:** Skip any molecule with `lib_max >= 0.80`.
2. **ExtLib Shield:** Skip any molecule whose Rank 1 came from a direct external spectral match.
3. **`c2a` Non-Interference:** Never touch or veto molecules already swapped by `c2a`.
4. **Canonical Connectivity Check:** Challenger must have a strictly distinct tautomer-canonical InChIKey-14 from Rank 1.
5. **Fail-Closed Guarantee:** On any runtime exception or time-guard trigger in hidden rerun, the exact `0.532` `submission.csv` is preserved byte-for-byte.

### Branch A — `Plan H2-Pure` (`0.532` Public | **`0.375` Private**, Bronze Zone)
- **Notebook:** [`notebooks/top_private/casmi26_planH2_pure_12arch_swap.ipynb`](notebooks/top_private/casmi26_planH2_pure_12arch_swap.ipynb) | **Builder:** [`scripts/build_plan_h2_pure.py`](scripts/build_plan_h2_pure.py)
- **Cap:** `CAP = 8` highest-margin molecules across the 400-molecule test set.
- **Unanimous Tri-Family Consensus (Same-Formula Isomers Only):**
  - `cosmorin` family: `>= 7 / 8` models score challenger above Rank 1 with margin `dz >= 0.80`.
  - `4P` physical family (`V10, V9, CP, V11`): `>= 3 / 4` models agree with `dz >= 0.45`.
  - Forward simulators (`ICEBERG`, `GLACIER`): non-negative (`min >= 0.0` and `avg >= 0.30` when scored).
  - Combined 12-Arch margin: `dz_12 >= 0.90`.

### Branch B — `Plan R2` (`0.530` Public | **`0.378` Private**, Best Run, Bronze Zone)
- **Notebook:** [`notebooks/top_private/casmi26_planR2_nonweak_12arch_swap.ipynb`](notebooks/top_private/casmi26_planR2_nonweak_12arch_swap.ipynb) | **Builder:** [`scripts/build_plan_r1_r2.py`](scripts/build_plan_r1_r2.py)
- **Stratum Lock:** Operates **STRICTLY on `nonweak`** molecules (`ZERO` `weak` POS-only molecules touched).
- **Cap:** `CAP = 12` highest-margin molecules ranked across **3 calibrated arms**:
  - **Arm 1 (ICE-blind NEG, same-formula):** Strong joint consensus between `8 cosmorin` and `4P` physical models (extending `c2a`'s negative-mode intuition with the orthogonal `cosmorin` family).
  - **Arm 2 (ICE-covered dual-mode, same-formula):** Multi-family consensus across `8 cosmorin`, `4P`, and `ICEBERG`/`GLACIER` (confirmed firing on Commit dry-run: `nonweak_seen=4, fired_a2_cov_samef=1`).
  - **Arm 3 (Cross-formula challenger in Ranks 2–5):** Requires both overwhelming 12-Arch consensus AND a strict `timsTOF` precursor exact-mass calibration gate `|ppm - (-1.5)| <= 4.0`.

---

## 6. Why Our Negative-Result Experiments Failed

Documenting what *failed* proved just as informative as what succeeded:
- **`Plan V1` (`0.512`) & `Plan V2` (`0.527`) — Reranking `VT0` virtual NPs with `V9/V10` (± `8-cosmorin`):**
  - `VT0` (`47.7M` 1-step virtual derivatives) relies heavily on its natural-product likelihood prior (`vt_lp_e1.npy`) and parent-spectrum modified cosine (`ps`). Scoring virtual decoys with cleavage models trained on real database molecules (`V9/V10`) favored chemically implausible virtual isomers, destroying `VT0`'s natural-product calibration even when Rank 1 was hard-locked (`Plan V2`, `sub_r1_changed = 0`, `-0.005` Public).
- **`Plan R1` (`0.527`) — Weak-stratum recall expansion:**
  - Confirmed empirically in Debug Benchmark Report 4: Engine-1 outsiders at Ranks 26–60 contained **`0/211`** true structures and only demoted existing Rank 2–5 answers (`-0.00315`).
- **`Plan H1` (`0.531`) & `Plan H3` (`0.529`):**
  - Mixing `ICEBERG`/`GLACIER` directly into Cell 41 diluted the calibrated 12-Arch RRF weights (`-0.001`), while vetoing `c2a`'s negative-mode 4/4 swaps hurt `-0.003`.
- **`Plan C2-Cap25` (`0.530`):**
  - Widening `c2a`'s cap from `15 -> 25` allowed lower-margin negative-mode swaps (`#16..#25`) with net negative precision (`-0.002`).

---

## 7. Post-Mortem: Popularity Shortcut Bias & Final Selection Lesson

As confirmed by community analyses (including discussions on `enveda-np-examples` vs. zero-public-spectra `enveda-180`), **`enveda-np-examples` has ~67% Rank-1 accuracy from PubChem popularity alone**, whereas truly novel/unreferenced molecules have ~0%.

- Because both the 31% Public LB (`~0.53`) and our `REM` benchmark split were heavily skewed toward popularity-favored molecules, **every Rank-1 unlock looked harmful on `REM` (`0.0%`) and slightly negative on Public LB (`0.530`)**.
- Meanwhile, **`OOD_MB` (`89.5%–94.1%` precision)** quietly predicted what would actually happen on the much harder 69% Private LB (`0.532 -> 0.370`).
- **Our selection mistake:** We spent both final submission slots on **`KEEP1 = True` runs** (`Plan D2 0.532` + `Plan A 0.531`), leaving both **`Plan H2-Pure` (`0.375`)** and **`Plan R2` (`0.378`)** unselected. True final-submission hedging must pair opposite core assumptions (**1 conservative `KEEP1=True` baseline + 1 OOD-validated `KEEP1`-unlocked run**).
