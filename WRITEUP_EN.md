# My First Kaggle Competition (CASMI26): What I Learned From the Shake-Up


Hi everyone,

This was my **first time** competing in a large-scale Kaggle competition (over 7,400 teams). As a student with limited compute (mostly Kaggle's weekly free GPU quota + a local machine), I wanted to share an honest post-mortem of our journey, the models and ablations we ran, and the painful mistake that cost us a Bronze medal on final selection.

To be 100% transparent upfront: **we did NOT win a medal**. Our two selected final submissions both landed at **`0.370`** Private LB (right inside the 797-team `0.532 -> 0.370` public wall), while **two of our unselected runs — `Plan H2` (`0.375`) and `Plan R2` (`0.378`) — both cleared the finalized Bronze cutoff (`> 0.374`)**. I'm sharing this not to claim a medal, but because our controlled ablations and local Debug Benchmark tell a super clear story about *why* the `0.532 -> 0.370` collapse happened.

---

### 1. My Rookie Mistake: Chasing High Public LB Early On
Early in the competition, I ran my own small pipeline iterations (`0.490 -> 0.500`). Once public notebooks climbed rapidly (`0.526 -> 0.531 -> 0.532`) and Public #1 reached `0.59+`, I fell into the classic first-timer trap: I assumed building on top of the `0.531 -> 0.532` public stack was the safest path to a medal, without truly appreciating how heavily that public chain had overfitted the ~31% (~124-molecule) Public LB via **PubChem popularity priors** and hard **`KEEP1 = True`** Rank-1 locks.

---

### 2. Base Stack & What We Built / Tested

**Base Stack (100% NIST-clean public lineage):**
- Upstream retrieval & candidate generation (`Engine 1` + NIST-clean `ExtLib` + `FPNet` + `PubChem` + `Analog` + `VT0` 47.7M virtual NP tier + `AGREE`).
- `e160` 6-Paradigm fusion (`V10-FwdFrag` 2-seed, `V9-FwdFrag`, `V7-CrossPhys`, `V11-IsomerCross` 2-seed, `ICEBERG 2.1`, `GLACIER H1N1`) + `STRAT` + `c2a` (ICE-blind 4/4 unanimous same-formula Rank-1 swap, `cap=15` -> `0.531`).
- `Iter17` `12-Arch KEEP1=True` (`8 cosmorin` architectures + `4P` Hybrid Z-RRF -> `0.532`).

**Our Engineering & Experiments:**
1. **`Plan A` (Runtime Optimization):** Pre-filtered `VT0` to the active `notrestpos` stratum before `vt_runner`, cutting ~45–60 minutes off the near-9h runtime with exact parity so downstream stages never hit session guards.
2. **622-Molecule Offline Debug Benchmark (`0` submissions spent, ~34.5 min on Kaggle GPU):** Evaluated all 16 production models (`8 cosmorin`, `V10/V9/CP/V11`, `ICEBERG`, `GLACIER`, `DreaMS`) across 4 labeled splits:
   - `REM` (211 real Enveda `timsTOF` molecules from `enveda-np-examples` with structure removed from pool)
   - `INPOOL` (220 molecules)
   - `SAME_FORMULA` (91 real `timsTOF` molecules)
   - `OOD_MB` (100 MassBank OOD molecules with zero Enveda/GNPS overlap)
3. **Key Hypotheses Tested on Kaggle:**
   - **`Plan H2` (Ultra-Strict Tri-Family Rank-1 Swap, `CAP=8`):** Unlocked `KEEP1=True` only when all 3 model families strongly agreed (`>=7/8 cosmorin` `dz>=0.80`, `>=3/4 jn4` `dz>=0.45`, non-negative `ICE/GL`, `dz_12>=0.90`, excluding `lib>=0.80`, `ExtLib`, `c2a`).
   - **`Plan R2` (Calibrated 12-Arch Rank-1 Swap on `nonweak`, `CAP=12`):** Unlocked `KEEP1=True` strictly on `nonweak & lib<0.80` across 3 arms (ICE-blind neg same-formula, ICE-covered dual same-formula, and cross-formula Ranks 2–5 gated by `timsTOF` exact-mass offset `|ppm - (-1.5)| <= 4.0`).
   - **`Plan D2` (`DreaMS 0.80` Cross-Instrument Rescue, `KEEP1=True` for R2):** Added MassSpecGym DreaMS exact-mass rescue (`sim>=0.80, ppm<=12`, verified `92.9%` precision on `enveda-np-examples`).
   - **Negative Results (also worth sharing):**
     - `Plan H1` (`14-Arch KEEP1` adding `ICE/GL` into Cell 41): diluted scores (`0.531` Public).
     - `Plan R1` (Weak-stratum recall expansion from Engine-1 R26–60): Debug Benchmark showed `0/211` truths outside Top-25 (`0.527` Public).
     - `Plan V1` / `Plan V2` (Upstream reranking of `VT0` Top-40 virtual derivatives with `V9/V10` ± `8-cosmorin`): hurt `VT0`'s natural-product prior (`vt_lp_e1`), dropping to `0.512` (V1) and `0.527` (V2 even with strict Rank-1 lock).
     - `Plan C2-Cap25` (Widening `c2a` cap `15 -> 25` + `alpha_jn=0.25`): dropped to `0.530` Public.

---

### 3. The Monotonic Private LB Curve & Why We Picked Wrong

Once the Private LB finalized (Bronze cutoff **`> 0.374`**), the results formed a surprisingly clean monotonic curve:

| Experiment | Rank-1 Strategy (`KEEP1`) | Public LB (31%) | **Private LB (69%)** | Selected? |
| :--- | :--- | :---: | :---: | :---: |
| **`Plan A`** (clean `0.531`) | Strict `KEEP1 = True` (no `cosmorin`) | `0.531` | **`0.370`** | Yes |
| **`Plan D2`** (`0.532` + `DreaMS 0.80`) | `KEEP1 = True` (+ Class-1 DreaMS rescue) | `0.532` | **`0.370`** | Yes |
| **`Plan H2`** (Tri-Family Swap, `CAP=8`) | **Conservative Rank-1 Unlock** | **`0.532`** | **`0.375`** *(+0.005 — Bronze zone)* | **No** |
| **`Plan R2`** (Nonweak 12-Arch Swap, `CAP=12`) | **Broader `nonweak` Rank-1 Unlock** | `0.530` | **`0.378`** *(+0.008 — Bronze zone)* | **No** |

**What fooled our selection?**
In our own Debug Benchmark Report 6 before the deadline:
- On `enveda-np-examples REM`, 12-Arch Rank-1 Swaps showed **`0.0%` precision (`0 TRUE / 24 FALSE`)** — because `enveda-np-examples` is heavily boosted by PubChem popularity prior (making Engine-1's Rank 1 artificially hard to beat).
- On **`OOD_MB` (zero popularity memorization)**, the exact same 12-Arch Rank-1 Swaps achieved **`89%–94%` precision (`+15` net wins)**!

Because `Plan R2` dropped `-0.002` on Public LB (`0.530`) and `REM` showed `0%` swap precision, I panicked, ignored the `OOD_MB` signal, and selected **two `KEEP1=True` submissions** (`Plan D2` + `Plan A`) instead of hedging one `KEEP1=True` run with one `KEEP1`-unlocked run (`Plan H2` or `Plan R2`). When the 69% Private LB turned out to be far harder and far less popularity-biased (`0.53 -> 0.37`), both `Plan H2` (`0.375`) and `Plan R2` (`0.378`) jumped straight over the 797-team `0.370` wall!

---

### 4. Key Takeaways for My Next Competition
1. **Don't blindly trust high Public LB notebooks on a small/shifted Public split:** Hardcoded rules (`KEEP1=True`, popularity priors, shields) look great on 31% Public LB and shatter under Private distribution shift.
2. **Watch out for shortcut bias in local CV:** A benchmark that looks "in-domain" (`enveda-np-examples`) can still severely mislead you if it carries popularity bias; always trust a clean, zero-prior **OOD** split.
3. **Truly hedge your 2 Final Submissions:** Never spend both slots on the same core assumption (`KEEP1=True`). Always pair 1 conservative baseline with 1 hypothesis-breaking OOD winner.
4. **Build fast offline eval from Day 1** rather than iterating through 9-hour Kaggle reruns.

Huge congrats to all the winners (especially #1's incredible shakeup from #2,453 Public to #1 Private — reading that writeup made every single one of these lessons click!). Painful first competition lesson, but I'm glad I experienced it firsthand and will definitely come back smarter next time.
