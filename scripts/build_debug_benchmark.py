"""
Build a standalone, fast (~18-22 min GPU, 0 submissions spent!) Ground-Truth Debug
Benchmark Notebook for CASMI 2026:

  final/casmi26-debug-benchmark-timstof.ipynb

Evaluates the EXACT production 0.532 models (8 `cosmorin` SOTA models from Cell 41 +
`V10`, `V9`, `CP`, `V11`, `ICEBERG`, `GLACIER` from Cell 37 + optional `DreaMS` if 27th
dataset is attached) on REAL ground-truth benchmarks ALREADY inside the 26/27 inputs:
  1. REMOVED (`structure_removed_from_pool`, ~214 real Enveda `timsTOF` mols, Top-25 + Outsiders R26-60)
     - Sliced cleanly by ALL / POS-ONLY (`weak` proxy) / NEG-DUAL (`nonweak` proxy) / NO-REF (`reference_spectrum_elsewhere == False`)
  2. INPOOL (`structure_in_pool_no_reference`, ~220 real Enveda `timsTOF` mols)
  3. SAME_FORMULA (`155` real Enveda `timsTOF` mols, 25 hard same-formula isomers each)
  4. OOD_MB (`100` strictly-OOD `MassBank` mols with zero Enveda overlap, 25 mass-matched hard decoys)

Prints 6 crystal-clear diagnostic tables right in Commit output (NO submission needed!).
"""
import ast
import base64
import copy
import hashlib
import json
import lzma
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_532 = ROOT / 'da_chay' / 'casmi26-0532-repro-iter17-keep1.ipynb'
OUT_DBG = ROOT / 'final' / 'casmi26-debug-benchmark-timstof.ipynb'
DREAMS_DS_ID = 20192422


def to_lines(text: str):
    ls = text.splitlines(keepends=True)
    return ls if ls else ['']


def make_cell(cell_type: str, source: str) -> dict:
    c = {'cell_type': cell_type, 'metadata': {}, 'source': to_lines(source)}
    if cell_type == 'code':
        c['execution_count'] = None
        c['outputs'] = []
    return c


def extract_cell37_e160_source(nb_532: dict) -> str:
    """Return exact unpacked Cell 37 (e160) source, with a clean guard so it runs via helper call."""
    raw = ''.join(nb_532['cells'][37]['source'])
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([A-Za-z0-9+/=]+)'", raw)
    assert m, 'Cell 37 _E160_CELL35_Z not found'
    body = zlib.decompress(base64.b64decode(m.group(1))).decode('utf-8')
    assert body.rstrip().endswith('_run_e143()'), 'Unexpected Cell 37 tail'
    # Replace trailing auto-call with clean callable export `_run_e143`
    body_fn = body[:body.rfind('_run_e143()')]
    ast.parse(body_fn)
    return body_fn


def extract_cell41_neon17_source(nb_532: dict) -> str:
    """Return exact Cell 41 (`neon17_12arch_fdb`) source with export-only `_NEON17_STATE` and NO auto-run."""
    src = ''.join(nb_532['cells'][41]['source'])

    t_init = "    n_jn4_used = 0\n    n_jn4_full4 = 0\n"
    r_init = (
        "    n_jn4_used = 0\n"
        "    n_jn4_full4 = 0\n"
        "    _neon17_export: Dict[str, dict] = {}\n"
    )
    assert src.count(t_init) == 1
    src = src.replace(t_init, r_init, 1)

    t_jn_branch = "        if jn_wsum > 0.0 and alpha_jn > 0.0:\n"
    r_jn_branch = "        jn4_z = None\n        if jn_wsum > 0.0 and alpha_jn > 0.0:\n"
    assert src.count(t_jn_branch) == 1
    src = src.replace(t_jn_branch, r_jn_branch, 1)

    t_after_sig = (
        "        else:\n"
        "            sig = z_lin\n"
        "\n"
        "        ix = np.arange(K, dtype=np.float64)\n"
    )
    r_after_sig = (
        "        else:\n"
        "            sig = z_lin\n"
        "\n"
        "        _neon17_export[mid] = {\n"
        "            'sig_self': {s: float(v) for s, v in zip(top25, sig_self)},\n"
        "            'sig_12': {s: float(v) for s, v in zip(top25, sig)},\n"
        "            'jn4_z': ({s: float(v) for s, v in zip(top25, jn4_z)} if jn4_z is not None else {}),\n"
        "            'self_models': {nm: {s: float(v) for s, v in zip(top25, model_scores[nm][mid])} for nm in model_names},\n"
        "        }\n"
        "\n"
        "        ix = np.arange(K, dtype=np.float64)\n"
    )
    assert src.count(t_after_sig) == 1
    src = src.replace(t_after_sig, r_after_sig, 1)

    t_aud = (
        '    audit.update(\n'
        '        status="written",\n'
        '        n_jn4_used=n_jn4_used,\n'
    )
    r_aud = (
        '    globals()["_NEON17_STATE"] = {\n'
        '        "is_selftest": bool(lib_shield_override is not None),\n'
        '        "mols": _neon17_export,\n'
        '        "model_names": list(model_names),\n'
        '    }\n'
        '    audit.update(\n'
        '        status="written",\n'
        '        n_jn4_used=n_jn4_used,\n'
    )
    assert src.count(t_aud) == 1
    src = src.replace(t_aud, r_aud, 1)

    # Strip trailing `if NEON17_ON:` auto-run block so we invoke run_neon17_e160_12arch_fdb_fusion explicitly
    cut = src.rfind('\nif NEON17_ON:')
    assert cut > 0, 'Cell 41 NEON17_ON guard not found'
    src = src[:cut] + '\n'
    ast.parse(src)
    return src


CELL_0_MD = r'''# CASMI 2026 · Ground-Truth Debug Benchmark (`timsTOF` + `OOD` | ~18–22 min GPU | **0 lượt Submit**)

Mục tiêu của notebook này là **chấm trực tiếp trên dữ liệu có đáp án thật (`inchikey14`)** trước khi quyết định có chỉnh sửa bản `0.532` hay dừng chốt bài:

1. **`REMOVED` (`structure_removed_from_pool`, ~214 chất `enveda-np-examples` `timsTOF` thật):** Danh sách Top-25 + **Outsiders Rank 26–60** từ `CASMI26 Natural-Product Panel Benchmark` (đã có sẵn trong 26 inputs!). Chia tách rõ theo `ALL`, `POS-ONLY (weak proxy)`, `NEG/DUAL (nonweak proxy)`, và `NO-REF` (không có phổ thư viện ở bất kỳ đâu).
2. **`INPOOL` (`structure_in_pool_no_reference`, ~220 chất `timsTOF` thật):** Đo độ an toàn `KEEP1=True` trên Ranks 2–25.
3. **`SAME_FORMULA` (155 chất `timsTOF` thật × 25 đồng phân cùng công thức):** Đo sức mạnh tách đồng phân thuần túy của cả 14–15 model.
4. **`OOD_MB` (100 chất `MassBank` hoàn toàn OOD, không giao Enveda × 25 ứng viên sát khối lượng):** Đối chứng chéo chống rò rỉ dữ liệu.

### Các bảng chẩn đoán sẽ in ra ngay ở Commit Output (Cell 5):
- **Report 1:** Giải phẫu Recall (đáp án nằm ở Rank 1 / R2–5 / R6–25 / **Outsiders R26–60** / Mất tích).
- **Report 2:** Bảng xếp hạng **từng model đơn lẻ** (`8 cosmorin` + `V10/V9/CP/V11` + `ICEBERG` + `GLACIER` + `DreaMS-NN`) theo POS vs NEG + Ma trận tương quan.
- **Report 3:** Quét tối ưu hóa **`12-Arch` (`KEEP1=True`)** (`w_log`, `alpha_jn`, `rrf_alpha`, bỏ model yếu, bơm `ICE/GL` chỉ cùng công thức, ghép `DreaMS-NN` vào `sig_13`) so trực tiếp với chuẩn `0.532`.
- **Report 4:** Kiểm chứng **sạch** ý tưởng **Plan R1 (Mở rộng Recall từ Outsiders R26–60, `KEEP1=True`, KHÔNG lỗi giờ `VT0`)** + liệt kê chi tiết các ca tăng/giảm hạng lớn nhất.
- **Report 5:** Đo **độ chính xác thật của `DreaMS` trên phổ `timsTOF`** (đã sửa lỗi cột `molecule_id`).
- **Report 6:** Hậu kiểm Rank-1 Swap (`Plan R2`) trên dữ liệu có đáp án thật.

> **Cách chạy:** Mở bản `Plan D1` (27 inputs — có cả `DreaMS`) hoặc bản `0.532` (26 inputs — tự bỏ qua `DreaMS` an toàn) → `File -> Import Notebook` chọn file này → GPU On, Internet Off → bấm **Save & Run All (Commit)** (~18–22 phút, **KHÔNG cần bấm Submit**!) → tải notebook về bỏ vào `da_chay/`.
'''


CELL_1_CODE = r'''# ===== Cell 1: Environment, Benchmark Construction (`REMOVED`, `INPOOL`, `SAME_FORMULA`, `OOD_MB`) & Recall Anatomy =====
import collections, gc, glob, json, math, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

BENCH_T0 = time.time()
WORK = Path('/kaggle/working/bench_dbg')
WORK.mkdir(parents=True, exist_ok=True)
INPUT = Path('/kaggle/input')

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    py_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whls = sorted(glob.glob(f'/kaggle/input/**/rdkit-*{py_tag}*.whl', recursive=True)) or sorted(glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True))
    assert whls, f'RDKit wheel not found for {py_tag}'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whls[0]])
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'[Env] device={DEVICE} | torch={torch.__version__} | RDKit OK', flush=True)

_TE = rdMolStandardize.TautomerEnumerator()
_K14_CACHE = {}
_FORM_CACHE = {}

def canon_k14(smi):
    s = str(smi or '').strip()
    if s in _K14_CACHE:
        return _K14_CACHE[s]
    try:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            _K14_CACHE[s] = None
            return None
        Chem.RemoveStereochemistry(m)
        k = Chem.MolToInchiKey(_TE.Canonicalize(m))[:14]
        _K14_CACHE[s] = k or None
    except Exception:
        _K14_CACHE[s] = None
    return _K14_CACHE[s]

def mol_formula(smi):
    s = str(smi or '').strip()
    if s in _FORM_CACHE:
        return _FORM_CACHE[s]
    try:
        m = Chem.MolFromSmiles(s) if s else None
        _FORM_CACHE[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
    except Exception:
        _FORM_CACHE[s] = ''
    return _FORM_CACHE[s]

# 1. Locate train.parquet and CASMI26 Natural-Product Panel Benchmark
tr_hits = sorted(INPUT.rglob('train.parquet'), key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
assert tr_hits, 'train.parquet not found under /kaggle/input'
TRAIN_PQ = tr_hits[0]

panel_hits = [p.parent for p in INPUT.rglob('main_candidates.parquet') if 'natural-product-panel' in str(p).lower()]
if not panel_hits:
    panel_hits = [p.parent for p in INPUT.rglob('main_candidates.parquet')]
assert panel_hits, 'main_candidates.parquet (CASMI26 Natural-Product Panel Benchmark) not found'
PANEL_DIR = sorted(panel_hits, key=lambda p: len(str(p)))[0]
print(f'[Paths] train={TRAIN_PQ} | panel={PANEL_DIR}', flush=True)

# 2. Load enveda-np-examples + MassBank OOD spectra from train.parquet
tr_cols = [
    'ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula',
    'precursor_mz', 'adduct', 'adduct_orig', 'ionization_mode', 'instrument_type',
    'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units',
    'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks', 'base_peak_intensity',
]
tr_schema = set(pq.read_schema(TRAIN_PQ).names)
use_cols = [c for c in tr_cols if c in tr_schema]
tr = pq.read_table(TRAIN_PQ, columns=use_cols).to_pandas()
if 'base_peak_intensity' not in tr.columns:
    tr['base_peak_intensity'] = 1.0
if 'instrument_type' not in tr.columns:
    tr['instrument_type'] = 'timsTOF'

val_df = tr[tr['ingest_lib'] == 'enveda-np-examples'].copy().reset_index(drop=True)
val_by_ik = {str(k): g.copy() for k, g in val_df.groupby('inchikey14', sort=False)}
val_iks = set(val_by_ik.keys())
print(f'[Train] total_rows={len(tr):,} | enveda-np-examples={len(val_df):,} specs / {len(val_iks)} mols', flush=True)

# 3. Build comprehensive key/pool_row -> SMILES lookup tables
key_to_smi = {}
for ik_v, smi_v in zip(tr['inchikey14'].astype(str), tr['normalized_smiles'].astype(str)):
    if ik_v and smi_v and smi_v != 'nan':
        key_to_smi.setdefault(ik_v, smi_v)

def _load_smi_table(path, key_cols, smi_col='smiles'):
    try:
        sc_names = set(pq.read_schema(path).names)
        if smi_col not in sc_names:
            return 0
        use_k = [c for c in key_cols if c in sc_names]
        if not use_k:
            return 0
        df_s = pq.read_table(path, columns=use_k + [smi_col]).to_pandas().dropna(subset=[smi_col])
        added = 0
        for kc in use_k:
            for kv, sv in zip(df_s[kc].astype(str), df_s[smi_col].astype(str)):
                if kv and sv and sv != 'nan' and kv not in key_to_smi:
                    key_to_smi[kv] = sv
                    added += 1
        return added
    except Exception:
        return 0

for fname, kcols in [
    ('structures.parquet', ['scorer_key', 'inchikey14']),
    ('natural_products.parquet', ['scorer_key', 'ik14']),
    ('candidates_lotus.parquet', ['scorer_key', 'inchikey14', 'ik14']),
    ('train_structs.parquet', ['scorer_key', 'inchikey14', 'ik14', 'key']),
]:
    hits = sorted(INPUT.rglob(fname), key=lambda p: len(str(p)))
    if hits:
        _load_smi_table(hits[0], kcols)

pool_row_to_smi = {}
pm_hits = sorted([p for p in INPUT.rglob('pool_meta.parquet') if 'v2-pool' in str(p).lower()], key=lambda p: len(str(p)))
if not pm_hits:
    pm_hits = sorted(INPUT.rglob('pool_meta.parquet'), key=lambda p: len(str(p)))
if pm_hits:
    pm_cols = set(pq.read_schema(pm_hits[0]).names)
    if 'smiles' in pm_cols:
        _pm = pd.read_parquet(pm_hits[0], columns=[c for c in ('smiles', 'key', 'scorer_key', 'inchikey14', 'ik14') if c in pm_cols])
        pool_row_to_smi = dict(enumerate(_pm['smiles'].astype(str)))
        for kc in ('scorer_key', 'key', 'inchikey14', 'ik14'):
            if kc in _pm.columns:
                for kv, sv in zip(_pm[kc].astype(str), _pm['smiles'].astype(str)):
                    if kv and sv and sv != 'nan':
                        key_to_smi.setdefault(kv, sv)
print(f'[Lookup] key_to_smi={len(key_to_smi):,} | pool_row_to_smi={len(pool_row_to_smi):,}', flush=True)

# 4. Load panel metadata & main_candidates.parquet
panel_meta = pd.read_parquet(PANEL_DIR / 'panel.parquet').set_index('molecule').to_dict(orient='index') if (PANEL_DIR / 'panel.parquet').is_file() else {}
panel_diff = pd.read_parquet(PANEL_DIR / 'panel_difficulty.parquet').set_index('molecule').to_dict(orient='index') if (PANEL_DIR / 'panel_difficulty.parquet').is_file() else {}
mc = pd.read_parquet(PANEL_DIR / 'main_candidates.parquet')
print(f'[Panel] main_candidates shape={mc.shape} | scenarios={mc["scenario"].astype(str).value_counts().to_dict()}', flush=True)

BENCH_META = {}     # mid -> dict(split, ik, truth_k14, truth_smi, top25, outsiders, lib_max, pos_only, no_ref, modes)
BENCH_SPECS = []    # list of DataFrames with synthesized molecule_id

def _build_panel_split(sc_name, prefix, max_out_rank=60):
    sub_mc = mc[mc['scenario'].astype(str) == sc_name]
    n_mols, n_r1_miss = 0, 0
    for mol_id, gc in sub_mc.groupby('molecule', sort=False, observed=False):
        ik = str(mol_id)
        if ik not in val_by_ik:
            continue
        gc_all = gc[gc['rank'] <= max_out_rank].sort_values('rank', kind='stable')
        top25, outsiders = [], []
        seen_s, seen_k = set(), set()
        r1_ok = True
        lib_max_v = float(gc_all['lib_max'].max()) if 'lib_max' in gc_all.columns and len(gc_all) else 0.0
        for idx_r, row in enumerate(gc_all.itertuples(index=False)):
            rk = int(getattr(row, 'rank', idx_r + 1))
            pr_i = getattr(row, 'pool_row', None)
            ck = str(getattr(row, 'candidate_key', ''))
            smi = key_to_smi.get(ck) or (pool_row_to_smi.get(int(pr_i)) if pr_i is not None and np.isfinite(pr_i) else None)
            if idx_r == 0 and not smi:
                r1_ok = False
                break
            if not smi or ';' in smi or smi in seen_s:
                continue
            k14 = canon_k14(smi)
            if not k14 or k14 in seen_k:
                continue
            seen_s.add(smi)
            seen_k.add(k14)
            if rk <= 25 and len(top25) < 25:
                top25.append(smi)
            elif len(outsiders) < 20:
                outsiders.append(smi)
        if not r1_ok or len(top25) < 5:
            n_r1_miss += 1
            continue
        mid = f'{prefix}_{ik}'
        gdf = val_by_ik[ik].copy()
        truth_smi = str(gdf['normalized_smiles'].iloc[0])
        truth_k14 = canon_k14(truth_smi) or ik[:14]
        modes = str((panel_meta.get(ik) or {}).get('modes', ''))
        pos_only = bool(gdf['ionization_mode'].astype(str).str.lower().str.startswith('pos').all())
        no_ref = not bool((panel_diff.get(ik) or {}).get('reference_spectrum_elsewhere', True))
        gdf['molecule_id'] = mid
        BENCH_SPECS.append(gdf)
        BENCH_META[mid] = dict(
            split=prefix, ik=ik, truth_k14=truth_k14, truth_smi=truth_smi,
            top25=top25, outsiders=outsiders, lib_max=lib_max_v,
            pos_only=pos_only, no_ref=no_ref, modes=modes,
        )
        n_mols += 1
    print(f'  -> Built {prefix:7s} ({sc_name}): {n_mols} mols (skipped_r1={n_r1_miss})', flush=True)

_build_panel_split('structure_removed_from_pool', 'REM', max_out_rank=60)
_build_panel_split('structure_in_pool_no_reference', 'INP', max_out_rank=60)

# 5. Build SAME_FORMULA benchmark (155 real enveda-np-examples x 25 hard same-formula isomers, deterministic shuffle)
rng = np.random.default_rng(20261213)
non_enp = tr[(tr['ingest_lib'] != 'enveda-np-examples') & (~tr['inchikey14'].astype(str).isin(val_iks))].drop_duplicates('inchikey14')
pool_by_form = {f: g['normalized_smiles'].astype(str).tolist() for f, g in non_enp.groupby('molecular_formula', sort=False)}
n_sf = 0
for ik, g in val_by_ik.items():
    form = str(g['molecular_formula'].iloc[0])
    fg = pool_by_form.get(form) or []
    truth_smi = str(g['normalized_smiles'].iloc[0])
    truth_k14 = canon_k14(truth_smi) or ik[:14]
    cands = [truth_smi]
    seen_k = {truth_k14}
    for s in fg:
        if len(cands) >= 25:
            break
        if not s or ';' in s:
            continue
        k = canon_k14(s)
        if k and k not in seen_k:
            seen_k.add(k)
            cands.append(s)
    if len(cands) < 10:
        continue
    # Deterministic non-leaky shuffle: place truth at realistic baseline rank (uniform 1..min(10, K), ~30% at R1)
    others = cands[1:]
    rng.shuffle(others)
    t_pos = int(rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 6]))
    t_pos = min(t_pos, len(others))
    ordered = others[:t_pos] + [truth_smi] + others[t_pos:]
    mid = f'SF_{ik}'
    gdf = g.copy()
    gdf['molecule_id'] = mid
    BENCH_SPECS.append(gdf)
    BENCH_META[mid] = dict(
        split='SF', ik=ik, truth_k14=truth_k14, truth_smi=truth_smi,
        top25=ordered[:25], outsiders=[], lib_max=0.0,
        pos_only=bool(gdf['ionization_mode'].astype(str).str.lower().str.startswith('pos').all()),
        no_ref=not bool((panel_diff.get(ik) or {}).get('reference_spectrum_elsewhere', True)),
        modes=str((panel_meta.get(ik) or {}).get('modes', '')),
    )
    n_sf += 1
print(f'  -> Built SF      (same-formula timsTOF): {n_sf} mols', flush=True)

# 6. Build OOD_MB benchmark (100 MassBank OOD molecules disjoint from Enveda/GNPS x 25 mass-matched hard decoys)
st_hits = sorted(INPUT.rglob('structures.parquet'), key=lambda p: len(str(p)))
n_ood = 0
if st_hits:
    st_df = pq.read_table(st_hits[0], columns=['inchikey14', 'smiles', 'mono_mass']).to_pandas().dropna().drop_duplicates('inchikey14')
    st_df = st_df.sort_values('mono_mass').reset_index(drop=True)
    st_mass = st_df['mono_mass'].to_numpy(dtype=np.float64)
    st_smi = st_df['smiles'].astype(str).to_numpy()
    st_ik = st_df['inchikey14'].astype(str).to_numpy()
    mb_df = tr[tr['ingest_lib'].astype(str).str.lower().str.contains('massbank') & (~tr['inchikey14'].astype(str).isin(val_iks))].copy()
    gnps_iks = set(tr.loc[tr['ingest_lib'].astype(str).str.lower().str.contains('gnps'), 'inchikey14'].dropna().astype(str))
    mb_df = mb_df[~mb_df['inchikey14'].astype(str).isin(gnps_iks)]
    mb_groups = [(str(k), g) for k, g in mb_df.groupby('inchikey14', sort=False) if len(g) >= 1]
    rng.shuffle(mb_groups)
    for ik, g in mb_groups:
        if n_ood >= 100:
            break
        truth_smi = str(g['normalized_smiles'].iloc[0])
        m_obj = Chem.MolFromSmiles(truth_smi)
        if m_obj is None:
            continue
        mw = float(Descriptors.ExactMolWt(m_obj))
        tol = mw * 20e-6
        lo = int(np.searchsorted(st_mass, mw - tol, 'left'))
        hi = int(np.searchsorted(st_mass, mw + tol, 'right'))
        if hi - lo < 24:
            continue
        truth_k14 = canon_k14(truth_smi) or ik[:14]
        idxs = list(range(lo, hi))
        rng.shuffle(idxs)
        decoys = []
        seen_k = {truth_k14}
        for ix in idxs:
            if len(decoys) >= 24:
                break
            s = st_smi[ix]
            if not s or ';' in s:
                continue
            k = canon_k14(s)
            if k and k not in seen_k:
                seen_k.add(k)
                decoys.append(s)
        if len(decoys) < 15:
            continue
        t_pos = min(int(rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 7])), len(decoys))
        ordered = decoys[:t_pos] + [truth_smi] + decoys[t_pos:]
        mid = f'OOD_{ik}'
        gdf = g.head(8).copy()
        gdf['molecule_id'] = mid
        BENCH_SPECS.append(gdf)
        BENCH_META[mid] = dict(
            split='OOD', ik=ik, truth_k14=truth_k14, truth_smi=truth_smi,
            top25=ordered[:25], outsiders=[], lib_max=0.0,
            pos_only=bool(gdf['ionization_mode'].astype(str).str.lower().str.startswith('pos').all()),
            no_ref=True, modes='massbank_ood',
        )
        n_ood += 1
print(f'  -> Built OOD     (MassBank OOD zero-GNPS/Enveda): {n_ood} mols', flush=True)

# 7. Write unified benchmark parquet & CSV files
bench_specs_df = pd.concat(BENCH_SPECS, ignore_index=True)
if 'spectrum_id' not in bench_specs_df.columns:
    bench_specs_df['spectrum_id'] = [f'BS_{i:06d}' for i in range(len(bench_specs_df))]
BENCH_TEST_PQ = WORK / 'test.parquet'
bench_specs_df.to_parquet(BENCH_TEST_PQ, index=False)

# Full Top-25 submission (all 4 splits for Cell 41 8-Arch)
sub_all_rows = [{'molecule_id': m, 'smiles': ';'.join(d['top25'])} for m, d in BENCH_META.items()]
BENCH_SUB_ALL = WORK / 'sub_top25_all.csv'
pd.DataFrame(sub_all_rows).to_csv(BENCH_SUB_ALL, index=False)

# e160 subset (`REM` + `SF` + `OOD` -> ~469 mols, ~12-15 min GPU with full ICEBERG/GLACIER + V10/V9/CP/V11)
E160_DIR = WORK / 'e160_work'
E160_DIR.mkdir(parents=True, exist_ok=True)
e160_mids = [m for m, d in BENCH_META.items() if d['split'] in ('REM', 'SF', 'OOD')]
pd.DataFrame([{'molecule_id': m, 'smiles': ';'.join(BENCH_META[m]['top25'])} for m in e160_mids]).to_csv(E160_DIR / 'submission.csv', index=False)
pd.DataFrame([{'molecule_id': m, 'library_max': 0.0} for m in e160_mids]).to_parquet(E160_DIR / 'frozen_candidate_evidence.parquet', index=False)
bench_specs_df[bench_specs_df['molecule_id'].isin(set(e160_mids))].to_parquet(E160_DIR / 'test.parquet', index=False)

# Plan R1 Recall-Expansion table for REMOVED (`[top25[:5] anchors + up to 20 outsiders]`, exact K=25)
exp_rows = []
for m, d in BENCH_META.items():
    if d['split'] == 'REM' and d['outsiders']:
        anchors = d['top25'][:5]
        slots = list(anchors) + list(d['outsiders'][:(25 - len(anchors))])
        used = set(slots)
        for s in d['top25'][len(anchors):]:
            if len(slots) >= 25:
                break
            if s not in used:
                used.add(s)
                slots.append(s)
        exp_rows.append({'molecule_id': m, 'smiles': ';'.join(slots[:25])})
BENCH_SUB_EXP = WORK / 'sub_rem_expand.csv'
pd.DataFrame(exp_rows).to_csv(BENCH_SUB_EXP, index=False)

# ===== REPORT 1: EXACT RECALL & ERROR ANATOMY =====
print('\n' + '=' * 95)
print('REPORT 1 — EXACT GROUND-TRUTH RECALL & ERROR ANATOMY (BEFORE ANY LATE-STAGE RERANKING)')
print('=' * 95)
def _rank_of_truth(cands, tk14):
    for i, s in enumerate(cands, 1):
        if canon_k14(s) == tk14:
            return i
    return 0

def _anat(label, mids):
    r1 = r25 = r625 = rout = rmiss = 0
    mrr_s = 0.0
    mrr_r25_oracle = 0.0
    for m in mids:
        d = BENCH_META[m]
        rk = _rank_of_truth(d['top25'], d['truth_k14'])
        if rk == 1:
            r1 += 1; mrr_s += 1.0; mrr_r25_oracle += 1.0
        elif 2 <= rk <= 5:
            r25 += 1; mrr_s += 1.0 / rk; mrr_r25_oracle += 0.5
        elif 6 <= rk <= 25:
            r625 += 1; mrr_s += 1.0 / rk; mrr_r25_oracle += 0.5
        else:
            rko = _rank_of_truth(d['outsiders'], d['truth_k14'])
            if rko > 0:
                rout += 1
            else:
                rmiss += 1
    n = max(1, len(mids))
    print(f'  {label:28s} | N={len(mids):3d} | BaseMRR={mrr_s/n:.5f} | KEEP1_Ceiling={mrr_r25_oracle/n:.5f} | R1={r1:3d} R2-5={r25:2d} R6-25={r625:2d} | OUTSIDERS(R26-60)={rout:2d} | Miss={rmiss:3d}')

rem_all = [m for m, d in BENCH_META.items() if d['split'] == 'REM']
_anat('REM ALL', rem_all)
_anat('REM lib<0.80 (active)', [m for m in rem_all if BENCH_META[m]['lib_max'] < 0.80])
_anat('REM POS-only & lib<0.80 (weak)', [m for m in rem_all if BENCH_META[m]['pos_only'] and BENCH_META[m]['lib_max'] < 0.80])
_anat('REM NEG/DUAL & lib<0.80', [m for m in rem_all if (not BENCH_META[m]['pos_only']) and BENCH_META[m]['lib_max'] < 0.80])
_anat('REM NO-REF (0 ext spectra)', [m for m in rem_all if BENCH_META[m]['no_ref']])
_anat('INPOOL ALL', [m for m, d in BENCH_META.items() if d['split'] == 'INP'])
_anat('SAME_FORMULA (timsTOF)', [m for m, d in BENCH_META.items() if d['split'] == 'SF'])
_anat('OOD_MB (MassBank zero-Enp)', [m for m, d in BENCH_META.items() if d['split'] == 'OOD'])
print(f'[Cell 1 done in {time.time() - BENCH_T0:.1f}s | expand_mols={len(exp_rows)}]', flush=True)
'''


CELL_4_DREAMS_CODE = r'''# ===== Cell 4: Optional `DreaMS` Scorer (15th Signal — Runs Automatically if 27th Dataset Attached) =====
DREAMS_STATE = {'available': False, 'diag': {}, 'nn_scores': {}, 'exact_hits': {}}

def _run_bench_dreams():
    t0 = time.time()
    req = ('embedding_model_state_dict.pt', 'MassSpecGym_DreaMS_embeddings.npy', 'MassSpecGym_DreaMS_meta.pkl', 'dreams_minimal_model.py')
    dreams_dir = None
    for ckpt in sorted(INPUT.rglob('embedding_model_state_dict.pt'), key=lambda p: len(str(p))):
        if all((ckpt.parent / f).is_file() for f in req):
            dreams_dir = ckpt.parent
            break
    if dreams_dir is None:
        print('[DreaMS] Dataset hengck23-dreams-enveda-casmi26 not attached (26-input mode): skipping cleanly.', flush=True)
        return

    import importlib.util, pickle
    import torch.nn.functional as F
    from rdkit.Chem import rdFingerprintGenerator

    dstr = str(dreams_dir)
    if dstr not in sys.path:
        sys.path.insert(0, dstr)
    spec = importlib.util.spec_from_file_location('dreams_minimal_model', str(dreams_dir / 'dreams_minimal_model.py'))
    dmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dmod)

    model = dmod.load_model(str(dreams_dir / 'embedding_model_state_dict.pt'), device=DEVICE)
    ref_emb = np.load(str(dreams_dir / 'MassSpecGym_DreaMS_embeddings.npy'), mmap_mode='r')
    with open(str(dreams_dir / 'MassSpecGym_DreaMS_meta.pkl'), 'rb') as f:
        ref_meta = pickle.load(f)

    # Deduplicate by unique molecule (`ik` in val_by_ik + OOD) so we embed each positive spectrum ONCE
    pos_rows = []
    pos_df = bench_specs_df[bench_specs_df['ionization_mode'].astype(str).str.lower().str.startswith('pos')].copy()
    # Embed only unique `(split_key, ik)` — for REM/INP/SF all share val_by_ik spectra!
    seen_ik_spec = set()
    per_ik = collections.Counter()
    for r in pos_df.itertuples(index=False):
        mid = str(r.molecule_id)
        ik = BENCH_META[mid]['ik']
        if per_ik[ik] >= 12:
            continue
        if (ik, round(float(r.precursor_mz), 4), str(r.adduct), len(r.ms2_mzs)) in seen_ik_spec:
            continue
        seen_ik_spec.add((ik, round(float(r.precursor_mz), 4), str(r.adduct), len(r.ms2_mzs)))
        per_ik[ik] += 1
        pos_rows.append(dict(ik=ik, precursor_mz=float(r.precursor_mz), adduct=str(r.adduct),
                             ms2_mzs=np.asarray(r.ms2_mzs, dtype=np.float32),
                             ms2_normalized_intensities=np.asarray(r.ms2_normalized_intensities, dtype=np.float32)))

    valid_rows, preproc = [], []
    for row in pos_rows:
        try:
            if len(row['ms2_mzs']) < 3 or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities']):
                continue
            preproc.append(dmod.preprocess_spectrum(row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz']))
            valid_rows.append(row)
        except Exception:
            continue

    embs = []
    with torch.inference_mode():
        for i in range(0, len(preproc), 128):
            bx = np.stack(preproc[i:i + 128])
            embs.append(np.asarray(dmod.embed_preprocessed(model, bx), dtype=np.float32))
    q_emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, 1024), dtype=np.float32)

    # Batched cosine KNN (top 30)
    k = 30
    q_all = F.normalize(torch.as_tensor(q_emb, dtype=torch.float32), dim=1)
    r_all = F.normalize(torch.as_tensor(ref_emb, dtype=torch.float32), dim=1)
    out_idx, out_sc = [], []
    for q0 in range(0, len(q_all), 512):
        q = q_all[q0:min(q0 + 512, len(q_all))].to(DEVICE)
        best_sc = torch.full((len(q), k), -float('inf'), dtype=torch.float32, device=DEVICE)
        best_ix = torch.full((len(q), k), -1, dtype=torch.long, device=DEVICE)
        for r0 in range(0, len(r_all), 16384):
            r = r_all[r0:min(r0 + 16384, len(r_all))].to(DEVICE)
            sim = q @ r.T
            sc, ix = torch.topk(sim, k=min(k, r.shape[0]), dim=1, largest=True, sorted=True)
            ix = ix + r0
            best_sc, order = torch.topk(torch.cat([best_sc, sc], dim=1), k=k, dim=1, largest=True, sorted=True)
            best_ix = torch.gather(torch.cat([best_ix, ix], dim=1), dim=1, index=order)
        out_idx.append(best_ix.cpu().numpy())
        out_sc.append(best_sc.cpu().numpy())
    idx = np.concatenate(out_idx, axis=0)
    sims = np.concatenate(out_sc, axis=0)
    del q_all, r_all, model
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()

    ref_ik = ref_meta['INCHIKEY']
    ref_smi = ref_meta['smiles']
    ref_pmz = np.asarray(ref_meta['precursor_mz'], dtype=np.float64)
    ref_add = ref_meta['adduct']

    # Aggregate hits per unique `ik`
    hits_by_ik = collections.defaultdict(list)
    for i, r in enumerate(valid_rows):
        ik = r['ik']
        qmz, qad = r['precursor_mz'], r['adduct']
        for j in range(idx.shape[1]):
            ri = int(idx[i, j])
            if ri < 0:
                continue
            rmz = float(ref_pmz[ri])
            ppm = abs(qmz - rmz) / max(qmz, 1e-6) * 1e6 if math.isfinite(rmz) else math.nan
            hits_by_ik[ik].append((float(sims[i, j]), float(ppm), str(ref_add[ri]) == qad, str(ref_ik[ri])[:14], str(ref_smi[ri])))

    # 1. Exact-mass precision diagnostic on enveda-np-examples (fixes Plan D1's molecule_id bug!)
    diag_tbl = {}
    for sim_t, ppm_t in [(0.75, 15.0), (0.80, 12.0), (0.85, 12.0), (0.88, 10.0), (0.90, 10.0)]:
        n_hit = n_ok = n_hit_noref = n_ok_noref = 0
        for ik in val_iks:
            hs = [h for h in hits_by_ik.get(ik, []) if h[2] and math.isfinite(h[1]) and h[1] <= ppm_t and h[0] >= sim_t]
            if not hs:
                continue
            best = max(hs, key=lambda h: (h[0], -h[1]))
            tk = BENCH_META.get(f'REM_{ik}', BENCH_META.get(f'INP_{ik}', {})).get('truth_k14', ik[:14])
            no_ref = not bool((panel_diff.get(ik) or {}).get('reference_spectrum_elsewhere', True))
            n_hit += 1
            n_ok += int(best[3] == tk)
            if no_ref:
                n_hit_noref += 1
                n_ok_noref += int(best[3] == tk)
        diag_tbl[f'sim>={sim_t}_ppm<={int(ppm_t)}'] = dict(
            all_hits=n_hit, all_prec=round(n_ok / max(1, n_hit), 4),
            noref_hits=n_hit_noref, noref_prec=round(n_ok_noref / max(1, n_hit_noref), 4),
        )
    DREAMS_STATE['diag'] = diag_tbl
    DREAMS_STATE['exact_hits'] = {ik: hits_by_ik.get(ik, []) for ik in set(d['ik'] for d in BENCH_META.values())}

    # 2. Compute DreaMS-NN Tanimoto scores (BOTH raw AND zero-leakage excluding identical truth_k14 in MassSpecGym!)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}
    def get_fp(s):
        if s not in fp_cache:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fp_cache[s] = fpgen.GetFingerprint(m) if m is not None else None
            except Exception:
                fp_cache[s] = None
        return fp_cache[s]

    nn_raw, nn_clean = {}, {}
    for mid, d in BENCH_META.items():
        ik = d['ik']
        tk = d['truth_k14']
        hs = hits_by_ik.get(ik) or []
        if not hs:
            continue
        for mode_clean, out_dict in [(False, nn_raw), (True, nn_clean)]:
            nb_best = {}
            for sm, ppm, adm, rk, rs in hs:
                if sm <= 0.45 or not rs or ';' in rs:
                    continue
                if mode_clean and rk == tk:
                    continue
                if rs not in nb_best or sm > nb_best[rs]:
                    nb_best[rs] = sm
            nb_fps, nb_ws = [], []
            for rs, sm in sorted(nb_best.items(), key=lambda kv: -kv[1])[:30]:
                rfp = get_fp(rs)
                if rfp is not None:
                    nb_fps.append(rfp)
                    nb_ws.append((sm - 0.45) ** 3.0)
            wsum = float(sum(nb_ws))
            if not nb_fps or wsum < 0.05:
                continue
            w_arr = np.asarray(nb_ws, dtype=np.float64) / wsum
            sc_d = {}
            for s in d['top25']:
                cfp = get_fp(s)
                if cfp is not None:
                    ts = np.asarray(DataStructs.BulkTanimotoSimilarity(cfp, nb_fps), dtype=np.float64)
                    sc_d[s] = float(np.dot(ts, w_arr))
            if len(sc_d) >= 2:
                out_dict[mid] = sc_d

    DREAMS_STATE['available'] = True
    DREAMS_STATE['nn_raw'] = nn_raw
    DREAMS_STATE['nn_clean'] = nn_clean
    print(f'[DreaMS] Scored {len(valid_rows)} pos specs | nn_raw={len(nn_raw)} mols | nn_clean={len(nn_clean)} mols in {time.time()-t0:.1f}s', flush=True)

try:
    _run_bench_dreams()
except Exception:
    traceback.print_exc()
    print('[DreaMS] Warning: DreaMS step failed; continuing to full 14-model report.', flush=True)
'''


CELL_5_REPORT_CODE = r'''# ===== Cell 5: GRANDMASTER DIAGNOSTIC & OPTIMIZATION REPORT (REPORTS 2–6) =====
def _z_arr(vals):
    a = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(a)
    if int(ok.sum()) < 2:
        return np.zeros_like(a), False
    sd = float(np.std(a[ok]))
    if sd < 1e-9:
        return np.zeros_like(a), False
    mu = float(np.mean(a[ok]))
    return np.where(ok, (a - mu) / sd, 0.0), True

def _z_dict_arr(cands, d):
    if not isinstance(d, dict):
        return np.zeros(len(cands), dtype=np.float64), False
    vals = [float(d[s]) if (s in d and d[s] is not None and math.isfinite(float(d[s]))) else math.nan for s in cands]
    return _z_arr(vals)

def _rrf_mat(mat, k_rrf=4.0):
    K, M = mat.shape
    out = np.zeros(K, dtype=np.float64)
    for j in range(M):
        col = mat[:, j]
        order = np.argsort(-col, kind='stable')
        rk = np.empty(K, dtype=np.float64)
        rk[order] = np.arange(1, K + 1, dtype=np.float64)
        out += 1.0 / (k_rrf + rk)
    z, _ = _z_arr(out)
    return z

def _mrr_and_top1(order_by_mid, mids):
    rrs, t1s = [], []
    for m in mids:
        d = BENCH_META[m]
        cands = order_by_mid.get(m, d['top25'])
        rk = _rank_of_truth(cands[:25], d['truth_k14'])
        rrs.append(1.0 / rk if 1 <= rk <= 25 else 0.0)
        t1s.append(1.0 if rk == 1 else 0.0)
    return float(np.mean(rrs)) if rrs else 0.0, 100.0 * float(np.mean(t1s)) if t1s else 0.0

def _compare_orders(base_map, new_map, mids):
    b_mrr, b_t1 = _mrr_and_top1(base_map, mids)
    n_mrr, n_t1 = _mrr_and_top1(new_map, mids)
    wins = losses = 0
    diffs = []
    for m in mids:
        tk = BENCH_META[m]['truth_k14']
        r0 = _rank_of_truth(base_map.get(m, BENCH_META[m]['top25'])[:25], tk)
        r1 = _rank_of_truth(new_map.get(m, BENCH_META[m]['top25'])[:25], tk)
        v0 = 1.0 / r0 if 1 <= r0 <= 25 else 0.0
        v1 = 1.0 / r1 if 1 <= r1 <= 25 else 0.0
        if v1 > v0 + 1e-12:
            wins += 1
            diffs.append((v1 - v0, m, r0, r1))
        elif v1 < v0 - 1e-12:
            losses += 1
            diffs.append((v1 - v0, m, r0, r1))
    return n_mrr, n_mrr - b_mrr, n_t1, wins, losses, diffs

# Collect post-e160 base orders (exact input to Cell 41 in 0.532!)
E160_BASE_ORDER = {m: list(d['top25']) for m, d in BENCH_META.items()}
if (E160_DIR / 'submission.csv').is_file():
    _e160_df = pd.read_csv(E160_DIR / 'submission.csv', dtype=str, keep_default_na=False)
    for r in _e160_df.itertuples(index=False):
        E160_BASE_ORDER[str(r.molecule_id)] = [t.strip() for t in str(r.smiles).split(';') if t.strip()][:25]

RAW_BASE_ORDER = {m: list(d['top25']) for m, d in BENCH_META.items()}

rem_all = [m for m, d in BENCH_META.items() if d['split'] == 'REM']
rem_pos = [m for m in rem_all if BENCH_META[m]['pos_only'] and BENCH_META[m]['lib_max'] < 0.80]
rem_neg = [m for m in rem_all if (not BENCH_META[m]['pos_only']) and BENCH_META[m]['lib_max'] < 0.80]
rem_noref = [m for m in rem_all if BENCH_META[m]['no_ref']]
inp_all = [m for m, d in BENCH_META.items() if d['split'] == 'INP']
sf_all = [m for m, d in BENCH_META.items() if d['split'] == 'SF']
ood_all = [m for m, d in BENCH_META.items() if d['split'] == 'OOD']

COS_NAMES = ['em_fpformer', 'specconv', 'cross_attn', 'isoset_crossattn', 'molgraph_2d', 'atompeak_bridge', 'fragdiff_emformer', 'fragdiff_bridge']
COS_W_ORIG = {'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
              'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10}
JN4_W_ORIG = [('v10', 0.48), ('v9', 0.22), ('cp', 0.16), ('v11', 0.14)]

E160_S = globals().get('_C2_E160_STATE') or {}
JN4_SRC = {'v10': E160_S.get('_v10_out') or {}, 'v9': E160_S.get('_v9_out') or {},
           'cp': E160_S.get('_cp_out') or {}, 'v11': E160_S.get('_v11_out') or {},
           'ice': E160_S.get('_ice_out') or {}, 'gl': E160_S.get('_gl_out') or {}}

# Helper to get raw score dict of any model for a molecule
def _get_model_dict(mname, mid):
    if mname in COS_NAMES:
        return ((NEON_TOP25_MOLS.get(mid) or {}).get('self_models') or {}).get(mname)
    if mname in JN4_SRC:
        return JN4_SRC[mname].get(mid)
    if mname == 'dreams_clean':
        return (DREAMS_STATE.get('nn_clean') or {}).get(mid)
    if mname == 'dreams_raw':
        return (DREAMS_STATE.get('nn_raw') or {}).get(mid)
    return None

# ===== REPORT 2: INDIVIDUAL MODEL LEADERBOARD & CORRELATION MATRIX =====
print('\n' + '=' * 108)
print('REPORT 2 — ALL INDIVIDUAL MODELS STANDALONE LEADERBOARD ON REAL ENVEDA timsTOF + OOD (SHARED FULL-LIST MRR@25)')
print('=' * 108)
all_mnames = COS_NAMES + ['v10', 'v9', 'cp', 'v11', 'ice', 'gl'] + (['dreams_clean', 'dreams_raw'] if DREAMS_STATE.get('available') else [])
print(f'  {"Model":20s} | {"REM_ALL":>8s} {"REM_POS":>8s} {"REM_NEG":>8s} {"NO_REF":>8s} | {"SAME_F":>8s} {"OOD_MB":>8s} | {"R2-25_ΔREM":>10s}')
print('-' * 108)

def _standalone_mrr(mname, mids):
    rrs = []
    for m in mids:
        cands = E160_BASE_ORDER[m]
        sc_d = _get_model_dict(mname, m)
        z, ok = _z_dict_arr(cands, sc_d)
        if not ok:
            continue
        order = np.argsort(-z, kind='stable')
        rk = _rank_of_truth([cands[i] for i in order], BENCH_META[m]['truth_k14'])
        rrs.append(1.0 / rk if 1 <= rk <= 25 else 0.0)
    return float(np.mean(rrs)) if rrs else float('nan'), len(rrs)

def _r225_single_delta(mname, mids, w_log=0.31):
    base_mrr, _ = _mrr_and_top1(E160_BASE_ORDER, mids)
    new_ord = {}
    for m in mids:
        cands = E160_BASE_ORDER[m]
        z, ok = _z_dict_arr(cands, _get_model_dict(mname, m))
        if not ok or len(cands) < 3:
            new_ord[m] = cands
            continue
        ix = np.arange(len(cands), dtype=np.float64)
        sc = -np.log1p(ix) + w_log * z
        ord_i = [0] + [int(1 + x) for x in np.argsort(-sc[1:], kind='stable')]
        new_ord[m] = [cands[i] for i in ord_i]
    n_mrr, _ = _mrr_and_top1(new_ord, mids)
    return n_mrr - base_mrr

rep2_json = {}
for mn in all_mnames:
    m_all, n_a = _standalone_mrr(mn, rem_all)
    m_pos, _ = _standalone_mrr(mn, rem_pos)
    m_neg, _ = _standalone_mrr(mn, rem_neg)
    m_nr, _ = _standalone_mrr(mn, rem_noref)
    m_sf, _ = _standalone_mrr(mn, sf_all)
    m_ood, _ = _standalone_mrr(mn, ood_all)
    d_r25 = _r225_single_delta(mn, rem_all, w_log=0.31)
    fmt = lambda x: f'{x:8.4f}' if math.isfinite(x) else '     N/A'
    print(f'  {mn:20s} | {fmt(m_all)} {fmt(m_pos)} {fmt(m_neg)} {fmt(m_nr)} | {fmt(m_sf)} {fmt(m_ood)} | {d_r25:+10.5f} (n={n_a})')
    rep2_json[mn] = dict(rem_all=m_all, rem_pos=m_pos, rem_neg=m_neg, no_ref=m_nr, sf=m_sf, ood=m_ood, d_r25=d_r25, n=n_a)

# Pairwise correlation among top paradigms on SAME_FORMULA
corr_models = ['em_fpformer', 'specconv', 'cross_attn', 'atompeak_bridge', 'fragdiff_emformer', 'v10', 'v11', 'ice', 'gl']
if DREAMS_STATE.get('available'):
    corr_models.append('dreams_clean')
vecs = {}
for mn in corr_models:
    parts = []
    for m in sf_all:
        z, ok = _z_dict_arr(E160_BASE_ORDER[m], _get_model_dict(mn, m))
        parts.append(z if ok else np.full(len(E160_BASE_ORDER[m]), np.nan))
    vecs[mn] = np.concatenate(parts)
print('\n[Correlation Matrix on 155 Real timsTOF Same-Formula Isomers]:')
corr_df = pd.DataFrame(index=corr_models, columns=corr_models, dtype=float)
for a in corr_models:
    for b in corr_models:
        ok = np.isfinite(vecs[a]) & np.isfinite(vecs[b])
        corr_df.loc[a, b] = round(float(np.corrcoef(vecs[a][ok], vecs[b][ok])[0, 1]), 3) if int(ok.sum()) > 10 else np.nan
print(corr_df.to_string())

# ===== REPORT 3: 12-ARCH (`KEEP1=True`) REAL OPTIMIZATION SWEEP =====
def _eval_12arch(mids, w_log=0.31, alpha_jn=0.45, rrf_alpha=0.25, cos_w=None, jn_w=None,
                 w_ig_samef=0.0, w_dreams=0.0, dreams_key='dreams_clean', keep1=True):
    cos_w = dict(COS_W_ORIG) if cos_w is None else dict(cos_w)
    jn_w = list(JN4_W_ORIG) if jn_w is None else list(jn_w)
    out = {}
    for m in mids:
        cands = E160_BASE_ORDER[m]
        K = len(cands)
        if K < 3:
            out[m] = cands; continue
        # 8 cosmorin
        c_cols, c_lin, c_wsum = [], np.zeros(K, dtype=np.float64), 0.0
        for nm, w in cos_w.items():
            if w <= 0:
                continue
            z, ok = _z_dict_arr(cands, _get_model_dict(nm, m))
            if ok:
                c_cols.append(z); c_lin += w * z; c_wsum += w
        if c_wsum <= 0:
            out[m] = cands; continue
        sig_self, _ = _z_arr(c_lin / c_wsum)
        # 4 jn4
        j_cols, j_lin, j_wsum = [], np.zeros(K, dtype=np.float64), 0.0
        for nm, w in jn_w:
            if w <= 0:
                continue
            z, ok = _z_dict_arr(cands, _get_model_dict(nm, m))
            if ok:
                j_cols.append(z); j_lin += w * z; j_wsum += w
        if j_wsum > 0 and alpha_jn > 0:
            jn4_z, _ = _z_arr(j_lin / j_wsum)
            lin = (1.0 - alpha_jn) * sig_self + alpha_jn * jn4_z
            mat = np.stack(c_cols + j_cols, axis=1)
        else:
            lin = sig_self
            mat = np.stack(c_cols, axis=1)
        z_lin, _ = _z_arr(lin)
        sig = _z_arr((1.0 - rrf_alpha) * z_lin + rrf_alpha * _rrf_mat(mat, 4.0))[0] if rrf_alpha > 0 else z_lin

        # Optional DreaMS-NN fused INSIDE sig_13 (proper scale!)
        if w_dreams > 0 and DREAMS_STATE.get('available'):
            zd, okd = _z_dict_arr(cands, _get_model_dict(dreams_key, m))
            if okd:
                sig, _ = _z_arr((1.0 - w_dreams) * sig + w_dreams * zd)

        # Optional Same-Formula-Only ICE/GL refinement (NEVER dilutes cross-formula!)
        if w_ig_samef > 0:
            zi, oki = _z_dict_arr(cands, _get_model_dict('ice', m))
            zg, okg = _z_dict_arr(cands, _get_model_dict('gl', m))
            if oki or okg:
                # Only apply among candidates sharing formula with at least 1 other candidate scored by ICE/GL
                ig_raw = np.zeros(K, dtype=np.float64)
                ig_cnt = np.zeros(K, dtype=np.float64)
                for src_k in ('ice', 'gl'):
                    d_ig = _get_model_dict(src_k, m) or {}
                    arr = np.array([float(d_ig[s]) if (s in d_ig and d_ig[s] is not None and math.isfinite(float(d_ig[s]))) else math.nan for s in cands])
                    ok_ig = np.isfinite(arr)
                    if int(ok_ig.sum()) >= 2:
                        sd = float(np.std(arr[ok_ig]))
                        if sd > 1e-9:
                            mu = float(np.mean(arr[ok_ig]))
                            ig_raw[ok_ig] += (arr[ok_ig] - mu) / sd
                            ig_cnt[ok_ig] += 1.0
                has_ig = ig_cnt > 0
                if int(has_ig.sum()) >= 2:
                    ig_z = np.where(has_ig, ig_raw / np.maximum(ig_cnt, 1.0), 0.0)
                    sig = sig + w_ig_samef * ig_z

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + w_log * sig
        if keep1:
            order = [0] + [int(1 + x) for x in np.argsort(-sc[1:], kind='stable')]
        else:
            order = [int(x) for x in np.argsort(-sc, kind='stable')]
        out[m] = [cands[i] for i in order]
    return out

BASE_532_REM = _eval_12arch(rem_all)
BASE_532_INP = _eval_12arch(inp_all)
BASE_532_SF  = _eval_12arch(sf_all)
BASE_532_OOD = _eval_12arch(ood_all)

print('\n' + '=' * 114)
print('REPORT 3 — 12-ARCH (`KEEP1=True`) OPTIMIZATION SWEEP VS EXACT `0.532` (w_log=0.31, alpha_jn=0.45, rrf=0.25)')
print('=' * 114)
print(f'  {"Config":44s} | {"REM_ALL Δ":>10s} {"(+/-)":>8s} | {"NO_REF Δ":>9s} | {"INPOOL Δ":>9s} | {"SAME_F Δ":>9s} | {"OOD_MB Δ":>9s}')
print('-' * 114)

# Reference rows: Raw Engine-1 & Post-e160 vs Exact 0.532
for lbl, r_m, i_m, s_m, o_m in [
    ('Raw Engine-1 (before e160 & Cell 41)', RAW_BASE_ORDER, RAW_BASE_ORDER, RAW_BASE_ORDER, RAW_BASE_ORDER),
    ('Post-e160 (before Cell 41)', E160_BASE_ORDER, E160_BASE_ORDER, E160_BASE_ORDER, E160_BASE_ORDER),
    ('EXACT 0.532 (12-Arch w=0.31 a=0.45 rrf=0.25)', BASE_532_REM, BASE_532_INP, BASE_532_SF, BASE_532_OOD),
]:
    mr, dr, _, w, l, _ = _compare_orders(BASE_532_REM, r_m, rem_all)
    _, dnr, _, _, _, _ = _compare_orders(BASE_532_REM, r_m, rem_noref)
    _, di, _, _, _, _ = _compare_orders(BASE_532_INP, i_m, inp_all)
    _, ds, _, _, _, _ = _compare_orders(BASE_532_SF, s_m, sf_all)
    _, do, _, _, _, _ = _compare_orders(BASE_532_OOD, o_m, ood_all)
    print(f'  {lbl:44s} | {mr:.5f}({dr:+.4f}) {f"+{w}/-{l}":>8s} | {dnr:+9.5f} | {di:+9.5f} | {ds:+9.5f} | {do:+9.5f}')

print('-' * 114)
sweep_cfgs = [
    ('w_log=0.20 (more conservative)', dict(w_log=0.20)),
    ('w_log=0.42 (stronger 12-Arch)', dict(w_log=0.42)),
    ('w_log=0.55 (bold 12-Arch)', dict(w_log=0.55)),
    ('w_log=0.70 (very bold 12-Arch)', dict(w_log=0.70)),
    ('alpha_jn=0.25 (more cosmorin 75/25)', dict(alpha_jn=0.25)),
    ('alpha_jn=0.35 (65/35)', dict(alpha_jn=0.35)),
    ('alpha_jn=0.55 (45/55 more jn4)', dict(alpha_jn=0.55)),
    ('alpha_jn=0.00 (pure 8 cosmorin)', dict(alpha_jn=0.00)),
    ('rrf_alpha=0.00 (pure z-linear)', dict(rrf_alpha=0.00)),
    ('rrf_alpha=0.40 (more RRF)', dict(rrf_alpha=0.40)),
    ('SameF ICE/GL +0.15 (NO crossF dilution)', dict(w_ig_samef=0.15)),
    ('SameF ICE/GL +0.25 (NO crossF dilution)', dict(w_ig_samef=0.25)),
    ('SameF ICE/GL +0.40 (NO crossF dilution)', dict(w_ig_samef=0.40)),
    ('w_log=0.50 + SameF ICE/GL +0.25', dict(w_log=0.50, w_ig_samef=0.25)),
]
if DREAMS_STATE.get('available'):
    sweep_cfgs += [
        ('DreaMS-NN CLEAN w=0.08 in sig_13', dict(w_dreams=0.08, dreams_key='dreams_clean')),
        ('DreaMS-NN CLEAN w=0.15 in sig_13', dict(w_dreams=0.15, dreams_key='dreams_clean')),
        ('DreaMS-NN CLEAN w=0.22 in sig_13', dict(w_dreams=0.22, dreams_key='dreams_clean')),
        ('DreaMS-NN RAW   w=0.15 in sig_13', dict(w_dreams=0.15, dreams_key='dreams_raw')),
    ]

rep3_json = {}
for lbl, kw in sweep_cfgs:
    r_m = _eval_12arch(rem_all, **kw)
    i_m = _eval_12arch(inp_all, **kw)
    s_m = _eval_12arch(sf_all, **kw)
    o_m = _eval_12arch(ood_all, **kw)
    mr, dr, _, w, l, _ = _compare_orders(BASE_532_REM, r_m, rem_all)
    _, dnr, _, _, _, _ = _compare_orders(BASE_532_REM, r_m, rem_noref)
    _, di, _, _, _, _ = _compare_orders(BASE_532_INP, i_m, inp_all)
    _, ds, _, _, _, _ = _compare_orders(BASE_532_SF, s_m, sf_all)
    _, do, _, _, _, _ = _compare_orders(BASE_532_OOD, o_m, ood_all)
    print(f'  {lbl:44s} | {mr:.5f}({dr:+.4f}) {f"+{w}/-{l}":>8s} | {dnr:+9.5f} | {di:+9.5f} | {ds:+9.5f} | {do:+9.5f}')
    rep3_json[lbl] = dict(rem_mrr=mr, d_rem=dr, wins=w, losses=l, d_noref=dnr, d_inp=di, d_sf=ds, d_ood=do)

# ===== REPORT 4: CLEAN `PLAN R1` RECALL EXPANSION AUDIT (ZERO VT0 BUG!) =====
print('\n' + '=' * 108)
print('REPORT 4 — CLEAN PLAN R1 RECALL EXPANSION AUDIT (`REMOVED` Top-25 + Outsiders R26-60, STRICT KEEP1=True)')
print('=' * 108)
def _eval_r1_expand(bonuses, tail_only=False):
    out = {}
    for m in rem_all:
        base_top = BASE_532_REM[m]
        d = BENCH_META[m]
        exp_d = (NEON_EXP_MOLS.get(m) or {}).get('sig_12') or (NEON_EXP_MOLS.get(m) or {}).get('sig_self')
        if not d['outsiders'] or not exp_d:
            out[m] = base_top
            continue
        lead = base_top[0]
        if tail_only:
            # Keep Ranks 1..5 100% locked; fill Ranks 6..25 by 8-Arch score of outsiders + old R6..25
            keep5 = base_top[:5]
            used = set(keep5)
            pool = [(float(exp_d.get(s, -3.0)), s) for s in d['outsiders'] if s not in used]
            pool.sort(key=lambda t: -t[0])
            tail = [s for _, s in pool] + [s for s in base_top[5:] if s not in used]
            out[m] = (keep5 + tail)[:25]
        else:
            anchors_tail = base_top[1:5]
            scored = []
            for idx0, s in enumerate(anchors_tail, start=1):
                bs = float(exp_d.get(s, -2.0))
                if not math.isfinite(bs): bs = -2.0
                scored.append((bs + float(bonuses.get(idx0, 0.0)), 0, idx0, s))
            for f_i, s in enumerate(d['outsiders']):
                fs = float(exp_d.get(s, math.nan))
                if math.isfinite(fs):
                    scored.append((fs, 1, f_i, s))
            scored.sort(key=lambda t: (-t[0], t[1], t[2]))
            merged_tail, used = [], {lead}
            for _, _, _, s in scored:
                if s not in used:
                    used.add(s); merged_tail.append(s)
                    if len(merged_tail) >= 24: break
            for s in base_top[5:]:
                if len(merged_tail) >= 24: break
                if s not in used:
                    used.add(s); merged_tail.append(s)
            out[m] = [lead] + merged_tail[:24]
    return out

r1_cfgs = [
    ('R1-TailOnly (R1-5 locked, outsiders R6-25)', {}, True),
    ('R1-Strict   (bonus +0.60/+0.35/+0.20/+0.10)', {1: 0.60, 2: 0.35, 3: 0.20, 4: 0.10}, False),
    ('R1-Orig     (bonus +0.35/+0.20/+0.10/+0.05)', {1: 0.35, 2: 0.20, 3: 0.10, 4: 0.05}, False),
    ('R1-Light    (bonus +0.15/+0.08/+0.03/+0.00)', {1: 0.15, 2: 0.08, 3: 0.03, 4: 0.00}, False),
    ('R1-Pure8A   (bonus 0.0, pure 8-Arch R2-25)', {1: 0.00, 2: 0.00, 3: 0.00, 4: 0.00}, False),
]
best_r1_diffs = []
for lbl, bn, to in r1_cfgs:
    r_m = _eval_r1_expand(bn, tail_only=to)
    mr, dr, _, w, l, diffs = _compare_orders(BASE_532_REM, r_m, rem_all)
    _, dpos, _, wp, lp, _ = _compare_orders(BASE_532_REM, r_m, rem_pos)
    _, dnr, _, wnr, lnr, _ = _compare_orders(BASE_532_REM, r_m, rem_noref)
    n_rescued_new = sum(1 for dv, m, r0, r1 in diffs if r0 == 0 and 1 <= r1 <= 25)
    print(f'  {lbl:44s} | ALL={mr:.5f} ({dr:+.5f}, +{w}/-{l}, rescued_new={n_rescued_new}) | POS_weak={dpos:+.5f}(+{wp}/-{lp}) | NOREF={dnr:+.5f}')
    if lbl.startswith('R1-Orig'):
        best_r1_diffs = sorted(diffs, key=lambda t: -abs(t[0]))[:10]
if best_r1_diffs:
    print('  [Top molecule diffs for R1-Orig (delta, mid, old_rank -> new_rank)]:')
    for dv, m, r0, r1 in best_r1_diffs:
        print(f'     {m:22s}: {r0:2d} -> {r1:2d} ({dv:+.4f}) | pos_only={BENCH_META[m]["pos_only"]} no_ref={BENCH_META[m]["no_ref"]}')

# ===== REPORT 5: DreaMS REAL timsTOF PRECISION AUDIT =====
print('\n' + '=' * 108)
print('REPORT 5 — DreaMS EXACT-MASS CROSS-INSTRUMENT PRECISION ON REAL ENVEDA timsTOF (250 mols)')
print('=' * 108)
if DREAMS_STATE.get('available'):
    for k, v in DREAMS_STATE['diag'].items():
        print(f'  {k:22s} | ALL_250: hits={v["all_hits"]:3d}, prec={v["all_prec"]*100:5.1f}% | NO_REF_ONLY: hits={v["noref_hits"]:3d}, prec={v["noref_prec"]*100:5.1f}%')
else:
    print('  (DreaMS dataset not attached — 26-input mode)')

# ===== REPORT 6: RANK-1 SWAP POST-MORTEM (WHY PLAN R2 LOST -0.002) =====
print('\n' + '=' * 108)
print('REPORT 6 — RANK-1 SWAP PRECISION POST-MORTEM ON REAL timsTOF (WHY RANK-1 SWAPS LOSE ON LB)')
print('=' * 108)
for grp_lbl, grp_mids in [('REM_ALL', rem_all), ('REM_POS (weak)', rem_pos), ('REM_NEG (nonweak)', rem_neg), ('OOD_MB', ood_all)]:
    for dz_t in [0.35, 0.55, 0.80, 1.10]:
        sw_ok = sw_bad = sw_neutral = 0
        for m in grp_mids:
            cands = BASE_532_REM.get(m, BASE_532_OOD.get(m, BENCH_META[m]['top25']))
            md = NEON_TOP25_MOLS.get(m) or {}
            s12 = md.get('sig_12') or md.get('sig_self') or {}
            if not s12 or len(cands) < 2:
                continue
            lead = cands[0]
            fl = mol_formula(lead)
            lsc = float(s12.get(lead, math.nan))
            if not math.isfinite(lsc):
                continue
            # Best same-formula challenger
            best_c, best_dz = None, -1e9
            for c in cands[1:]:
                if mol_formula(c) != fl:
                    continue
                dz = float(s12.get(c, math.nan)) - lsc
                if math.isfinite(dz) and dz > best_dz:
                    best_dz, best_c = dz, c
            if best_c is not None and best_dz >= dz_t:
                tk = BENCH_META[m]['truth_k14']
                kl, kc = canon_k14(lead), canon_k14(best_c)
                if kc == tk: sw_ok += 1
                elif kl == tk: sw_bad += 1
                else: sw_neutral += 1
        tot_act = sw_ok + sw_bad
        prec = (100.0 * sw_ok / tot_act) if tot_act else float('nan')
        print(f'  {grp_lbl:18s} | dz_12>={dz_t:.2f} | fired={sw_ok+sw_bad+sw_neutral:2d} | TRUE={sw_ok:2d} FALSE={sw_bad:2d} neutral={sw_neutral:2d} | active_prec={prec:5.1f}% | net={sw_ok - sw_bad:+d}')

# Save full JSON report
full_rep = dict(rep2=rep2_json, rep3=rep3_json, dreams_diag=DREAMS_STATE.get('diag'), elapsed_s=round(time.time() - BENCH_T0, 1))
(WORK / 'debug_benchmark_report.json').write_text(json.dumps(full_rep, indent=2, default=str), encoding='utf-8')
print(f'\n[ALL DONE] Total Debug Benchmark runtime: {(time.time() - BENCH_T0)/60:.1f} min | Report saved to {WORK / "debug_benchmark_report.json"}', flush=True)
'''


def build_debug_notebook():
    nb_532 = json.loads(SRC_532.read_text(encoding='utf-8'))

    # Pack exact Cell 37 (e160) into Cell 2 runner
    e160_fn_src = extract_cell37_e160_source(nb_532)
    e160_z = base64.b64encode(zlib.compress(e160_fn_src.encode('utf-8'), 9)).decode('ascii')
    e160_sha = hashlib.sha256(e160_fn_src.encode('utf-8')).hexdigest()
    cell2_code = (
        "# ===== Cell 2: Run EXACT 0.532 Cell 37 (`e160`: V10, V9, CP, V11, ICEBERG, GLACIER) on Benchmark =====\n"
        "import base64 as _b_b64, zlib as _b_z, hashlib as _b_h\n"
        f"_E160_FN_Z = {e160_z!r}\n"
        "_e160_body = _b_z.decompress(_b_b64.b64decode(_E160_FN_Z))\n"
        f"assert _b_h.sha256(_e160_body).hexdigest() == {e160_sha!r}\n"
        "exec(compile(_e160_body.decode('utf-8'), 'bench_e160_exact.py', 'exec'), globals())\n\n"
        "_t_e160 = time.time()\n"
        "ROOT = E160_DIR\n"
        "COMP = E160_DIR\n"
        "IS_RERUN = True\n"
        "NB_T0 = time.time()\n"
        "LIB_MAX = {}\n"
        "print(f'[Bench e160] Starting 6-model scoring on {len(e160_mids)} benchmark molecules (REM+SF+OOD)...', flush=True)\n"
        "_run_e143()\n"
        "print(f'[Bench e160] Finished in {(time.time() - _t_e160)/60:.1f} min', flush=True)\n"
    )
    ast.parse(cell2_code)

    # Pack exact Cell 41 (`neon17_12arch_fdb`) into Cell 3 runner
    n17_src = extract_cell41_neon17_source(nb_532)
    n17_b85 = base64.b85encode(lzma.compress(n17_src.encode('utf-8'))).decode('ascii')
    n17_sha = hashlib.sha256(n17_src.encode('utf-8')).hexdigest()
    cell3_code = (
        "# ===== Cell 3: Run EXACT 0.532 Cell 41 (`8 cosmorin SOTA Models`) on Top-25 + Plan R1 Outsiders =====\n"
        "import base64 as _n_b64, lzma as _n_lz, hashlib as _n_h\n"
        f"_N17_B85 = {n17_b85!r}\n"
        "_n17_body = _n_lz.decompress(_n_b64.b85decode(_N17_B85))\n"
        f"assert _n_h.sha256(_n17_body).hexdigest() == {n17_sha!r}\n"
        "exec(compile(_n17_body.decode('utf-8'), 'bench_neon17_exact.py', 'exec'), globals())\n\n"
        "# Build post-e160 Top-25 CSV for all 4 benchmark splits (using e160 output on REM/SF/OOD + raw on INP)\n"
        "_post_e160_map = {}\n"
        "if (E160_DIR / 'submission.csv').is_file():\n"
        "    _edf = pd.read_csv(E160_DIR / 'submission.csv', dtype=str, keep_default_na=False)\n"
        "    _post_e160_map = dict(zip(_edf['molecule_id'].astype(str), _edf['smiles'].astype(str)))\n"
        "_sub_c41_rows = [{'molecule_id': m, 'smiles': _post_e160_map.get(m, ';'.join(d['top25']))} for m, d in BENCH_META.items()]\n"
        "N17_TOP_DIR = WORK / 'n17_top25'\n"
        "N17_TOP_DIR.mkdir(parents=True, exist_ok=True)\n"
        "pd.DataFrame(_sub_c41_rows).to_csv(N17_TOP_DIR / 'sub.csv', index=False)\n\n"
        "_c2s = globals().get('_C2_E160_STATE') or {}\n"
        "_jn4_bench = {'v10': _c2s.get('_v10_out') or {}, 'v9': _c2s.get('_v9_out') or {}, 'cp': _c2s.get('_cp_out') or {}, 'v11': _c2s.get('_v11_out') or {}}\n"
        "_t_n17 = time.time()\n"
        "_aud_top = run_neon17_e160_12arch_fdb_fusion(\n"
        "    work_dir=N17_TOP_DIR, sub_path=N17_TOP_DIR / 'sub.csv', jn4_cache=_jn4_bench,\n"
        "    test_parquet=BENCH_TEST_PQ, alpha_jn=0.45, w_log=0.31, rrf_alpha=0.25, lib_shield_override={},\n"
        ")\n"
        "NEON_TOP25_MOLS = dict((globals().get('_NEON17_STATE') or {}).get('mols') or {})\n"
        "print(f'[Bench 8-Arch Top25] status={_aud_top.get(\"status\")} mols={len(NEON_TOP25_MOLS)} all8={_aud_top.get(\"all_eight_self_ok\")} sec={time.time()-_t_n17:.1f}s', flush=True)\n\n"
        "# Run 8-Arch on Plan R1 Outsiders using exact POST-0.532 top25[:5] anchors (`REMOVED` [5 anchors + up to 20 outsiders], exact K=25)\n"
        "_post_532_df = pd.read_csv(N17_TOP_DIR / 'sub.csv', dtype=str, keep_default_na=False)\n"
        "_post_532_map = {str(r.molecule_id): [t.strip() for t in str(r.smiles).split(';') if t.strip()][:25] for r in _post_532_df.itertuples(index=False)}\n"
        "_exp_rows_532 = []\n"
        "for _m, _d in BENCH_META.items():\n"
        "    if _d['split'] == 'REM' and _d['outsiders']:\n"
        "        _cur25 = _post_532_map.get(_m, _d['top25'])\n"
        "        _anc = _cur25[:5]\n"
        "        _used = set(_anc)\n"
        "        _slots = list(_anc) + [s for s in _d['outsiders'] if s not in _used][:(25 - len(_anc))]\n"
        "        _used = set(_slots)\n"
        "        for _s in _cur25[len(_anc):]:\n"
        "            if len(_slots) >= 25: break\n"
        "            if _s not in _used:\n"
        "                _used.add(_s); _slots.append(_s)\n"
        "        _exp_rows_532.append({'molecule_id': _m, 'smiles': ';'.join(_slots[:25])})\n"
        "N17_EXP_DIR = WORK / 'n17_expand'\n"
        "N17_EXP_DIR.mkdir(parents=True, exist_ok=True)\n"
        "pd.DataFrame(_exp_rows_532).to_csv(N17_EXP_DIR / 'sub.csv', index=False)\n"
        "_t_exp = time.time()\n"
        "_aud_exp = run_neon17_e160_12arch_fdb_fusion(\n"
        "    work_dir=N17_EXP_DIR, sub_path=N17_EXP_DIR / 'sub.csv', jn4_cache={},\n"
        "    test_parquet=BENCH_TEST_PQ, alpha_jn=0.0, w_log=0.31, rrf_alpha=0.25, lib_shield_override={},\n"
        ")\n"
        "NEON_EXP_MOLS = dict((globals().get('_NEON17_STATE') or {}).get('mols') or {})\n"
        "print(f'[Bench 8-Arch Expand] status={_aud_exp.get(\"status\")} mols={len(NEON_EXP_MOLS)} all8={_aud_exp.get(\"all_eight_self_ok\")} sec={time.time()-_t_exp:.1f}s', flush=True)\n"
    )
    ast.parse(cell3_code)
    ast.parse(CELL_1_CODE)
    ast.parse(CELL_4_DREAMS_CODE)
    ast.parse(CELL_5_REPORT_CODE)

    meta = copy.deepcopy(nb_532['metadata'])
    ds = list(meta['kaggle']['dataSources'])
    if not any(d.get('sourceId') == DREAMS_DS_ID for d in ds):
        ds.append({'sourceId': DREAMS_DS_ID, 'sourceType': 'datasetVersion'})
    meta['kaggle']['dataSources'] = ds
    meta['kaggle']['isInternetEnabled'] = False
    meta['kaggle']['isGpuEnabled'] = True

    nb_out = {
        'nbformat': nb_532.get('nbformat', 4),
        'nbformat_minor': nb_532.get('nbformat_minor', 4),
        'metadata': meta,
        'cells': [
            make_cell('markdown', CELL_0_MD),
            make_cell('code', CELL_1_CODE),
            make_cell('code', cell2_code),
            make_cell('code', cell3_code),
            make_cell('code', CELL_4_DREAMS_CODE),
            make_cell('code', CELL_5_REPORT_CODE),
        ],
    }

    txt = json.dumps(nb_out, ensure_ascii=False, indent=1)
    assert len(txt.encode('utf-8')) < 500_000, f'Unexpectedly large debug notebook: {len(txt.encode("utf-8"))}'
    OUT_DBG.write_text(txt, encoding='utf-8')
    sz = OUT_DBG.stat().st_size
    print(f'[OK] Built {OUT_DBG.name} | cells={len(nb_out["cells"])} | ds={len(ds)} | size={sz:,} B ({sz/1024:.1f} KB)')


if __name__ == '__main__':
    build_debug_notebook()
