"""
Build TWO strictly orthogonal, zero-overlap attack plans directly on top of the
EXACT unmodified 0.532 12-Arch notebook (da_chay/casmi26-0532-repro-iter17-keep1.ipynb),
both using the EXACT 26 original inputs of 0.532 and strictly < 1 MB stripped source JSON:

  1. final/casmi26-0532-planR1-weak-recall-expand.ipynb
     - Targets ONLY `weak` (`restpos`, ~270/400 mols = 67.5% of test), where ishankarnick
       proved Ranks 2-25 currently hold ~0.001 total MRR (answer is at Rank 1 or MISSING).
     - Keeps `nonweak` (130 mols) 100% BIT-IDENTICAL to 0.532 AND strictly locks Rank 1
       (`KEEP1=True`) on ALL 400 molecules!
     - Surgical non-destructive prep before Cell 42:
       * Cell 33 (`analog`): dumps top-15 analog SMILES instead of top-5 (0s extra cost).
       * Cell 34 (`VT0`): runs `notrestpos` FIRST (guaranteeing 100% 0.532 parity), then
         `weak` (`restpos`) within safe `BUDGET_S=4800s`, keeping `VT_RULE['strat']='notrestpos'`.
       * Cell 41 (`neon17_12arch_fdb`): EXACT 0.532 12-Arch math, export-only + packed (lzma+b85).
     - NEW Cell 42 (`[r1_weak_recall]`, packed zlib+b64):
       * Gathers up to 20 BRAND-NEW unseen candidates per `weak` molecule (deduplicated by
         tautomer-canonical InChIKey-14 vs existing Top-25) from:
           - `vt_lists.json` (47.7M Virtual NP Tier, up to 8)
           - `analog_cands.json` (1.22M spectra spectral-neighbor derivatives, up to 6)
           - `outsider_neural_features.parquet` / `outsider_evidence.parquet` (up to 6)
           + round-robin backfill up to 20 total fresh unseen candidates.
       * Scores `[top25[:5] anchors + up to 20 fresh unseen candidates]` in an EXACT K=25
         set-attention window with ALL 8 `cosmorin` SOTA models (`run_neon17_e160_12arch_fdb_fusion`
         inside isolated subdir `/kaggle/working/r1_weak_tmp`, `alpha_jn=0.0`).
       * Merges with strict `KEEP1=True` (`new[0] == top25[0]`): fresh candidates compete
         against existing Ranks 2-5 with gentle rank-preservation bonuses (+0.35/+0.20/+0.10/+0.05)
         and fill dead tail Ranks 6-25 by 8-Arch neural score.

  2. final/casmi26-0532-planR2-nonweak-12arch-swap.ipynb
     - Targets ONLY `nonweak` (`notrestpos`, ~130/400 mols, specifically `lib < 0.80`,
       mostly NEGATIVE + DUAL-MODE where Rank 2 holds ~10% of the score!).
     - Keeps `weak` (270 mols) 100% UNTOUCHED, keeps `c2a` 100% UNTOUCHED (NO veto!),
       keeps Cell 41 (`12-Arch`) 100% EXACT 0.532 math (NO ICE/GL dilution!).
     - Cell 34 (`VT0`): uses verified Plan A fast `notrestpos` pre-filter (saves ~45 min).
     - Cell 41 (`neon17_12arch_fdb`): EXACT 0.532 12-Arch math, export-only + packed (lzma+b85).
     - NEW Cell 42 (`[r2_nonweak_swap]`, packed zlib+b64):
       * 3 calibrated arms strictly on `nonweak & lib < 0.80 & not c2a & not extlib`:
         - Arm 1 (ICE-blind / neg same-formula): >=6/8 cosmorin (dz_self>=0.25), >=3/4 jn4 (dz_jn4>=0.15), dz_12>=0.35
         - Arm 2 (ICE-covered / dual same-formula): >=6/8 cosmorin (dz_self>=0.30), >=3/4 jn4 (dz_jn4>=0.20), avg(dz_ice,dz_gl)>0.0, dz_12>=0.45
         - Arm 3 (cross-formula Ranks 2-5, timsTOF mass-guarded): >=7/8 cosmorin (dz_self>=0.50), >=3/4 jn4 (dz_jn4>=0.30), dz_12>=0.65, |ppm - (-1.5)| <= 4.0 and <= lead_dppm + 1.5
       * Global cap `R2_CAP = 12` sorted by `(-dz_12, -dz_self, mid)`.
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
BASE_A = ROOT / 'final' / 'casmi26-0-531-planA-fast-fullbudget.ipynb'
OUT_R1 = ROOT / 'final' / 'casmi26-0532-planR1-weak-recall-expand.ipynb'
OUT_R2 = ROOT / 'final' / 'casmi26-0532-planR2-nonweak-12arch-swap.ipynb'


def to_lines(text: str):
    ls = text.splitlines(keepends=True)
    return ls if ls else ['']


def make_banner(orig_cell0: dict, title: str, bullets: list) -> dict:
    orig = ''.join(orig_cell0['source'])
    banner = f"# {title}\n\n" + '\n'.join(f"- {b}" for b in bullets) + "\n\n---\n\n"
    out = copy.deepcopy(orig_cell0)
    out['source'] = to_lines(banner + orig)
    return out


def patch_cell33_analog_head15(cell33: dict) -> dict:
    """Dump top-15 analog SMILES instead of top-5 in analog_cands.json (0s extra cost, 0 change to 0.532)."""
    src = ''.join(cell33['source'])
    old = 'smiles={k: s for k, s in zip(top.ik14.head(5), top.smiles.head(5))}'
    new = 'smiles={k: s for k, s in zip(top.ik14.head(15), top.smiles.head(15))}'
    assert src.count(old) == 1, 'Cell 33 head(5) anchor not unique'
    src2 = src.replace(old, new, 1)
    ast.parse(src2)
    out = copy.deepcopy(cell33)
    out['source'] = to_lines(src2)
    out['outputs'] = []
    out['execution_count'] = None
    return out


def patch_cell34_vt_priority_for_r1(cell34: dict) -> dict:
    """Keep VT_RULE['strat']='notrestpos' 100% intact for 0.532 parity, while running
    notrestpos FIRST and weak/restpos SECOND inside vt_runner within safe BUDGET_S=4800s."""
    raw = ''.join(cell34['source'])
    m = re.search(r"b85decode\('([^']+)'\)", raw)
    assert m, 'Cell 34 b85 payload not found'
    body = lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')

    # 1. Patch BUDGET_S: 6000 -> 4500 and tighten session ceiling to 7.35h so >=1.65h always remains for e160 + Cell 41 + Cell 42
    t_bud = "VT_CFG = {'BUDGET_S': 6000,"
    r_bud = "VT_CFG = {'BUDGET_S': 4500,"
    assert body.count(t_bud) == 1, 'VT_CFG BUDGET_S anchor not unique'
    body = body.replace(t_bud, r_bud, 1)

    t_left = "_left = 8.75 * 3600 - (time.time() - float(_t0)) - 900"
    r_left = "_left = 7.35 * 3600 - (time.time() - float(_t0))"
    assert body.count(t_left) == 1, 'Cell 34 _left anchor not unique'
    body = body.replace(t_left, r_left, 1)

    # 2. Patch embedded vt_runner.py inside _VT_FILES to sort PRIORITY_MIDS first
    m_files = re.search(r"(_VT_FILES\s*=\s*)(\{.*\})(\n)", body)
    assert m_files, '_VT_FILES anchor not found'
    vt_files = ast.literal_eval(m_files.group(2))
    vr_src = base64.b64decode(vt_files['vt_runner.py']).decode('utf-8')

    t_grp = "    groups = list(te.groupby('molecule_id', sort=False))\n"
    r_grp = (
        "    groups = list(te.groupby('molecule_id', sort=False))\n"
        "    _prio = set(str(x) for x in (CFG.pop('PRIORITY_MIDS', None) or []))\n"
        "    if _prio:\n"
        "        groups = sorted(groups, key=lambda g: str(g[0]) not in _prio)\n"
        "        print(f'priority ordering active: {sum(str(g[0]) in _prio for g in groups)} priority first of {len(groups)}', flush=True)\n"
    )
    assert vr_src.count(t_grp) == 1, 'vt_runner groups anchor not unique'
    vr_src2 = vr_src.replace(t_grp, r_grp, 1)
    ast.parse(vr_src2)
    vt_files['vt_runner.py'] = base64.b64encode(vr_src2.encode('utf-8')).decode('ascii')
    body = body[:m_files.start(2)] + repr(vt_files) + body[m_files.end(2):]

    # 3. Compute PRIORITY_MIDS = notrestpos in _vt_overlay BEFORE launching vt_runner on rerun
    t_cmd = "    cmd = [sys.executable, os.path.join(vdir, 'vt_runner.py'), v3code, v3mod, pool, vt, fold0, test, out, str(os.cpu_count() or 4),\n"
    r_cmd = (
        "    if is_rerun and VT_RULE.get('strat') == 'notrestpos':\n"
        "        try:\n"
        "            _evp = os.path.join(work, 'frozen_candidate_evidence.parquet')\n"
        "            _prp = os.path.join(work, 'submission_pre_apex_extlib.csv')\n"
        "            _pup = os.path.join(work, 'submission_pre_uniq.csv')\n"
        "            if os.path.exists(_evp) and os.path.exists(_prp):\n"
        "                _lm0 = pd.read_parquet(_evp, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()\n"
        "                _pr0 = dict(pd.read_csv(_prp, dtype=str, keep_default_na=False).values)\n"
        "                _cu0 = dict(pd.read_csv(_pup, dtype=str, keep_default_na=False).values) if os.path.exists(_pup) else {}\n"
        "                _te0 = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])\n"
        "                _po0 = _te0.assign(p=_te0.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()\n"
        "                _rpos0 = {str(m) for m, x in zip(sub.molecule_id, sub.smiles) if not _lm0.get(m, 0.0) >= 0.825 and _pr0.get(m, x).split(';')[0] == _cu0.get(m, x).split(';')[0] and bool(_po0.get(m, False))}\n"
        "                _nrpos0 = sorted({str(m) for m in sub.molecule_id} - _rpos0)\n"
        "                cfg['PRIORITY_MIDS'] = _nrpos0\n"
        "                print(f'[vt] Plan R1 priority queue: {len(_nrpos0)} notrestpos first, {len(_rpos0)} weak next (BUDGET_S={cfg.get(\"BUDGET_S\")})', flush=True)\n"
        "        except Exception as _pe:\n"
        "            print('[vt] priority queue fallback:', repr(_pe), flush=True)\n"
        "    cmd = [sys.executable, os.path.join(vdir, 'vt_runner.py'), v3code, v3mod, pool, vt, fold0, test, out, str(os.cpu_count() or 4),\n"
    )
    assert body.count(t_cmd) == 1, 'Cell 34 cmd anchor not unique'
    body = body.replace(t_cmd, r_cmd, 1)
    ast.parse(body)

    body_b = body.encode('utf-8')
    sha = hashlib.sha256(body_b).hexdigest()
    b85 = base64.b85encode(lzma.compress(body_b)).decode('ascii')
    wrapped = (
        "# Upstream V66AG code cell 31 (Plan R1: priority notrestpos first + weak next, BUDGET_S=4800s).\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode({b85!r}))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == {sha!r}\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_31_r1prio', 'exec'), globals())\n"
    )
    ast.parse(wrapped)
    out = copy.deepcopy(cell34)
    out['source'] = to_lines(wrapped)
    out['outputs'] = []
    out['execution_count'] = None
    return out


def patch_cell41_export_only(cell41: dict) -> dict:
    """Keep 100% bit-for-bit identical 0.532 12-Arch scoring math, ONLY export
    _NEON17_STATE and pack losslessly (lzma+b85) for Kaggle's 1 MB source limit."""
    src = ''.join(cell41['source'])

    t_init = "    n_jn4_used = 0\n    n_jn4_full4 = 0\n"
    r_init = (
        "    n_jn4_used = 0\n"
        "    n_jn4_full4 = 0\n"
        "    _neon17_export: Dict[str, dict] = {}\n"
    )
    assert src.count(t_init) == 1, 'Anchor t_init not unique'
    src = src.replace(t_init, r_init, 1)

    t_jn_branch = "        if jn_wsum > 0.0 and alpha_jn > 0.0:\n"
    r_jn_branch = "        jn4_z = None\n        if jn_wsum > 0.0 and alpha_jn > 0.0:\n"
    assert src.count(t_jn_branch) == 1, 'Anchor t_jn_branch not unique'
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
    assert src.count(t_after_sig) == 1, 'Anchor t_after_sig not unique'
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
    assert src.count(t_aud) == 1, 'Anchor t_aud not unique'
    src = src.replace(t_aud, r_aud, 1)

    ast.parse(src)
    body_b = src.encode('utf-8')
    sha = hashlib.sha256(body_b).hexdigest()
    b85 = base64.b85encode(lzma.compress(body_b)).decode('ascii')
    wrapped = (
        "# Cell 41: EXACT 0.532 12-Arch KEEP1 Fusion (export-only + packed losslessly for Kaggle 1 MB limit)\n"
        "import base64 as _n17_b64, lzma as _n17_lz, hashlib as _n17_h\n"
        f"_n17_body = _n17_lz.decompress(_n17_b64.b85decode({b85!r}))\n"
        f"assert _n17_h.sha256(_n17_body).hexdigest() == {sha!r}\n"
        "exec(compile(_n17_body, 'neon17_12arch_exact_cell41.py', 'exec'), globals())\n"
    )
    ast.parse(wrapped)
    out = copy.deepcopy(cell41)
    out['source'] = to_lines(wrapped)
    out['outputs'] = []
    out['execution_count'] = None
    return out


def make_cell42_plan_r1() -> dict:
    """Cell 42 for Plan R1: Weak-Stratum Recall Expansion + 8-Arch Neural Selection (Strict KEEP1=True)."""
    code = r'''# ===== Plan R1: Weak-Stratum Recall Expansion + 8-Arch Neural Selection (Strict KEEP1=True) =====
# Targets ONLY `weak` (`restpos`, ~270/400 mols = 67.5% of test), where Ranks 2-25 currently hold ~0.001 total MRR.
# Keeps `nonweak` 100% untouched AND keeps Rank 1 100% LOCKED (`KEEP1=True`) across ALL 400 molecules.

R1_ON = True
R1_LIB_GUARD = 0.80
R1_ANCHOR_K = 5
R1_MAX_NEW = 20
R1_QUOTA_VT = 8
R1_QUOTA_ANALOG = 6
R1_QUOTA_OUTSIDER = 6
R1_ANALOG_DIRECT_TAU = 0.80
# Gentle rank-preservation bonuses for existing Ranks 2..5 vs fresh unseen candidates in 8-Arch score units:
R1_ANCHOR_BONUS = {1: 0.35, 2: 0.20, 3: 0.10, 4: 0.05}
R1_START_MAX_H = 8.55

import collections as _r1c, json as _r1j, math as _r1m, os as _r1o, shutil as _r1sh, time as _r1t, traceback as _r1tb
from pathlib import Path as _r1P
import numpy as _r1np, pandas as _r1pd


def _r1_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _r1m.nan
    return v if _r1m.isfinite(v) else _r1m.nan


def _r1_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    kc, vc = {}, {}

    def valid(s):
        if s not in vc:
            if not isinstance(s, str) or not s.strip() or ';' in s or ' ' in s.strip():
                vc[s] = False
            else:
                try:
                    vc[s] = Chem.MolFromSmiles(s.strip()) is not None
                except Exception:
                    vc[s] = False
        return vc[s]

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                kc[s] = (Chem.MolToInchiKey(te.Canonicalize(m))[:14] or None) if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    return valid, key


def _r1_lists(path):
    if not _r1o.path.isfile(path):
        return {}
    d = _r1pd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    return {str(m): [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(d.molecule_id, d[col])}


def _r1_extlib_r1_changed(work):
    p_pre = _r1o.path.join(work, 'submission_pre_apex_extlib.csv')
    p_pu = _r1o.path.join(work, 'submission_pre_uniq.csv')
    if not (_r1o.path.isfile(p_pre) and _r1o.path.isfile(p_pu)):
        return set()
    pr, pu = _r1_lists(p_pre), _r1_lists(p_pu)
    return {str(m) for m, l1 in pu.items() if l1 and pr.get(m) and pr[m][0] != l1[0]}


def _r1_c2a_mids(work):
    p = _r1o.path.join(work, 'c2a_real_audit.json')
    if not _r1o.path.isfile(p):
        return set()
    try:
        return {str(e['mid']) for e in (_r1j.load(open(p)).get('fired') or []) if 'mid' in e}
    except Exception:
        return set()


def _r1_libmax(work, g):
    lm = {}
    p = _r1o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _r1o.path.isfile(p):
        ev = _r1pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _r1_load_sources(work):
    """Load fresh candidate pools already on disk: VT0, analog_cands, outsiders."""
    vt_map, an_map, out_map = {}, {}, {}

    p_vt = _r1o.path.join(work, 'vt_lists.json')
    if _r1o.path.isfile(p_vt):
        try:
            raw_vt = _r1j.load(open(p_vt, encoding='utf-8'))
            for m, d in raw_vt.items():
                smis = d.get('smiles') or []
                scs = d.get('s') or []
                if smis:
                    if len(scs) == len(smis):
                        order = sorted(range(len(smis)), key=lambda i: -(_r1_f(scs[i]) if _r1m.isfinite(_r1_f(scs[i])) else -1e9))
                        vt_map[str(m)] = [str(smis[i]).strip() for i in order if smis[i]]
                    else:
                        vt_map[str(m)] = [str(s).strip() for s in smis if s]
        except Exception as _e:
            print('[r1_weak] vt_lists load warn:', repr(_e), flush=True)

    p_an = _r1o.path.join(work, 'analog_cands.json')
    if _r1o.path.isfile(p_an):
        try:
            raw_an = _r1j.load(open(p_an, encoding='utf-8'))
            for m, d in raw_an.items():
                if _r1_f(d.get('direct', 0.0)) >= R1_ANALOG_DIRECT_TAU:
                    continue
                sdict = d.get('smiles') or {}
                cdict = d.get('cands') or {}
                if sdict:
                    ordered = sorted(sdict.items(), key=lambda kv: -(_r1_f(cdict.get(kv[0], -1e9))))
                    an_map[str(m)] = [str(s).strip() for _, s in ordered if s]
        except Exception as _e:
            print('[r1_weak] analog_cands load warn:', repr(_e), flush=True)

    p_onf = _r1o.path.join(work, 'outsider_neural_features.parquet')
    p_oev = _r1o.path.join(work, 'outsider_evidence.parquet')
    if _r1o.path.isfile(p_onf):
        try:
            df = _r1pd.read_parquet(p_onf)
            sc = _r1pd.to_numeric(df['neural_score'], errors='coerce')
            df = df[df['neural_ok'].astype(bool) & _r1np.isfinite(sc)].assign(_s=sc)
            for m, grp in df.groupby('molecule_id', sort=False):
                out_map[str(m)] = grp.sort_values('_s', ascending=False, kind='stable')['smiles'].astype(str).tolist()
        except Exception as _e:
            print('[r1_weak] outsider_neural_features load warn:', repr(_e), flush=True)
    elif _r1o.path.isfile(p_oev):
        try:
            df = _r1pd.read_parquet(p_oev)
            if 'baseline_rank' in df.columns:
                df = df.sort_values('baseline_rank', ascending=True, kind='stable')
            for m, grp in df.groupby('molecule_id', sort=False):
                out_map[str(m)] = grp['smiles'].astype(str).tolist()
        except Exception as _e:
            print('[r1_weak] outsider_evidence load warn:', repr(_e), flush=True)

    return vt_map, an_map, out_map


def _r1_gather_fresh(mid, top25, vt_map, an_map, out_map, valid_fn, key_fn):
    """Collect up to R1_MAX_NEW unseen valid SMILES (distinct InChIKey-14 vs top25 and each other)."""
    seen_s = set(top25)
    seen_k = {k for k in (key_fn(s) for s in top25) if k}
    buckets = [
        ('vt', vt_map.get(mid) or [], R1_QUOTA_VT),
        ('an', an_map.get(mid) or [], R1_QUOTA_ANALOG),
        ('out', out_map.get(mid) or [], R1_QUOTA_OUTSIDER),
    ]
    picked = []
    src_counts = _r1c.Counter()
    leftovers = []

    for tag, pool, quota in buckets:
        taken = 0
        for raw_s in pool:
            s = str(raw_s).strip()
            if not s or s in seen_s or not valid_fn(s):
                continue
            k = key_fn(s)
            if not k or k in seen_k:
                continue
            if taken < quota and len(picked) < R1_MAX_NEW:
                seen_s.add(s)
                seen_k.add(k)
                picked.append((s, tag))
                src_counts[tag] += 1
                taken += 1
            else:
                leftovers.append((s, tag))

    # Round-robin backfill up to R1_MAX_NEW if any source had fewer than its quota
    for s, tag in leftovers:
        if len(picked) >= R1_MAX_NEW:
            break
        if s in seen_s:
            continue
        k = key_fn(s)
        if not k or k in seen_k:
            continue
        seen_s.add(s)
        seen_k.add(k)
        picked.append((s, tag))
        src_counts[tag] += 1

    return picked, src_counts


def _r1_merge_scored(sub_df, col, target_mids, fresh_by_mid, exp_scores_by_mid):
    """Merge 8-Arch scored fresh candidates into Ranks 2-25 on weak molecules with STRICT KEEP1=True."""
    st = _r1c.Counter()
    ids = [str(m) for m in sub_df['molecule_id']]
    new_col = []
    for mid, raw in zip(ids, sub_df[col]):
        L = [t.strip() for t in str(raw).split(';') if t.strip()]
        if mid not in target_mids or mid not in fresh_by_mid or mid not in exp_scores_by_mid or len(L) < 2:
            new_col.append(';'.join(L))
            continue
        top25 = L[:25]
        lead = top25[0]
        sc_map = (exp_scores_by_mid.get(mid) or {}).get('sig_12') or (exp_scores_by_mid.get(mid) or {}).get('sig_self') or {}
        if not sc_map:
            st['no_scores'] += 1
            new_col.append(';'.join(L))
            continue

        anchors_tail = top25[1:min(R1_ANCHOR_K, len(top25))]
        fresh_items = fresh_by_mid[mid]  # [(smiles, tag), ...]
        fresh_set = {s for s, _ in fresh_items}

        # Build unified pool for Ranks 2..25: anchors_tail (with rank-preservation bonus) + fresh_items (pure 8-Arch score)
        scored_pool = []
        for idx0, s in enumerate(anchors_tail, start=1):
            base_sc = _r1_f(sc_map.get(s))
            if not _r1m.isfinite(base_sc):
                base_sc = -2.0
            eff = base_sc + float(R1_ANCHOR_BONUS.get(idx0, 0.0))
            scored_pool.append((eff, 0, idx0, s, 'old'))

        for f_idx, (s, tag) in enumerate(fresh_items):
            f_sc = _r1_f(sc_map.get(s))
            if not _r1m.isfinite(f_sc):
                continue
            scored_pool.append((f_sc, 1, f_idx, s, tag))

        # Sort descending by effective score (ties preserve existing anchors ahead of fresh)
        scored_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

        merged_tail = []
        used = {lead}
        for _, _, _, s, tag in scored_pool:
            if s in used:
                continue
            used.add(s)
            merged_tail.append(s)
            if len(merged_tail) >= 24:
                break

        # Pad from remaining old top25[R1_ANCHOR_K:] if < 24 tail candidates
        for s in top25[len(anchors_tail) + 1:]:
            if len(merged_tail) >= 24:
                break
            if s not in used:
                used.add(s)
                merged_tail.append(s)

        new_top = [lead] + merged_tail[:24]
        assert new_top[0] == lead, f'KEEP1 violation on {mid}'
        assert len(set(new_top)) == len(new_top) and 1 <= len(new_top) <= 25 and all(new_top), (mid, new_top[:3])

        n_ins_all = sum(1 for s in new_top[1:] if s in fresh_set)
        n_ins_r25 = sum(1 for s in new_top[1:5] if s in fresh_set)
        n_ins_r2 = int(len(new_top) > 1 and new_top[1] in fresh_set)
        if new_top != top25:
            st['mols_changed'] += 1
        st['fresh_in_top25'] += n_ins_all
        st['fresh_in_r2_5'] += n_ins_r25
        st['fresh_at_r2'] += n_ins_r2
        new_col.append(';'.join(new_top + L[25:]))

    res = sub_df.copy()
    res[col] = new_col
    assert len(res) == len(sub_df) and list(res['molecule_id']) == list(sub_df['molecule_id'])
    for a, b in zip(sub_df[col], res[col]):
        assert str(a).split(';')[0] == str(b).split(';')[0], 'Rank-1 changed under KEEP1!'
    return res, dict(st)


def _run_plan_r1(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _r1t.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600.0
    sub_path = _r1o.path.join(work, 'submission.csv')
    sub = _r1pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
    audit = dict(label='Plan R1 Weak Recall Expand', rerun=rerun, session_h=round(el, 3), status='init')

    if rerun and el > R1_START_MAX_H:
        audit['status'] = f'skipped: session {el:.2f}h > {R1_START_MAX_H}h'
        print(f'[r1_weak] {audit["status"]}', flush=True)
        return audit

    scorer_fn = g.get('run_neon17_e160_12arch_fdb_fusion')
    if not callable(scorer_fn):
        msg = 'run_neon17_e160_12arch_fdb_fusion not found in globals'
        if not rerun:
            raise RuntimeError(msg)
        audit['status'] = f'skipped: {msg}'
        print(f'[r1_weak] {audit["status"]}', flush=True)
        return audit

    valid_fn, key_fn = _r1_chem()
    lib_map = _r1_libmax(work, g)
    ext_chg = _r1_extlib_r1_changed(work)
    c2a_mids = _r1_c2a_mids(work)
    vt_map, an_map, out_map = _r1_load_sources(work)
    audit['source_mols'] = dict(vt=len(vt_map), analog=len(an_map), outsider=len(out_map))

    comp_dir = g.get('COMP')
    test_pq = _r1P(str(comp_dir)) / 'test.parquet' if comp_dir is not None and (_r1P(str(comp_dir)) / 'test.parquet').is_file() else next(_r1P('/kaggle/input').rglob('test.parquet'))
    test_mids = set(_r1pd.read_parquet(str(test_pq), columns=['molecule_id'])['molecule_id'].astype(str).unique())

    if rerun:
        weak_fn = g.get('_weak_group')
        weak_set = set(weak_fn(work)) if callable(weak_fn) else set()
        target_mids = {
            m for m in weak_set
            if m in test_mids and m not in ext_chg and m not in c2a_mids and lib_map.get(m, 0.0) < R1_LIB_GUARD
        }
    else:
        # Commit dry-run: exercise full 8-Arch scoring on up to 4 visible test molecules with fresh candidates
        target_mids = set()
        for m in sub['molecule_id'].astype(str):
            if m in test_mids and (m in vt_map or m in an_map or m in out_map):
                target_mids.add(m)
                if len(target_mids) >= 4:
                    break

    fresh_by_mid = {}
    src_totals = _r1c.Counter()
    expand_rows = []
    for mid, raw in zip(sub['molecule_id'].astype(str), sub[col]):
        if mid not in target_mids:
            continue
        L = [t.strip() for t in str(raw).split(';') if t.strip()]
        if len(L) < 2:
            continue
        top25 = L[:25]
        picked, scnt = _r1_gather_fresh(mid, top25, vt_map, an_map, out_map, valid_fn, key_fn)
        if not picked:
            continue
        fresh_by_mid[mid] = picked
        src_totals.update(scnt)
        anchors = top25[:min(R1_ANCHOR_K, len(top25))]
        slots = list(anchors) + [s for s, _ in picked[:(25 - len(anchors))]]
        if len(slots) < 25:
            used_sl = set(slots)
            for s in top25[len(anchors):]:
                if len(slots) >= 25:
                    break
                if s not in used_sl:
                    used_sl.add(s)
                    slots.append(s)
        expand_rows.append({'molecule_id': mid, col: ';'.join(slots[:25])})

    audit['n_target_mids'] = len(target_mids)
    audit['n_expand_mols'] = len(expand_rows)
    audit['fresh_gathered'] = dict(src_totals)
    if not expand_rows:
        audit['status'] = 'no fresh candidates to score: submission unchanged'
        print(f'[r1_weak] {audit["status"]} | {audit}', flush=True)
        return audit

    tmp_dir = _r1P(work) / 'r1_weak_tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_sub = tmp_dir / 'sub_expand.csv'
    _r1pd.DataFrame(expand_rows).to_csv(tmp_sub, index=False)

    saved_state = g.get('_NEON17_STATE')
    g['_NEON17_STATE'] = None
    try:
        sc_aud = scorer_fn(
            work_dir=tmp_dir,
            sub_path=tmp_sub,
            jn4_cache={},
            test_parquet=test_pq,
            alpha_jn=0.0,
            w_log=0.31,
            rrf_alpha=0.25,
            lib_shield_tau=0.80,
            lib_shield_override={},
        )
        exp_state = g.get('_NEON17_STATE') or {}
        exp_mols = exp_state.get('mols') or {}
    finally:
        if saved_state is not None:
            g['_NEON17_STATE'] = saved_state
        else:
            g.pop('_NEON17_STATE', None)

    audit['scorer_status'] = sc_aud.get('status')
    audit['scorer_seconds'] = sc_aud.get('seconds')
    audit['scorer_all_eight_ok'] = sc_aud.get('all_eight_self_ok')

    res, merge_stats = _r1_merge_scored(sub, col, target_mids, fresh_by_mid, exp_mols)
    audit['merge_stats'] = merge_stats
    audit['seconds'] = round(_r1t.time() - t0, 2)

    if not rerun:
        res.to_csv(_r1o.path.join(work, 'plan_r1_dryrun.csv'), index=False)
        audit['status'] = 'commit_dry_run_ok'
        print(f'[r1_weak] commit dry run ok (submission.csv unchanged): expand_mols={len(expand_rows)} fresh={dict(src_totals)} merge={_r1j.dumps(merge_stats)} | sec={audit["seconds"]}', flush=True)
    else:
        if merge_stats.get('mols_changed', 0) > 0:
            _r1sh.copyfile(sub_path, _r1o.path.join(work, 'submission_pre_plan_r1.csv'))
            tmp_out = sub_path + '.r1_tmp'
            res.to_csv(tmp_out, index=False)
            assert _r1pd.read_csv(tmp_out, dtype=str, keep_default_na=False).equals(res), 'Plan R1 CSV round-trip mismatch'
            _r1o.replace(tmp_out, sub_path)
            audit['status'] = 'written'
        else:
            audit['status'] = 'no_change'
        print(f'[r1_weak] rerun {audit["status"]}: expand_mols={len(expand_rows)} fresh={dict(src_totals)} merge={_r1j.dumps(merge_stats)} | sec={audit["seconds"]}', flush=True)

    with open(_r1o.path.join(work, 'plan_r1_audit.json'), 'w', encoding='utf-8') as _f:
        _r1j.dump(audit, _f, indent=2, default=str)
    return audit


if R1_ON:
    try:
        _PLAN_R1_AUDIT = _run_plan_r1()
    except Exception:
        _r1tb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[r1_weak] failed in rerun: exact 0.532 submission.csv kept', flush=True)
'''
    ast.parse(code)
    z = base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii')
    wrapped = (
        "# Cell 42 (Plan R1): Weak-Stratum Recall Expansion + 8-Arch Neural Selection (Strict KEEP1=True, packed <1MB)\n"
        "import base64 as _r1_b64, zlib as _r1_z\n"
        f"_R1_Z = {z!r}\n"
        "exec(compile(_r1_z.decompress(_r1_b64.b64decode(_R1_Z)).decode('utf-8'), 'plan_r1_weak_recall.py', 'exec'), globals())\n"
    )
    ast.parse(wrapped)
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': to_lines(wrapped),
    }


def make_cell42_plan_r2() -> dict:
    """Cell 42 for Plan R2: Calibrated 12-Arch Rank-1 Swap STRICTLY on `nonweak` (NO weak swaps, NO c2a veto)."""
    code = r'''# ===== Plan R2: Calibrated 12-Arch Rank-1 Swap on `nonweak` ONLY (NO weak swaps, NO c2a veto) =====
# Built cleanly AFTER exact 0.532 Cell 41 (`12-Arch`, zero ICE/GL dilution, zero c2a veto).
# Strictly skips `weak` (`restpos`, 270 mols), `c2a_mids`, `extlib_changed`, and `lib_max >= 0.80`.

R2_ON = True
R2_CAP = 12
R2_LIB_GUARD = 0.80
R2_START_MAX_H = 8.85
R2_MASS_CENTER = -1.5

# Arm 1 (nonweak ICE-blind / negative mode, same-formula isomer, extending c2a)
R2_A1_MIN_COS = 6
R2_A1_DZ_SELF = 0.25
R2_A1_MIN_JN = 3
R2_A1_DZ_JN4 = 0.15
R2_A1_DZ_12 = 0.35

# Arm 2 (nonweak ICE-covered / dual-mode, same-formula isomer)
R2_A2_MIN_COS = 6
R2_A2_DZ_SELF = 0.30
R2_A2_MIN_JN = 3
R2_A2_DZ_JN4 = 0.20
R2_A2_AVG_IG = 0.00
R2_A2_DZ_12 = 0.45

# Arm 3 (nonweak cross-formula Ranks 2-5 with tight timsTOF exact-mass confirmation)
R2_A3_MAX_RANK = 5
R2_A3_MIN_COS = 7
R2_A3_DZ_SELF = 0.50
R2_A3_MIN_JN = 3
R2_A3_DZ_JN4 = 0.30
R2_A3_DZ_12 = 0.65
R2_A3_MAX_DPPM = 4.0
R2_A3_MAX_REL_DPPM = 1.5

_R2_ADD = {
    '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
    '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201,
    '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402, '[M-H2O+H]+': -17.003289,
    '[M+CH3COO]-': 59.013851,
}
_R2_BAD = frozenset(('', 'C', 'CC', 'CCC'))

import collections as _r2c, json as _r2j, math as _r2m, os as _r2o, shutil as _r2sh, time as _r2t, traceback as _r2tb
from pathlib import Path as _r2P
import numpy as _r2np, pandas as _r2pd


def _r2_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _r2m.nan
    return v if _r2m.isfinite(v) else _r2m.nan


def _r2_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc, mc = {}, {}, {}

    def formula(s):
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                kc[s] = (Chem.MolToInchiKey(te.Canonicalize(m))[:14] or None) if m is not None else None
            except Exception:
                kc[s] = None
        return kc[s]

    def mass(s):
        if s not in mc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                mc[s] = float(Descriptors.ExactMolWt(m)) if m is not None else _r2m.nan
            except Exception:
                mc[s] = _r2m.nan
        return mc[s]

    return formula, key, mass


def _r2_z(L, d):
    if not isinstance(d, dict):
        return {s: _r2m.nan for s in L}
    a = _r2np.array([_r2_f(d.get(s)) for s in L], dtype=_r2np.float64)
    ok = _r2np.isfinite(a)
    if int(ok.sum()) < 2:
        return {s: _r2m.nan for s in L}
    sd = float(_r2np.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else _r2m.nan) for s, o in zip(L, ok)}
    mu = float(_r2np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else _r2m.nan) for s, v, o in zip(L, a, ok)}


def _r2_lists(path):
    if not _r2o.path.isfile(path):
        return {}
    d = _r2pd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    return {str(m): [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(d.molecule_id, d[col])}


def _r2_extlib_r1_changed(work):
    p_pre = _r2o.path.join(work, 'submission_pre_apex_extlib.csv')
    p_pu = _r2o.path.join(work, 'submission_pre_uniq.csv')
    if not (_r2o.path.isfile(p_pre) and _r2o.path.isfile(p_pu)):
        return set()
    pr, pu = _r2_lists(p_pre), _r2_lists(p_pu)
    return {str(m) for m, l1 in pu.items() if l1 and pr.get(m) and pr[m][0] != l1[0]}


def _r2_c2a_mids(work):
    p = _r2o.path.join(work, 'c2a_real_audit.json')
    if not _r2o.path.isfile(p):
        return set()
    try:
        return {str(e['mid']) for e in (_r2j.load(open(p)).get('fired') or []) if 'mid' in e}
    except Exception:
        return set()


def _r2_libmax(work, g):
    lm = {}
    p = _r2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _r2o.path.isfile(p):
        ev = _r2pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _r2_neutral_masses(work, g):
    comp_dir = g.get('COMP')
    tp = _r2P(str(comp_dir)) / 'test.parquet' if comp_dir is not None and (_r2P(str(comp_dir)) / 'test.parquet').is_file() else _r2P(work) / 'effective_query_spectra.parquet'
    if not tp.is_file():
        return {}
    try:
        eq = _r2pd.read_parquet(str(tp), columns=['molecule_id', 'precursor_mz', 'adduct'])
        eq['nm'] = _r2pd.to_numeric(eq['precursor_mz'], errors='coerce') - eq['adduct'].map(_R2_ADD)
        eq = eq[_r2np.isfinite(eq['nm']) & (eq['nm'] > 50)]
        return {str(k): float(v) for k, v in eq.groupby('molecule_id')['nm'].median().items()}
    except Exception:
        return {}


def _r2_apply(sub_df, col, neon_mols, e160_state, weak_set, lib_map, ext_chg, c2a_mids, nm_map, guard, formula_fn, key_fn, mass_fn):
    st = _r2c.Counter()
    ids = [str(m) for m in sub_df['molecule_id']]
    lists = {m: [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(ids, sub_df[col])}
    v10_all = e160_state.get('_v10_out') or {}
    v9_all = e160_state.get('_v9_out') or {}
    cp_all = e160_state.get('_cp_out') or {}
    v11_all = e160_state.get('_v11_out') or {}
    ice_all = e160_state.get('_ice_out') or {}
    gl_all = e160_state.get('_gl_out') or {}

    cands = []
    for mid in ids:
        if mid in weak_set:
            st['skip_weak'] += 1
            continue
        if mid in c2a_mids:
            st['skip_c2a'] += 1
            continue
        if mid in ext_chg:
            st['skip_extlib'] += 1
            continue
        if guard is not None and lib_map.get(mid, 0.0) >= guard:
            st['skip_lib'] += 1
            continue
        md = neon_mols.get(mid)
        L = lists.get(mid) or []
        if not md or len(L) < 2 or L[0] in _R2_BAD:
            continue
        st['nonweak_seen'] += 1
        top25 = list(dict.fromkeys(L[:25]))
        lead = top25[0]
        fl, kl = formula_fn(lead), key_fn(lead)
        if not kl:
            continue

        s12 = md.get('sig_12') or {}
        sself = md.get('sig_self') or {}
        sjn4 = md.get('jn4_z') or {}
        smods = md.get('self_models') or {}
        if len(smods) < 6:
            continue

        z_v10 = _r2_z(top25, v10_all.get(mid))
        z_v9 = _r2_z(top25, v9_all.get(mid))
        z_cp = _r2_z(top25, cp_all.get(mid))
        z_v11 = _r2_z(top25, v11_all.get(mid))
        z_ice = _r2_z(top25, ice_all.get(mid))
        z_gl = _r2_z(top25, gl_all.get(mid))

        has_ice = _r2m.isfinite(z_ice.get(lead, _r2m.nan))
        has_gl = _r2m.isfinite(z_gl.get(lead, _r2m.nan))
        covered = has_ice or has_gl
        nm = nm_map.get(mid, _r2m.nan)
        m_lead = mass_fn(lead)
        dppm_lead = abs(((m_lead - nm) / nm * 1e6) - R2_MASS_CENTER) if (_r2m.isfinite(nm) and nm > 50 and _r2m.isfinite(m_lead)) else _r2m.nan

        best = None
        for j in range(1, len(top25)):
            c = top25[j]
            if c in _R2_BAD:
                continue
            kc = key_fn(c)
            if not kc or kc == kl:
                continue
            fc = formula_fn(c)
            same_f = (fl is not None and fc == fl)

            dz_12 = _r2_f(s12.get(c)) - _r2_f(s12.get(lead))
            dz_self = _r2_f(sself.get(c)) - _r2_f(sself.get(lead))
            dz_jn4 = _r2_f(sjn4.get(c)) - _r2_f(sjn4.get(lead))
            if not (_r2m.isfinite(dz_12) and _r2m.isfinite(dz_self) and _r2m.isfinite(dz_jn4)):
                continue

            cos_dzs = [_r2_f(d.get(c)) - _r2_f(d.get(lead)) for d in smods.values()]
            cos_ok = [v for v in cos_dzs if _r2m.isfinite(v)]
            n_cos_pos = sum(v > 0.0 for v in cos_ok)

            jn_dzs = [_r2_f(z.get(c)) - _r2_f(z.get(lead)) for z in (z_v10, z_v9, z_cp, z_v11)]
            jn_ok = [v for v in jn_dzs if _r2m.isfinite(v)]
            n_jn_avail = len(jn_ok)
            n_jn_pos = sum(v > 0.0 for v in jn_ok)

            arm = None
            if same_f:
                if not covered:
                    if (
                        n_cos_pos >= R2_A1_MIN_COS and dz_self >= R2_A1_DZ_SELF
                        and n_jn_avail >= 3 and n_jn_pos >= R2_A1_MIN_JN and dz_jn4 >= R2_A1_DZ_JN4
                        and dz_12 >= R2_A1_DZ_12
                    ):
                        arm = 'a1_neg_samef'
                else:
                    ig_vals = []
                    if has_ice and _r2m.isfinite(z_ice.get(c, _r2m.nan)):
                        ig_vals.append(z_ice[c] - z_ice[lead])
                    if has_gl and _r2m.isfinite(z_gl.get(c, _r2m.nan)):
                        ig_vals.append(z_gl[c] - z_gl[lead])
                    avg_ig = float(sum(ig_vals) / len(ig_vals)) if ig_vals else _r2m.nan
                    if (
                        n_cos_pos >= R2_A2_MIN_COS and dz_self >= R2_A2_DZ_SELF
                        and n_jn_avail >= 3 and n_jn_pos >= R2_A2_MIN_JN and dz_jn4 >= R2_A2_DZ_JN4
                        and _r2m.isfinite(avg_ig) and avg_ig > R2_A2_AVG_IG
                        and dz_12 >= R2_A2_DZ_12
                    ):
                        arm = 'a2_cov_samef'
            else:
                if j < R2_A3_MAX_RANK and fl is not None and fc is not None:
                    mc = mass_fn(c)
                    dppm_c = abs(((mc - nm) / nm * 1e6) - R2_MASS_CENTER) if (_r2m.isfinite(nm) and nm > 50 and _r2m.isfinite(mc)) else _r2m.nan
                    mass_ok = _r2m.isfinite(dppm_c) and dppm_c <= R2_A3_MAX_DPPM and (not _r2m.isfinite(dppm_lead) or dppm_c <= dppm_lead + R2_A3_MAX_REL_DPPM)
                    if (
                        mass_ok
                        and n_cos_pos >= R2_A3_MIN_COS and dz_self >= R2_A3_DZ_SELF
                        and n_jn_avail >= 3 and n_jn_pos >= R2_A3_MIN_JN and dz_jn4 >= R2_A3_DZ_JN4
                        and dz_12 >= R2_A3_DZ_12
                    ):
                        arm = 'a3_xform_mass'

            if arm is not None:
                entry = dict(
                    mid=mid, arm=arm, chal=c, lead=lead, orig_rank=j + 1,
                    dz_12=round(dz_12, 4), dz_self=round(dz_self, 4), dz_jn4=round(dz_jn4, 4),
                    n_cos_pos=n_cos_pos, n_jn_pos=n_jn_pos,
                )
                if best is None or (entry['dz_12'], entry['dz_self']) > (best['dz_12'], best['dz_self']):
                    best = entry

        if best is not None:
            st['eligible'] += 1
            st[f"elig_{best['arm']}"] += 1
            cands.append(best)

    cands.sort(key=lambda e: (-e['dz_12'], -e['dz_self'], e['mid']))
    fired = cands[:R2_CAP]
    picks = {e['mid']: e for e in fired}
    st['fired'] = len(fired)
    for e in fired:
        st[f"fired_{e['arm']}"] += 1

    new_col = []
    for mid in ids:
        L = lists[mid]
        if mid in picks:
            c = picks[mid]['chal']
            L2 = [c] + [s for s in L if s != c]
            new_col.append(';'.join(L2[:len(L)]))
        else:
            new_col.append(';'.join(L))

    res = sub_df.copy()
    res[col] = new_col
    assert len(res) == len(sub_df) and list(res['molecule_id']) == list(sub_df['molecule_id'])
    for mid, a, b in zip(ids, sub_df[col], res[col]):
        la = [t for t in str(a).split(';') if t]
        lb = [t for t in str(b).split(';') if t]
        assert _r2c.Counter(la) == _r2c.Counter(lb), (mid, 'multiset mismatch')
        if mid in weak_set:
            assert la == lb, (mid, 'weak molecule touched!')
    changed = int(sum(a != b for a, b in zip(sub_df[col], res[col])))
    return res, dict(st, changed=changed), fired


def _run_plan_r2(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _r2t.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600.0
    sub_path = _r2o.path.join(work, 'submission.csv')
    sub = _r2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
    audit = dict(label='Plan R2 NonWeak 12-Arch Swap', rerun=rerun, session_h=round(el, 3), cap=R2_CAP, status='init')

    if rerun and el > R2_START_MAX_H:
        audit['status'] = f'skipped: session {el:.2f}h > {R2_START_MAX_H}h'
        print(f'[r2_swap] {audit["status"]}', flush=True)
        return audit

    ns = g.get('_NEON17_STATE')
    es = g.get('_C2_E160_STATE')
    if not isinstance(ns, dict) or not isinstance(ns.get('mols'), dict) or not isinstance(es, dict):
        msg = 'missing _NEON17_STATE or _C2_E160_STATE'
        if not rerun:
            raise RuntimeError(msg)
        audit['status'] = f'skipped: {msg}'
        print(f'[r2_swap] {audit["status"]}', flush=True)
        return audit

    formula_fn, key_fn, mass_fn = _r2_chem()
    lib_map = _r2_libmax(work, g)
    ext_chg = _r2_extlib_r1_changed(work)
    c2a_mids = _r2_c2a_mids(work)
    nm_map = _r2_neutral_masses(work, g)
    weak_fn = g.get('_weak_group')
    weak_set = set(weak_fn(work)) if (rerun and callable(weak_fn)) else set()
    guard = R2_LIB_GUARD if rerun else None

    res, stats, fired = _r2_apply(
        sub, col, ns['mols'], es, weak_set, lib_map, ext_chg, c2a_mids, nm_map, guard,
        formula_fn, key_fn, mass_fn,
    )
    audit['stats'] = stats
    audit['fired'] = fired
    audit['seconds'] = round(_r2t.time() - t0, 2)

    if not rerun:
        res.to_csv(_r2o.path.join(work, 'plan_r2_dryrun.csv'), index=False)
        audit['status'] = 'commit_dry_run_ok'
        print(f'[r2_swap] commit dry run ok (submission.csv unchanged): would_change={stats["changed"]} | stats={_r2j.dumps(stats)}', flush=True)
    else:
        if stats['changed'] > 0:
            _r2sh.copyfile(sub_path, _r2o.path.join(work, 'submission_pre_plan_r2.csv'))
            tmp_out = sub_path + '.r2_tmp'
            res.to_csv(tmp_out, index=False)
            assert _r2pd.read_csv(tmp_out, dtype=str, keep_default_na=False).equals(res), 'Plan R2 CSV round-trip mismatch'
            _r2o.replace(tmp_out, sub_path)
            audit['status'] = 'written'
        else:
            audit['status'] = 'no_fire'
        print(f'[r2_swap] rerun {audit["status"]}: changed={stats["changed"]} | stats={_r2j.dumps(stats)}', flush=True)

    with open(_r2o.path.join(work, 'plan_r2_audit.json'), 'w', encoding='utf-8') as _f:
        _r2j.dump(audit, _f, indent=2, default=str)
    return audit


if R2_ON:
    try:
        _PLAN_R2_AUDIT = _run_plan_r2()
    except Exception:
        _r2tb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[r2_swap] failed in rerun: exact 0.532 submission.csv kept', flush=True)
'''
    ast.parse(code)
    z = base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii')
    wrapped = (
        "# Cell 42 (Plan R2): Calibrated 12-Arch Rank-1 Swap STRICTLY on nonweak (NO weak swaps, NO c2a veto, packed <1MB)\n"
        "import base64 as _r2_b64, zlib as _r2_z\n"
        f"_R2_Z = {z!r}\n"
        "exec(compile(_r2_z.decompress(_r2_b64.b64decode(_R2_Z)).decode('utf-8'), 'plan_r2_nonweak_swap.py', 'exec'), globals())\n"
    )
    ast.parse(wrapped)
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': to_lines(wrapped),
    }


def strip_outputs(nb: dict) -> dict:
    clean = copy.deepcopy(nb)
    for c in clean['cells']:
        if c.get('cell_type') == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    return clean


def build_both():
    nb_532 = json.loads(SRC_532.read_text(encoding='utf-8'))
    nb_a = json.loads(BASE_A.read_text(encoding='utf-8'))

    assert len(nb_532['cells']) == 43, f"Expected 43 cells in 0.532, got {len(nb_532['cells'])}"
    assert len(nb_532['metadata']['kaggle']['dataSources']) == 26
    assert nb_532['metadata']['kaggle'].get('isInternetEnabled') is False

    # Pre-verify fast Cell 34 from Plan A (used in Plan R2)
    cell34_fast = copy.deepcopy(nb_a['cells'][33])
    assert 'Plan A opt' in ''.join(cell34_fast['source']), 'Unexpected Plan A Cell 33'
    cell34_fast['outputs'] = []
    cell34_fast['execution_count'] = None

    cell41_exact = patch_cell41_export_only(nb_532['cells'][41])

    # ---------- Build Plan R1 ----------
    nb_r1 = strip_outputs(nb_532)
    nb_r1['cells'][0] = make_banner(
        nb_532['cells'][0],
        'CASMI 2026 · Plan R1 (Weak-Stratum Recall Expansion + 8-Arch Neural Selection, Strict KEEP1=True)',
        [
            'Base: 100% EXACT 0.532 12-Arch math (`SPEC_W=0.12`, `w_log=0.31`, `alpha_jn=0.45`, `nonweak` 100% unchanged).',
            'Targets ONLY `weak` (`restpos`, ~270/400 mols) where Ranks 2-25 currently hold ~0.001 total MRR.',
            'Cell 33 dumps top-15 analog SMILES; Cell 34 prioritizes `notrestpos` first + `weak` next (`BUDGET_S=4800s`).',
            'Cell 42 gathers up to 20 unseen candidates (`VT0` + `analog` + `outsiders`), scores `[5 anchors + 20 fresh]` via ALL 8 `cosmorin` SOTA models in an exact K=25 window, and merges with STRICT `KEEP1=True`.',
            'Inputs: Exact 26 original inputs of 0.532 (NO new dataset needed), GPU On, Internet Off, < 1 MB source.',
        ],
    )
    nb_r1['cells'][33] = patch_cell33_analog_head15(nb_r1['cells'][33])
    nb_r1['cells'][34] = patch_cell34_vt_priority_for_r1(nb_r1['cells'][34])
    nb_r1['cells'][41] = cell41_exact
    nb_r1['cells'].insert(42, make_cell42_plan_r1())
    assert len(nb_r1['cells']) == 44

    r1_txt = json.dumps(nb_r1, ensure_ascii=False, indent=1)
    assert len(r1_txt.encode('utf-8')) < 1_000_000, f'Plan R1 >= 1 MB: {len(r1_txt.encode("utf-8"))}'
    OUT_R1.write_text(r1_txt, encoding='utf-8')

    # ---------- Build Plan R2 ----------
    nb_r2 = strip_outputs(nb_532)
    nb_r2['cells'][0] = make_banner(
        nb_532['cells'][0],
        'CASMI 2026 · Plan R2 (Calibrated 12-Arch Rank-1 Swap STRICTLY on `nonweak`, NO weak swaps, NO c2a veto)',
        [
            'Base: 100% EXACT 0.532 12-Arch math (`SPEC_W=0.12`, `w_log=0.31`, `alpha_jn=0.45`, NO ICE/GL dilution, NO c2a veto).',
            'Cell 34 uses verified Plan A fast `notrestpos` pre-filter (saves ~45 min, exact 0.532 parity).',
            'Cell 42 targets ONLY `nonweak & lib < 0.80 & not c2a & not extlib` (ZERO `weak` molecules touched!).',
            '3 calibrated arms (`CAP=12`): Arm 1 (ICE-blind neg same-formula), Arm 2 (ICE-covered dual same-formula), Arm 3 (cross-formula Ranks 2-5 with timsTOF exact-mass gate |ppm - (-1.5)| <= 4.0).',
            'Inputs: Exact 26 original inputs of 0.532 (NO new dataset needed), GPU On, Internet Off, < 1 MB source.',
        ],
    )
    nb_r2['cells'][34] = cell34_fast
    nb_r2['cells'][41] = copy.deepcopy(cell41_exact)
    nb_r2['cells'].insert(42, make_cell42_plan_r2())
    assert len(nb_r2['cells']) == 44

    r2_txt = json.dumps(nb_r2, ensure_ascii=False, indent=1)
    assert len(r2_txt.encode('utf-8')) < 1_000_000, f'Plan R2 >= 1 MB: {len(r2_txt.encode("utf-8"))}'
    OUT_R2.write_text(r2_txt, encoding='utf-8')

    for name, path, nb in [('Plan R1', OUT_R1, nb_r1), ('Plan R2', OUT_R2, nb_r2)]:
        sz = path.stat().st_size
        print(f'[OK] {name:8s} -> {path.name:48s} | cells={len(nb["cells"])} | ds={len(nb["metadata"]["kaggle"]["dataSources"])} | bytes={sz:,} ({sz/1024:.1f} KB)')


if __name__ == '__main__':
    build_both()
