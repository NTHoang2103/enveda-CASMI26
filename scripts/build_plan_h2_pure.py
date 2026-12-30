"""
Build Plan H2-Pure directly on top of the exact unmodified 0.532 12-Arch math
(da_chay/casmi26-0532-repro-iter17-keep1.ipynb — 26 dataSources):

  final/casmi26-0532-planH2-pure-12arch-swap.ipynb
  - Keeps 100% EXACT 0.532 scoring math through Cell 41:
    * SPEC_W = 0.12 (unchanged)
    * Cell 41 = EXACT 12-Arch (8 cosmorin + 4 jn4, w_log=0.31, alpha_jn=0.45,
      rrf_alpha=0.25, KEEP1=True) — ONLY exports _NEON17_STATE.
    * ZERO ICE/GL dilution in Cell 41 (avoids the -0.001 loss in Plan H1)
    * ZERO c2a Veto (avoids the -0.003 loss in Plan H3)
    * Fast Cell 34 (VT0 pre-filtered to notrestpos from verified Plan A, saves ~1h CPU)
  - Adds ONLY Cell 42 (Ultra-Strict Tri-Family Rank-1 Swap, CAP=8):
    * Non-c2a, non-ExtLib, lib_max < 0.80, strictly same-formula distinct-key isomers.
    * Pos (ICE/GL covered): >=7/8 cosmorin (dz_self>=0.80), >=3/4 jn4 (dz_jn4>=0.45),
      ICE/GL non-negative (min_phys>=0.0, avg_phys>=0.30), dz_12>=0.90.
    * Neg (ICE-blind missed by c2a): >=7/8 cosmorin (dz_self>=0.90), >=3/4 jn4
      (dz_jn4>=0.40), dz_12>=0.95.
  - Packs Cell 41 & Cell 42 losslessly under Kaggle's 1 MB kernel source limit.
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
OUT_H2P = ROOT / 'final' / 'casmi26-0532-planH2-pure-12arch-swap.ipynb'


def to_lines(text: str):
    ls = text.splitlines(keepends=True)
    return ls if ls else ['']


def make_banner(orig_cell0: dict, title: str, bullets: list) -> dict:
    orig = ''.join(orig_cell0['source'])
    banner = f"# {title}\n\n" + '\n'.join(f"- {b}" for b in bullets) + "\n\n---\n\n"
    out = copy.deepcopy(orig_cell0)
    out['source'] = to_lines(banner + orig)
    return out


def patch_cell41_export_only(cell41: dict) -> dict:
    """Keep 100% bit-for-bit identical 12-Arch scoring math of 0.532, ONLY export
    _NEON17_STATE and pack losslessly (lzma+b85) under Kaggle's 1 MB source limit."""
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


def make_cell42_h2_pure() -> dict:
    code = r'''# ===== Plan H2-Pure: Ultra-Strict Tri-Family Rank-1 Swap on EXACT 0.532 12-Arch Base (CAP=8, NO Veto) =====
# Only swaps same-formula Rank-1 <-> challenger on non-c2a, non-ExtLib, lib_max < 0.80 molecules when ALL 3
# independent model families agree strongly:
#   - Pos (ICE/GL covered): >=7/8 cosmorin (dz_self >= 0.80), >=3/4 jn4 (dz_jn4 >= 0.45),
#     ICEBERG/GLACIER non-negative (min_phys >= 0.0, avg_phys >= 0.30), dz_12 >= 0.90.
#   - Neg (ICE-blind missed by c2a): >=7/8 cosmorin (dz_self >= 0.90), >=3/4 jn4 (dz_jn4 >= 0.40), dz_12 >= 0.95.

TF_CAP = 8
TF_LIB_GUARD = 0.80
TF_MIN_COSMO_POS = 7
TF_MIN_DZ_SELF_POS = 0.80
TF_MIN_JN4_POS = 3
TF_MIN_DZ_JN4_POS = 0.45
TF_MIN_AVG_PHYS = 0.30
TF_MIN_EACH_PHYS = 0.00
TF_MIN_DZ_12_POS = 0.90

TF_MIN_COSMO_NEG = 7
TF_MIN_DZ_SELF_NEG = 0.90
TF_MIN_JN4_NEG = 3
TF_MIN_DZ_JN4_NEG = 0.40
TF_MIN_DZ_12_NEG = 0.95

TF_START_MAX_H = 8.85
TF_ABORT_H = 8.92

import collections as _tfc, json as _tfj, math as _tfm, os as _tfo, time as _tft, traceback as _tftb
import numpy as _tfnp, pandas as _tfpd

_TF_BAD = frozenset(('', 'C', 'CC', 'CCC'))
_TF_JN4_KEYS = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')


def _tf_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _tfm.nan
    return v if _tfm.isfinite(v) else _tfm.nan


def _tf_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc = {}, {}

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

    return formula, key


def _tf_z(L, d):
    a = _tfnp.array([_tf_f(d.get(s)) if d else _tfm.nan for s in L], dtype=_tfnp.float64)
    ok = _tfnp.isfinite(a)
    if int(ok.sum()) < 2:
        return {s: _tfm.nan for s in L}
    sd = float(_tfnp.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else _tfm.nan) for s, o in zip(L, ok)}
    mu = float(_tfnp.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else _tfm.nan) for s, v, o in zip(L, a, ok)}


def _tf_lists(path):
    if not _tfo.path.isfile(path):
        return {}
    d = _tfpd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    return {str(m): [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(d.molecule_id, d[col])}


def _tf_extlib_r1_changed(work):
    p_pre = _tfo.path.join(work, 'submission_pre_apex_extlib.csv')
    p_pu = _tfo.path.join(work, 'submission_pre_uniq.csv')
    if not (_tfo.path.isfile(p_pre) and _tfo.path.isfile(p_pu)):
        return set()
    pr, pu = _tf_lists(p_pre), _tf_lists(p_pu)
    return {str(m) for m, l1 in pu.items() if l1 and pr.get(m) and pr[m][0] != l1[0]}


def _tf_libmax(work, g):
    lm = {}
    p = _tfo.path.join(work, 'frozen_candidate_evidence.parquet')
    if _tfo.path.isfile(p):
        ev = _tfpd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _run_tf_pure(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _tft.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600.0
    sub_path = _tfo.path.join(work, 'submission.csv')
    sub = _tfpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
    ids = [str(m) for m in sub.molecule_id]

    audit = dict(label='Plan H2-Pure', rerun=rerun, session_h=round(el, 3), cap=TF_CAP, lib_guard=TF_LIB_GUARD, swapped=[], stats={}, reason=None)
    if rerun and el > TF_START_MAX_H:
        audit['reason'] = f'session {el:.2f}h > {TF_START_MAX_H}h'
        print(f'[tf_pure] SKIPPED: {audit["reason"]}', flush=True)
        return audit

    S = g.get('_C2_E160_STATE')
    NS = g.get('_NEON17_STATE')
    if not isinstance(S, dict) or not isinstance(NS, dict) or not NS.get('mols'):
        audit['reason'] = 'missing _C2_E160_STATE or _NEON17_STATE'
        print(f'[tf_pure] SKIPPED: {audit["reason"]}', flush=True)
        return audit
    if rerun and NS.get('is_selftest'):
        audit['reason'] = 'neon17 only ran selftest in rerun'
        print(f'[tf_pure] SKIPPED: {audit["reason"]}', flush=True)
        return audit

    nmols = NS['mols']
    formula, key = _tf_chem()
    lib = _tf_libmax(work, g)
    ext_chg = _tf_extlib_r1_changed(work) if rerun else set()
    guard = TF_LIB_GUARD if rerun else None
    deadline = float(g.get('NB_T0', t0)) + TF_ABORT_H * 3600.0 if rerun else float('inf')

    final = {m: [t for t in str(x).split(';') if t] for m, x in zip(ids, sub[col])}
    c2a_mids = set()
    c2a_p = _tfo.path.join(work, 'c2a_real_audit.json')
    if _tfo.path.isfile(c2a_p):
        try:
            c2a_mids = {str(e['mid']) for e in (_tfj.load(open(c2a_p)).get('fired') or []) if 'mid' in e}
        except Exception:
            c2a_mids = set()

    jn4_dicts = [S.get(k) or {} for k in _TF_JN4_KEYS]
    ice_all = S.get('_ice_out') or {}
    gl_all = S.get('_gl_out') or {}
    st = _tfc.Counter()
    candidates = []

    for mid, L0 in final.items():
        if _tft.time() > deadline:
            st['time_abort'] += 1
            break
        if mid in c2a_mids:
            st['c2a_kept'] += 1
            continue
        nd = nmols.get(mid)
        if not nd:
            continue
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _TF_BAD:
            continue
        st['seen'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        if mid in ext_chg:
            st['extlib_guarded'] += 1
            continue

        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _TF_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1

        s_self = nd.get('sig_self') or {}
        s_12 = nd.get('sig_12') or {}
        s_jnz = nd.get('jn4_z') or {}
        s_mods = nd.get('self_models') or {}
        if not (s_self and s_12 and s_jnz and len(s_mods) >= 7):
            st['incomplete_neon'] += 1
            continue

        n4_m = [d.get(mid) or {} for d in jn4_dicts]
        if sum(bool(d) for d in n4_m) < 3:
            st['incomplete_jn4'] += 1
            continue

        di, dg = ice_all.get(mid) or {}, gl_all.get(mid) or {}
        zi = _tf_z(L, di) if any(v is not None for v in di.values()) else {}
        zg = _tf_z(L, dg) if any(v is not None for v in dg.values()) else {}
        has_phys = bool(zi) or bool(zg)

        sl0, s12_0, jn0 = _tf_f(s_self.get(lead)), _tf_f(s_12.get(lead)), _tf_f(s_jnz.get(lead))
        if not (_tfm.isfinite(sl0) and _tfm.isfinite(s12_0) and _tfm.isfinite(jn0)):
            continue

        best_c = None
        for c in same:
            slc, s12_c, jnc = _tf_f(s_self.get(c)), _tf_f(s_12.get(c)), _tf_f(s_jnz.get(c))
            if not (_tfm.isfinite(slc) and _tfm.isfinite(s12_c) and _tfm.isfinite(jnc)):
                continue
            dz_self = slc - sl0
            dz_12 = s12_c - s12_0
            dz_jn4 = jnc - jn0

            c_votes, c_tot = 0, 0
            for md in s_mods.values():
                a, b = _tf_f(md.get(c)), _tf_f(md.get(lead))
                if _tfm.isfinite(a) and _tfm.isfinite(b):
                    c_tot += 1
                    if a > b:
                        c_votes += 1
            j_votes, j_tot = 0, 0
            for md in n4_m:
                a, b = _tf_f(md.get(c)), _tf_f(md.get(lead))
                if _tfm.isfinite(a) and _tfm.isfinite(b):
                    j_tot += 1
                    if a > b:
                        j_votes += 1

            if has_phys:
                p_dzs = []
                for zp in (zi, zg):
                    if zp:
                        a, b = _tf_f(zp.get(c)), _tf_f(zp.get(lead))
                        if _tfm.isfinite(a) and _tfm.isfinite(b):
                            p_dzs.append(a - b)
                if not p_dzs:
                    continue
                avg_phys = float(sum(p_dzs) / len(p_dzs))
                min_phys = float(min(p_dzs))
                if not (
                    c_votes >= TF_MIN_COSMO_POS
                    and dz_self >= TF_MIN_DZ_SELF_POS
                    and j_votes >= TF_MIN_JN4_POS
                    and dz_jn4 >= TF_MIN_DZ_JN4_POS
                    and avg_phys >= TF_MIN_AVG_PHYS
                    and min_phys >= TF_MIN_EACH_PHYS
                    and dz_12 >= TF_MIN_DZ_12_POS
                ):
                    continue
                branch = 'pos_trifamily'
                p_info = round(avg_phys, 4)
            else:
                if not (
                    c_votes >= TF_MIN_COSMO_NEG
                    and dz_self >= TF_MIN_DZ_SELF_NEG
                    and j_votes >= TF_MIN_JN4_NEG
                    and dz_jn4 >= TF_MIN_DZ_JN4_NEG
                    and dz_12 >= TF_MIN_DZ_12_NEG
                ):
                    continue
                branch = 'neg_12arch'
                p_info = None

            score_key = (dz_12, min(dz_self, dz_jn4), -L.index(c))
            if best_c is None or score_key > best_c[0]:
                best_c = (score_key, dict(
                    mid=mid, lead=lead, chal=c, rank=L.index(c) + 1, branch=branch,
                    dz_12=round(dz_12, 4), dz_self=round(dz_self, 4), dz_jn4=round(dz_jn4, 4),
                    avg_phys=p_info, cosmo_votes=f'{c_votes}/{c_tot}', jn4_votes=f'{j_votes}/{j_tot}',
                    lib=round(lib.get(mid, 0.0), 4),
                ))

        if best_c is None:
            continue
        e_pick = best_c[1]
        kl, kc = key(e_pick['lead']), key(e_pick['chal'])
        if kl is None or kc is None or kl == kc:
            st['same_key_only'] += 1
            continue
        st['eligible'] += 1
        candidates.append((best_c[0], e_pick))

    candidates.sort(key=lambda t: (-t[0][0], -t[0][1], t[1]['mid']))
    chosen = [e for _, e in candidates[:TF_CAP]]
    picks = {e['mid']: (e['lead'], e['chal']) for e in chosen}
    audit['swapped'] = chosen
    audit['stats'] = dict(st, swap_eligible=len(candidates), swap_fired=len(chosen))

    def _apply_swap(m, x):
        if m not in picks:
            return x
        L = [t for t in str(x).split(';') if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])

    out_col = [_apply_swap(m, x) for m, x in zip(ids, sub[col])]
    res = sub.assign(**{col: out_col})
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub[col], res[col]):
        _la, _lb = str(_a).split(';'), str(_b).split(';')
        assert _tfc.Counter(_la) == _tfc.Counter(_lb)
        if _a != _b:
            assert len(set(_lb)) == len(_lb) and all(_lb)

    audit['changed'] = int(sum(a != b for a, b in zip(sub[col], res[col])))
    audit['seconds'] = round(_tft.time() - t0, 2)
    _tfj.dump(audit, open(_tfo.path.join(work, 'tf_pure_audit.json'), 'w'), indent=1, default=str)

    if not rerun:
        res.to_csv(_tfo.path.join(work, 'tf_pure_dryrun.csv'), index=False)
        print(f'[tf_pure] commit dry run ok (submission.csv unchanged): would_change={audit["changed"]} | stats={_tfj.dumps(audit["stats"])}', flush=True)
        return audit

    if not picks:
        print(f'[tf_pure] NO CHANGE (exact 0.532 list kept): stats={_tfj.dumps(audit["stats"])}', flush=True)
        return audit

    sub.to_csv(_tfo.path.join(work, 'submission_pre_tf_pure.csv'), index=False)
    tmp = sub_path + '.tfp_tmp'
    res.to_csv(tmp, index=False)
    assert _tfpd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _tfo.replace(tmp, sub_path)
    print(f'[tf_pure] APPLIED: swapped={audit["changed"]} | stats={_tfj.dumps(audit["stats"])}', flush=True)
    for e in audit['swapped']:
        print('[tf_pure-swap]', _tfj.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'tf_pure_test':
    try:
        _run_tf_pure()
    except Exception:
        _tftb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[tf_pure] unexpected error in scoring rerun: exact 0.532 submission.csv kept', flush=True)
'''
    ast.parse(code)
    z_b64 = base64.b64encode(zlib.compress(code.encode('utf-8'), level=9)).decode('ascii')
    wrapped = (
        "# Cell 42 (Plan H2-Pure): Ultra-Strict Tri-Family Rank-1 Swap (CAP=8, NO Veto, packed <1MB)\n"
        "import base64 as _tfp_b64, zlib as _tfp_z\n"
        f"_TFP_Z = {z_b64!r}\n"
        "exec(compile(_tfp_z.decompress(_tfp_b64.b64decode(_TFP_Z)).decode('utf-8'), 'tf_pure_cell42.py', 'exec'), globals())\n"
    )
    ast.parse(wrapped)
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': to_lines(wrapped),
    }


def main():
    nb532 = json.load(open(SRC_532, encoding='utf-8'))
    nbA = json.load(open(BASE_A, encoding='utf-8'))
    assert len(nb532['cells']) == 43, f'Expected 43 cells, got {len(nb532["cells"])}'

    nb = copy.deepcopy(nb532)
    nb['cells'][0] = make_banner(
        nb532['cells'][0],
        'CASMI 2026 · Plan H2-Pure (EXACT 0.532 12-Arch Base + Ultra-Strict Tri-Family Swap CAP=8)',
        [
            'Giữ NGUYÊN 100% công thức chấm điểm của `0.532` (SPEC_W=0.12, Cell 41 đúng `12-Arch` `w_log=0.31` KHÔNG pha loãng `ICE/GL`, KHÔNG Veto `c2a`).',
            'Giữ tối ưu lọc trước `notrestpos` ở Cell 34 (`VT0`, tiết kiệm ~1 giờ CPU mà giữ nguyên kết quả).',
            'Chỉ thêm Cell 42 (**Tri-Family Rank-1 Swap siêu chặt, `CAP=8`**): yêu cầu `>=7/8 cosmorin (dz>=0.80)`, `>=3/4 jn4 (dz>=0.45)`, `ICE/GL` đều không âm (`min>=0.0, avg>=0.30`), `dz_12>=0.90`, loại trừ `c2a`, `lib>=0.80`, `ExtLib`.',
            'Nén không mất mát Cell 41 & Cell 42 để tổng mã nguồn < 985 KB (an toàn dưới ngưỡng 1 MB của Kaggle).',
        ],
    )
    nb['cells'][34] = copy.deepcopy(nbA['cells'][33])  # fast VT0
    nb['cells'][41] = patch_cell41_export_only(nb['cells'][41])
    nb['cells'].insert(42, make_cell42_h2_pure())

    json.dump(nb, open(OUT_H2P, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # Full static & structural verification
    nb_chk = json.load(open(OUT_H2P, encoding='utf-8'))
    assert len(nb_chk['cells']) == 44, len(nb_chk['cells'])
    assert len(nb_chk['metadata']['kaggle']['dataSources']) == 26
    assert nb_chk['metadata']['kaggle']['isInternetEnabled'] is False
    for i, c in enumerate(nb_chk['cells']):
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        ast.parse(src)
        if i == 2:
            assert 'POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12' in src
        elif i == 34:
            m = re.search(r"b85decode\('([^']+)'\)", src)
            msha = re.search(r"hexdigest\(\) == '([0-9a-f]{64})'", src)
            body = lzma.decompress(base64.b85decode(m.group(1)))
            assert hashlib.sha256(body).hexdigest() == msha.group(1)
            assert 'ONLY_MIDS' in body.decode('utf-8')
        elif i == 41:
            m = re.search(r"b85decode\('([^']+)'\)", src)
            msha = re.search(r"hexdigest\(\) == '([0-9a-f]{64})'", src)
            body = lzma.decompress(base64.b85decode(m.group(1)))
            assert hashlib.sha256(body).hexdigest() == msha.group(1)
            dec41 = body.decode('utf-8')
            ast.parse(dec41)
            assert 'NEON17_W_LOG = 0.31' in dec41
            assert 'jn6_weights_both' not in dec41
            assert '_NEON17_STATE' in dec41
        elif i == 42:
            m = re.search(r"_TFP_Z = '([A-Za-z0-9+/=]+)'", src)
            dec42 = zlib.decompress(base64.b64decode(m.group(1))).decode('utf-8')
            ast.parse(dec42)
            assert 'TF_CAP = 8' in dec42
            assert 'TF_MIN_COSMO_POS = 7' in dec42
    assert '000-v66ag-proof.json' in ''.join(nb_chk['cells'][-1]['source'])
    nb_no_out = dict(nb_chk, cells=[dict(c, outputs=[]) if c['cell_type'] == 'code' else c for c in nb_chk['cells']])
    no_out_b = len(json.dumps(nb_no_out, ensure_ascii=False).encode('utf-8'))
    assert no_out_b < 1_000_000, f'Too big: {no_out_b}'
    print(f'[OK] Verified {OUT_H2P.name}: 44 cells, 26 dataSources, source_json={no_out_b:,}B (<1MB), exact 12-Arch + CAP=8 passed!')


if __name__ == '__main__':
    main()
