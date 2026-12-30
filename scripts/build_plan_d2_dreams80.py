"""
Build Plan D2 directly on top of the EXACT unmodified 0.532 12-Arch math
(da_chay/casmi26-0532-repro-iter17-keep1.ipynb) + Plan A fast Cell 34 VT0 +
hengck23 DreaMS dataset (datasetVersion 20192422, 27th input):

  final/casmi26-0532-planD2-dreams80-rescue.ipynb
  - Keeps 100% EXACT 0.532 scoring math through Cell 41 (`SPEC_W=0.12`, `w_log=0.31`,
    `alpha_jn=0.45`, `rrf_alpha=0.25`, `KEEP1=True`), with fast Cell 34 VT0 (`notrestpos`).
  - Drops Layer 2 (`DreaMS-NN`) completely (proved +0.00000 / -0.00038 on clean benchmark).
  - Applies ONLY Layer 1 (Cross-Instrument Exact-Mass Rescue against 231,104 MassSpecGym
    spectra, NIST-clean, 100% offline), calibrated directly from Report 5 (real timsTOF):
      * sim>=0.85, ppm<=10 -> 95.5% precision (112 hits on 250 real timsTOF)
      * sim>=0.80, ppm<=12 -> 92.2% precision (142 hits on 250 real timsTOF, +60% vs 0.88)
    Rules (strictly on `lib_max < 0.80 & not extlib & not c2a`, capped at CAP=20):
      * Tier A (R1 promote): candidate already in top25[1:] AND sim>=0.85 AND ppm<=10.0 AND dz_12>=-0.35 -> Rank 1
      * Tier B1 (R2 move, KEEP1=True): candidate already in top25[2:] AND sim>=0.80 AND ppm<=12.0 -> Rank 2
      * Tier B2 (R2 out-of-pool insert, KEEP1=True): candidate NOT in top25 AND sim>=0.82 AND ppm<=10.0 -> insert at Rank 2
  - Fixes Plan D1's `molecule_id` column typo in Commit `enveda-np-examples` diagnostic.
  - Strictly < 1 MB stripped-output source JSON.
"""
import ast
import base64
import copy
import hashlib
import json
import lzma
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_532 = ROOT / 'da_chay' / 'casmi26-0532-repro-iter17-keep1.ipynb'
BASE_A = ROOT / 'final' / 'casmi26-0-531-planA-fast-fullbudget.ipynb'
OUT_D2 = ROOT / 'final' / 'casmi26-0532-planD2-dreams80-rescue.ipynb'
DREAMS_DS_ID = 20192422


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
    """Keep 100% bit-for-bit identical 0.532 12-Arch math, ONLY export _NEON17_STATE + pack <1MB."""
    src = ''.join(cell41['source'])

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


def make_cell42_dreams_d2() -> dict:
    code = r'''# ===== Plan D2: DreaMS 0.80 Cross-Instrument Exact-Mass Rescue ONLY (Layer 2 OFF) =====
# Calibrated directly from Debug Benchmark Report 5 on 250 real Enveda timsTOF molecules:
#   sim>=0.85 & ppm<=10 -> 95.5% precision | sim>=0.80 & ppm<=12 -> 92.2% precision (+60% more hits vs 0.88).
# Layer 2 (DreaMS-NN) is intentionally OFF (proved +0.00000/-0.00038 on clean benchmark).
# Fails closed cleanly on rerun if dataset is absent or session exceeds DREAMS_START_MAX_H.

DREAMS_D2_ON = True
DREAMS_LIB_GUARD = 0.80
DREAMS_TOP_K = 15
DREAMS_BATCH_SPEC = 128
DREAMS_MAX_POS_SPECS_PER_MOL = 16

# Tier A (Rank-1 promote of candidate already in top25[1:]): 95.5% precision band
DREAMS_R1_SIM = 0.85
DREAMS_R1_PPM = 10.0
DREAMS_R1_MIN_DZ12 = -0.35

# Tier B1 (Rank-2 move of candidate already in top25[2:], KEEP1=True): 92.2% precision band
DREAMS_R2_SIM = 0.80
DREAMS_R2_PPM = 12.0

# Tier B2 (Out-of-pool Rank-2 insert, KEEP1=True): high-precision cross-instrument rescue
DREAMS_INSERT_SIM = 0.82
DREAMS_INSERT_PPM = 10.0

DREAMS_RESCUE_CAP = 20
DREAMS_START_MAX_H = 8.75

import collections as _dmc, gc as _dmgc, importlib.util as _dmiu, json as _dmj
import math as _dmm, os as _dmo, pickle as _dmpk, shutil as _dmsh, sys as _dmsys, time as _dmt, traceback as _dmtb
from pathlib import Path as _dmP
import numpy as _dmnp, pandas as _dmpd


def _dm_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _dmm.nan
    return v if _dmm.isfinite(v) else _dmm.nan


def _dm_chem():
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
                if m is not None:
                    Chem.RemoveStereochemistry(m)
                    kc[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14] or None
                else:
                    kc[s] = None
            except Exception:
                kc[s] = None
        return kc[s]

    return valid, key


def _dm_lists(path):
    if not _dmo.path.isfile(path):
        return {}
    d = _dmpd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    return {str(m): [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(d.molecule_id, d[col])}


def _dm_extlib_r1_changed(work):
    p_pre = _dmo.path.join(work, 'submission_pre_apex_extlib.csv')
    p_pu = _dmo.path.join(work, 'submission_pre_uniq.csv')
    if not (_dmo.path.isfile(p_pre) and _dmo.path.isfile(p_pu)):
        return set()
    pr, pu = _dm_lists(p_pre), _dm_lists(p_pu)
    return {str(m) for m, l1 in pu.items() if l1 and pr.get(m) and pr[m][0] != l1[0]}


def _dm_c2a_mids(work):
    p = _dmo.path.join(work, 'c2a_real_audit.json')
    if not _dmo.path.isfile(p):
        return set()
    try:
        return {str(e['mid']) for e in (_dmj.load(open(p)).get('fired') or []) if 'mid' in e}
    except Exception:
        return set()


def _dm_libmax(work, g):
    lm = {}
    p = _dmo.path.join(work, 'frozen_candidate_evidence.parquet')
    if _dmo.path.isfile(p):
        ev = _dmpd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _find_dreams_dir(assets_root='/kaggle/input'):
    req = (
        'embedding_model_state_dict.pt',
        'MassSpecGym_DreaMS_embeddings.npy',
        'MassSpecGym_DreaMS_meta.pkl',
        'dreams_minimal_model.py',
    )
    root = _dmP(assets_root)
    if not root.exists():
        return None
    for ckpt in sorted(root.rglob('embedding_model_state_dict.pt'), key=lambda p: len(str(p))):
        d = ckpt.parent
        if all((d / f).is_file() for f in req):
            return d
    return None


def _load_dreams_mod(dreams_dir):
    dstr = str(dreams_dir)
    if dstr not in _dmsys.path:
        _dmsys.path.insert(0, dstr)
    spec = _dmiu.spec_from_file_location('dreams_minimal_model', str(_dmP(dreams_dir) / 'dreams_minimal_model.py'))
    mod = _dmiu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _embed_spectra_batched(dmod, model, rows_list, batch_size=DREAMS_BATCH_SPEC):
    import torch
    valid_meta, preproc = [], []
    for row in rows_list:
        try:
            mzs = _dmnp.asarray(row['ms2_mzs'], dtype=_dmnp.float32)
            ints = _dmnp.asarray(row['ms2_normalized_intensities'], dtype=_dmnp.float32)
            pmz = float(row['precursor_mz'])
            if len(mzs) < 3 or len(mzs) != len(ints) or not (_dmm.isfinite(pmz) and pmz > 0.0):
                continue
            preproc.append(dmod.preprocess_spectrum(mzs, ints, pmz))
            valid_meta.append(row)
        except Exception:
            continue
    if not preproc:
        return [], _dmnp.zeros((0, 1024), dtype=_dmnp.float32)
    embs = []
    with torch.inference_mode():
        for i in range(0, len(preproc), batch_size):
            bx = _dmnp.stack(preproc[i:i + batch_size])
            embs.append(_dmnp.asarray(dmod.embed_preprocessed(model, bx), dtype=_dmnp.float32))
    return valid_meta, _dmnp.concatenate(embs, axis=0)


def _dreams_cosine_knn(q_emb, ref_emb, k=DREAMS_TOP_K, q_bs=512, r_bs=16384):
    import torch
    import torch.nn.functional as F
    if len(q_emb) == 0:
        return _dmnp.zeros((0, k), dtype=_dmnp.int64), _dmnp.zeros((0, k), dtype=_dmnp.float32)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_all = F.normalize(torch.as_tensor(q_emb, dtype=torch.float32), dim=1)
    r_all = F.normalize(torch.as_tensor(_dmnp.array(ref_emb, copy=False), dtype=torch.float32), dim=1)
    out_idx, out_sc = [], []
    for q0 in range(0, len(q_all), q_bs):
        q1 = min(q0 + q_bs, len(q_all))
        q = q_all[q0:q1].to(dev)
        best_sc = torch.full((len(q), k), -float('inf'), dtype=torch.float32, device=dev)
        best_ix = torch.full((len(q), k), -1, dtype=torch.long, device=dev)
        for r0 in range(0, len(r_all), r_bs):
            r1 = min(r0 + r_bs, len(r_all))
            r = r_all[r0:r1].to(dev)
            sim = q @ r.T
            ck = min(k, r1 - r0)
            sc, ix = torch.topk(sim, k=ck, dim=1, largest=True, sorted=True)
            ix = ix + r0
            best_sc, order = torch.topk(torch.cat([best_sc, sc], dim=1), k=k, dim=1, largest=True, sorted=True)
            best_ix = torch.gather(torch.cat([best_ix, ix], dim=1), dim=1, index=order)
        out_idx.append(best_ix.cpu())
        out_sc.append(best_sc.cpu())
    del q_all, r_all
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _dmnp.concatenate([t.numpy() for t in out_idx], axis=0), _dmnp.concatenate([t.numpy() for t in out_sc], axis=0)


def _apply_dreams_d2(sub_df, col, pos_hits_by_mid, neon_mols, lib_map, ext_chg, c2a_mids, guard, valid_fn, key_fn):
    """Apply ONLY Layer 1 (Cross-Instrument Exact-Mass Rescue at sim>=0.80) cleanly."""
    st = _dmc.Counter()
    ids = [str(m) for m in sub_df['molecule_id']]
    lists = {m: [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(ids, sub_df[col])}

    rescue_cands = []
    for mid in ids:
        if mid in c2a_mids:
            st['skip_c2a'] += 1; continue
        if mid in ext_chg:
            st['skip_extlib'] += 1; continue
        if guard is not None and lib_map.get(mid, 0.0) >= guard:
            st['skip_guard'] += 1; continue
        L = lists.get(mid) or []
        if len(L) < 2:
            continue
        hits = pos_hits_by_mid.get(mid)
        if not hits:
            st['no_pos_hits'] += 1; continue
        exact = [
            h for h in hits
            if h.get('adduct_match') and _dmm.isfinite(h.get('ppm', _dmm.nan))
            and h['ppm'] <= DREAMS_R2_PPM and h['sim'] >= DREAMS_R2_SIM
        ]
        if not exact:
            continue
        best = max(exact, key=lambda h: (h['sim'], -h['ppm']))
        rescue_cands.append((best['sim'], -best['ppm'], mid, best))

    rescue_cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    rescued_mids = set()
    inserted_mids = set()
    rescue_log = []

    for _, _, mid, hit in rescue_cands:
        if len(rescued_mids) >= DREAMS_RESCUE_CAP:
            st['rescue_capped'] += 1
            break
        L = list(lists[mid])
        top25 = L[:25]
        ref_k14 = str(hit.get('ref_k14') or '')[:14]
        ref_smi = str(hit.get('ref_smiles') or '').strip()
        if not ref_k14 or ';' in ref_smi:
            continue
        top_keys = [key_fn(s) for s in top25]
        lead = top25[0]
        kl = top_keys[0]
        sim, ppm = float(hit['sim']), float(hit['ppm'])
        s12_map = ((neon_mols.get(mid) or {}).get('sig_12')) or {}

        if kl == ref_k14:
            st['already_r1'] += 1
            continue

        if ref_k14 in top_keys[1:]:
            j = 1 + top_keys[1:].index(ref_k14)
            chal = top25[j]
            dz_12 = _dm_f(s12_map.get(chal)) - _dm_f(s12_map.get(lead))
            if sim >= DREAMS_R1_SIM and ppm <= DREAMS_R1_PPM and (not _dmm.isfinite(dz_12) or dz_12 >= DREAMS_R1_MIN_DZ12):
                new_top = [chal, lead] + [t for idx, t in enumerate(top25[1:], 1) if idx != j]
                lists[mid] = new_top + L[25:]
                rescued_mids.add(mid)
                st['l1_r1_promote'] += 1
                rescue_log.append(dict(mid=mid, action='r1_promote', sim=round(sim, 4), ppm=round(ppm, 2), orig_rank=j + 1, dz_12=(round(dz_12, 4) if _dmm.isfinite(dz_12) else None)))
                continue
            if j > 1:
                new_top = [lead, chal] + [t for idx, t in enumerate(top25[1:], 1) if idx != j]
                lists[mid] = new_top + L[25:]
                rescued_mids.add(mid)
                st['l1_r2_move'] += 1
                rescue_log.append(dict(mid=mid, action='r2_move', sim=round(sim, 4), ppm=round(ppm, 2), orig_rank=j + 1, dz_12=(round(dz_12, 4) if _dmm.isfinite(dz_12) else None)))
                continue
            st['already_r2'] += 1
        elif sim >= DREAMS_INSERT_SIM and ppm <= DREAMS_INSERT_PPM:
            if ref_smi and ref_smi not in top25 and valid_fn(ref_smi):
                rk_can = key_fn(ref_smi)
                if rk_can and rk_can not in set(k for k in top_keys if k):
                    new_top = ([lead, ref_smi] + [t for t in top25[1:]])[:25]
                    lists[mid] = new_top + L[25:]
                    rescued_mids.add(mid)
                    inserted_mids.add(mid)
                    st['l1_r2_insert'] += 1
                    rescue_log.append(dict(mid=mid, action='r2_insert', sim=round(sim, 4), ppm=round(ppm, 2)))

    new_col = [';'.join(lists[m]) for m in ids]
    res = sub_df.copy()
    res[col] = new_col
    assert len(res) == len(sub_df) and list(res['molecule_id']) == list(sub_df['molecule_id'])
    for mid, a, b in zip(ids, sub_df[col], res[col]):
        la = [t for t in str(a).split(';') if t]
        lb = [t for t in str(b).split(';') if t]
        assert 1 <= len(lb) <= 25 and len(set(lb)) == len(lb) and all(lb), (mid, lb[:3])
        if mid not in inserted_mids:
            assert _dmc.Counter(la) == _dmc.Counter(lb), (mid, 'multiset mismatch')
    changed = int(sum(a != b for a, b in zip(sub_df[col], res[col])))
    r1_changed = int(sum(str(a).split(';')[0] != str(b).split(';')[0] for a, b in zip(sub_df[col], res[col])))
    return res, dict(st, changed=changed, r1_changed=r1_changed), rescue_log


def _run_dreams_diag_enveda(dmod, model, ref_emb, ref_meta, comp_dir, key_fn):
    """Fixed Commit smoke diagnostic on real timsTOF enveda-np-examples (reads inchikey14, not molecule_id)."""
    tr_p = _dmP(str(comp_dir)) / 'train.parquet'
    if not tr_p.is_file():
        return {'status': 'train.parquet missing'}
    tr = _dmpd.read_parquet(
        str(tr_p),
        columns=['inchikey14', 'normalized_smiles', 'ingest_lib', 'ionization_mode', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
        filters=[('ingest_lib', '==', 'enveda-np-examples')],
    )
    pos = tr[tr['ionization_mode'].astype(str).str.lower().str.startswith('pos')].reset_index(drop=True)
    if pos.empty:
        return {'status': 'no positive enveda-np-examples'}
    # Sample up to 64 spectra for quick <15s commit sanity check
    rows = [r._asdict() for r in pos.head(64).itertuples(index=False)]
    valid_rows, q_emb = _embed_spectra_batched(dmod, model, rows)
    if len(valid_rows) == 0:
        return {'status': 'no valid spectra'}
    idx, sims = _dreams_cosine_knn(q_emb, ref_emb, k=5)

    ref_ik = ref_meta['INCHIKEY']
    ref_pmz = _dmnp.asarray(ref_meta['precursor_mz'], dtype=_dmnp.float64)
    ref_add = ref_meta['adduct']

    n80 = ok80 = n85 = ok85 = 0
    for i, r in enumerate(valid_rows):
        tk = str(r.get('inchikey14') or '')[:14] or (key_fn(str(r.get('normalized_smiles') or '')) or '')
        q_mz, q_ad = float(r['precursor_mz']), str(r['adduct'])
        for j in range(idx.shape[1]):
            ri = int(idx[i, j])
            sm, rmz, rad = float(sims[i, j]), float(ref_pmz[ri]), str(ref_add[ri])
            ppm = abs(q_mz - rmz) / max(q_mz, 1e-6) * 1e6
            if rad == q_ad and ppm <= DREAMS_R2_PPM and sm >= DREAMS_R2_SIM:
                n80 += 1; ok80 += int(str(ref_ik[ri])[:14] == tk)
                if ppm <= DREAMS_R1_PPM and sm >= DREAMS_R1_SIM:
                    n85 += 1; ok85 += int(str(ref_ik[ri])[:14] == tk)
                break
    return {
        'n_pos_spectra_checked': len(valid_rows),
        'hits_sim80_ppm12': n80, 'prec_sim80_ppm12': round(ok80 / max(1, n80), 4),
        'hits_sim85_ppm10': n85, 'prec_sim85_ppm10': round(ok85 / max(1, n85), 4),
    }


def _run_dreams_d2(work='/kaggle/working', g=None):
    import torch
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _dmt.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600.0
    sub_path = _dmo.path.join(work, 'submission.csv')
    sub = _dmpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]

    audit = dict(label='Plan D2 DreaMS 0.80 Rescue ONLY', rerun=rerun, session_h=round(el, 3), status='init')
    if rerun and el > DREAMS_START_MAX_H:
        audit['status'] = f'skipped: session {el:.2f}h > {DREAMS_START_MAX_H}h'
        print(f'[dreams_d2] {audit["status"]}', flush=True)
        return audit

    dreams_dir = _find_dreams_dir('/kaggle/input')
    if dreams_dir is None:
        msg = 'hengck23-dreams-enveda-casmi26 dataset not attached under /kaggle/input'
        if not rerun:
            raise FileNotFoundError(msg)
        audit['status'] = f'skipped: {msg}'
        print(f'[dreams_d2] {audit["status"]}', flush=True)
        return audit

    valid_fn, key_fn = _dm_chem()
    dmod = _load_dreams_mod(dreams_dir)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = dmod.load_model(str(dreams_dir / 'embedding_model_state_dict.pt'), device=dev)
    ref_emb = _dmnp.load(str(dreams_dir / 'MassSpecGym_DreaMS_embeddings.npy'), mmap_mode='r')
    with open(str(dreams_dir / 'MassSpecGym_DreaMS_meta.pkl'), 'rb') as _f:
        ref_meta = _dmpk.load(_f)

    comp_dir = g.get('COMP')
    test_pq = _dmP(str(comp_dir)) / 'test.parquet' if comp_dir is not None and (_dmP(str(comp_dir)) / 'test.parquet').is_file() else next(_dmP('/kaggle/input').rglob('test.parquet'))
    test_df = _dmpd.read_parquet(str(test_pq))

    if not rerun:
        try:
            diag = _run_dreams_diag_enveda(dmod, model, ref_emb, ref_meta, _dmP(str(test_pq)).parent, key_fn)
            audit['enveda_np_diag'] = diag
            print('[dreams_d2] enveda-np-examples timsTOF diag:', _dmj.dumps(diag), flush=True)
        except Exception as _dex:
            audit['enveda_np_diag_err'] = repr(_dex)
            print('[dreams_d2] enveda-np-examples diag warn:', repr(_dex), flush=True)

    pos_df = test_df[test_df['ionization_mode'].astype(str).str.lower().str.startswith('pos')].copy()
    if not rerun:
        active_smoke = set(pos_df['molecule_id'].astype(str).unique()[:12])
        pos_df = pos_df[pos_df['molecule_id'].astype(str).isin(active_smoke)].copy()
    if 'base_peak_intensity' in pos_df.columns:
        pos_df = pos_df.sort_values('base_peak_intensity', ascending=False)

    rows_to_embed, per_mol_cnt = [], _dmc.Counter()
    for r in pos_df.itertuples(index=False):
        m = str(r.molecule_id)
        if per_mol_cnt[m] >= DREAMS_MAX_POS_SPECS_PER_MOL:
            continue
        per_mol_cnt[m] += 1
        rows_to_embed.append(r._asdict())

    valid_rows, q_emb = _embed_spectra_batched(dmod, model, rows_to_embed)
    idx, sims = _dreams_cosine_knn(q_emb, ref_emb, k=DREAMS_TOP_K)

    ref_ik = ref_meta['INCHIKEY']
    ref_smi = ref_meta['smiles']
    ref_pmz = _dmnp.asarray(ref_meta['precursor_mz'], dtype=_dmnp.float64)
    ref_add = ref_meta['adduct']

    pos_hits_by_mid = {}
    for i, r in enumerate(valid_rows):
        mid = str(r['molecule_id'])
        q_mz, q_ad = float(r['precursor_mz']), str(r['adduct'])
        mlist = pos_hits_by_mid.setdefault(mid, [])
        for j in range(idx.shape[1]):
            ri = int(idx[i, j])
            if ri < 0:
                continue
            rmz = float(ref_pmz[ri])
            ppm = abs(q_mz - rmz) / max(q_mz, 1e-6) * 1e6 if _dmm.isfinite(rmz) else _dmm.nan
            mlist.append({
                'sim': float(sims[i, j]),
                'ppm': float(ppm),
                'adduct_match': (str(ref_add[ri]) == q_ad),
                'ref_k14': str(ref_ik[ri])[:14],
                'ref_smiles': str(ref_smi[ri]),
            })

    del model, q_emb, idx, sims
    _dmgc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lib_map = _dm_libmax(work, g)
    ext_chg = _dm_extlib_r1_changed(work)
    c2a_mids = _dm_c2a_mids(work)
    neon_mols = ((g.get('_NEON17_STATE') or {}).get('mols')) or {}
    guard = DREAMS_LIB_GUARD if rerun else None

    res, stats, rlog = _apply_dreams_d2(
        sub, col, pos_hits_by_mid, neon_mols, lib_map, ext_chg, c2a_mids, guard, valid_fn, key_fn
    )
    audit['stats'] = stats
    audit['rescues'] = rlog
    audit['seconds'] = round(_dmt.time() - t0, 2)

    if not rerun:
        res.to_csv(_dmo.path.join(work, 'dreams_d2_dryrun.csv'), index=False)
        audit['status'] = 'commit_dry_run_ok'
        print(f'[dreams_d2] commit dry run ok (submission.csv unchanged): stats={_dmj.dumps(stats)} | sec={audit["seconds"]}', flush=True)
    else:
        if stats['changed'] > 0:
            _dmsh.copyfile(sub_path, _dmo.path.join(work, 'submission_pre_dreams_d2.csv'))
            tmp_out = sub_path + '.d2_tmp'
            res.to_csv(tmp_out, index=False)
            assert _dmpd.read_csv(tmp_out, dtype=str, keep_default_na=False).equals(res), 'Plan D2 CSV round-trip mismatch'
            _dmo.replace(tmp_out, sub_path)
            audit['status'] = 'written'
        else:
            audit['status'] = 'no_change'
        print(f'[dreams_d2] rerun {audit["status"]}: stats={_dmj.dumps(stats)} | sec={audit["seconds"]}', flush=True)

    with open(_dmo.path.join(work, 'dreams_d2_audit.json'), 'w', encoding='utf-8') as _f:
        _dmj.dump(audit, _f, indent=2, default=str)
    return audit


if DREAMS_D2_ON:
    try:
        _DREAMS_D2_AUDIT = _run_dreams_d2()
    except Exception:
        _dmtb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[dreams_d2] failed in rerun: exact 0.532 submission.csv kept', flush=True)
'''
    ast.parse(code)
    z = base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii')
    wrapped = (
        "# Cell 42 (Plan D2): DreaMS 0.80 Cross-Instrument Exact-Mass Rescue ONLY (Layer 2 OFF, packed <1MB)\n"
        "import base64 as _dm2_b64, zlib as _dm2_z\n"
        f"_DREAMS_D2_Z = {z!r}\n"
        "exec(compile(_dm2_z.decompress(_dm2_b64.b64decode(_DREAMS_D2_Z)).decode('utf-8'), 'plan_d2_dreams80.py', 'exec'), globals())\n"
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


def build_d2():
    nb_532 = json.loads(SRC_532.read_text(encoding='utf-8'))
    nb_a = json.loads(BASE_A.read_text(encoding='utf-8'))

    assert len(nb_532['cells']) == 43
    assert len(nb_532['metadata']['kaggle']['dataSources']) == 26
    assert nb_532['metadata']['kaggle'].get('isInternetEnabled') is False

    cell34_fast = copy.deepcopy(nb_a['cells'][33])
    assert 'Plan A opt' in ''.join(cell34_fast['source'])
    cell34_fast['outputs'] = []
    cell34_fast['execution_count'] = None

    nb_d2 = strip_outputs(nb_532)
    ds = list(nb_d2['metadata']['kaggle']['dataSources'])
    if not any(d.get('sourceId') == DREAMS_DS_ID for d in ds):
        ds.append({'sourceId': DREAMS_DS_ID, 'sourceType': 'datasetVersion'})
    nb_d2['metadata']['kaggle']['dataSources'] = ds
    assert len(ds) == 27

    nb_d2['cells'][0] = make_banner(
        nb_532['cells'][0],
        'CASMI 2026 · Plan D2 (EXACT 0.532 12-Arch Base + DreaMS 0.80 Cross-Instrument Rescue ONLY)',
        [
            'Base: 100% EXACT 0.532 12-Arch math (`SPEC_W=0.12`, `w_log=0.31`, `alpha_jn=0.45`, `KEEP1=True`) + fast Plan A Cell 34 VT0.',
            'Drops Layer 2 (`DreaMS-NN`) completely (proved +0.00000/-0.00038 on clean benchmark).',
            'Layer 1 ONLY calibrated from Report 5 (real timsTOF): R1 promote (`sim>=0.85, ppm<=10, dz_12>=-0.35`, 95.5% prec); R2 move (`sim>=0.80, ppm<=12`, 92.2% prec, KEEP1=True); R2 out-of-pool insert (`sim>=0.82, ppm<=10`, KEEP1=True); CAP=20.',
            'Fixes Plan D1 Commit diagnostic (`inchikey14` instead of `molecule_id`).',
            'Inputs: Exact 27 inputs of Plan D1 (26 of 0.532 + `hengck23-dreams-enveda-casmi26`), GPU On, Internet Off, < 1 MB source.',
        ],
    )
    nb_d2['cells'][34] = cell34_fast
    nb_d2['cells'][41] = patch_cell41_export_only(nb_532['cells'][41])
    nb_d2['cells'].insert(42, make_cell42_dreams_d2())
    assert len(nb_d2['cells']) == 44

    txt = json.dumps(nb_d2, ensure_ascii=False, indent=1)
    assert len(txt.encode('utf-8')) < 1_048_576, f'Plan D2 >= 1 MB: {len(txt.encode("utf-8"))}'
    OUT_D2.write_text(txt, encoding='utf-8')
    sz = OUT_D2.stat().st_size
    c_sz = len(json.dumps(nb_d2, ensure_ascii=False).encode('utf-8'))
    print(f'[OK] Built {OUT_D2.name} | cells=44 | ds=27 | compact={c_sz:,} B | indent1={sz:,} B ({sz/1024:.1f} KB)')


if __name__ == '__main__':
    build_d2()
