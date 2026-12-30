"""
One-command repository integrity, AST, SHA-256, NIST-clean, Kaggle-size, and privacy verifier.
Run from repo root:
    python scripts/verify_repo.py
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums():
    print('=== [1] VERIFYING SHA256SUMS ===')
    for sum_file in sorted(REPO.glob('notebooks/**/SHA256SUMS')):
        folder = sum_file.parent
        lines = [ln.strip() for ln in sum_file.read_text(encoding='utf-8').splitlines() if ln.strip()]
        assert lines, f'Empty SHA256SUMS: {sum_file}'
        for ln in lines:
            expected, fname = ln.split(None, 1)
            target = folder / fname.strip()
            assert target.is_file(), f'Missing file listed in {sum_file}: {fname}'
            actual = sha256_file(target)
            assert actual == expected, f'SHA256 mismatch for {target}: {actual} != {expected}'
            print(f'  [OK] {target.relative_to(REPO)} ({actual[:16]}...)')


def verify_notebooks():
    print('\n=== [2] VERIFYING NOTEBOOKS (AST, NIST-CLEAN, INTERNET-OFF, <1MB STRIPPED) ===')
    for nb_p in sorted(REPO.glob('notebooks/**/*.ipynb')):
        nb = json.loads(nb_p.read_text(encoding='utf-8'))
        n_code = 0
        all_code = []
        for idx, c in enumerate(nb['cells']):
            if c.get('cell_type') == 'code':
                n_code += 1
                src = ''.join(c['source'])
                ast.parse(src, filename=f'{nb_p.name}_cell_{idx}.py')
                all_code.append(src)
        joined = '\n'.join(all_code)
        kmeta = nb.get('metadata', {}).get('kaggle', {})
        assert kmeta.get('isInternetEnabled') is False, f'{nb_p.name}: Internet must be False'

        is_sub = 'benchmark' not in str(nb_p)
        if is_sub:
            assert 'EXTLIB_NIST_CLEAN = True' in joined, f'{nb_p.name}: EXTLIB_NIST_CLEAN = True missing!'
            assert 'ENABLE_EXTLIB2 = False' in joined, f'{nb_p.name}: ENABLE_EXTLIB2 = False missing!'
            # Verify stripped-output source JSON is < 1 MB (Kaggle kernel source limit)
            stripped = copy.deepcopy(nb)
            for c in stripped['cells']:
                if c.get('cell_type') == 'code':
                    c['outputs'] = []
                    c['execution_count'] = None
            stripped_sz = len(json.dumps(stripped, ensure_ascii=False).encode('utf-8'))
            assert stripped_sz < 1_048_576, f'{nb_p.name}: stripped source >= 1 MB ({stripped_sz:,} B)'
            sz_info = f'stripped={stripped_sz/1024:.1f} KB (<1MB)'
        else:
            sz_info = 'benchmark'
        print(f'  [OK] {nb_p.relative_to(REPO)} | cells={len(nb["cells"])} (code={n_code}) | {sz_info}')


def verify_scripts_and_privacy():
    print('\n=== [3] VERIFYING PYTHON SCRIPTS & PRIVACY HYGIENE ===')
    for py_p in sorted((REPO / 'scripts').glob('*.py')):
        ast.parse(py_p.read_text(encoding='utf-8'), filename=py_p.name)
        print(f'  [OK] AST scripts/{py_p.name}')

    # Ensure zero personal/school strings or local Windows user paths leak into public repo
    forbidden = [
        'C:\\Users\\HOANG',
        'C:/Users/HOANG',
        'd:\\26_27\\',
        'd:/26_27/',
        '.edu.vn',
        'Hoàng Văn Quý',
        'Quỳnh Giao',
        'Tuấn Anh',
    ]
    checked = 0
    for f in sorted(REPO.rglob('*')):
        if f.is_dir() or '.git' in f.parts or f.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            continue
        if f.name == 'verify_repo.py':
            continue
        txt = f.read_text(encoding='utf-8', errors='ignore')
        checked += 1
        for pat in forbidden:
            assert pat.lower() not in txt.lower(), f'Privacy leak "{pat}" found in {f.relative_to(REPO)}!'
    print(f'  [OK] Privacy scan clean across {checked} text/notebook files (0 personal/school/local-path leaks)')


if __name__ == '__main__':
    verify_checksums()
    verify_notebooks()
    verify_scripts_and_privacy()
    print('\n=== ALL REPOSITORY CHECKS PASSED (100%) ===')
