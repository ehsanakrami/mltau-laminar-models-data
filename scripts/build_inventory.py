"""Rebuild MANIFEST.json: every tracked file of the release with its size and SHA-256.

Run from a clean working tree after `git add -A`; `scripts/verify_inventory.py` checks the result."""
from pathlib import Path
import hashlib, json, subprocess
root = Path(__file__).resolve().parents[1]
old = json.loads((root / 'MANIFEST.json').read_text())
names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().rstrip('\0').split('\0')
files = {}
for n in sorted(names):
    if n == 'MANIFEST.json':
        continue
    b = (root / n).read_bytes()
    files[n] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
new = dict(old, schema='mltau-model-data-release/v0.2.0', files=files)
(root / 'MANIFEST.json').write_text(json.dumps(new, indent=1, sort_keys=False) + '\n')
print('MANIFEST.json lists', len(files), 'files')
