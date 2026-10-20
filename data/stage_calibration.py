"""Copy a selected list into an independent SDK-readable calibration directory."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-rows', type=int, default=500)
    a = p.parse_args()
    rows = [x.strip() for x in a.input.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    paths = [Path(x) if Path(x).is_absolute() else a.input.parent / x for x in rows]
    if len(paths) != a.expected_rows or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('Calibration count/uniqueness mismatch')
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('Duplicate image basenames')
    for path in paths:
        if not path.is_file(): raise FileNotFoundError(path)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'images').mkdir()
    audit = []
    for path in paths:
        dest = a.output / 'images' / path.name
        shutil.copy2(path, dest)
        audit.append({'image': path.name, 'sha256': hashlib.sha256(dest.read_bytes()).hexdigest()})
    listing = a.output / 'dataset.txt'
    listing.write_text(''.join(f'./images/{p.name}\n' for p in paths), encoding='utf-8')
    (a.output / 'audit.json').write_text(json.dumps({'count': len(paths), 'files': audit,
        'list_sha256': hashlib.sha256(listing.read_bytes()).hexdigest()}, indent=2), encoding='utf-8')
    print(listing)


if __name__ == '__main__': main()
