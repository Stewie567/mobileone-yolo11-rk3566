#!/usr/bin/env python3
"""Collect completed runs only. Native output reference dumps stay on the board."""
import sys,hashlib,tarfile,json
from pathlib import Path
name=sys.argv[1]
base=Path('logs')/name
assert name==Path(name).name and (base/'complete.json').exists()
assert json.loads((base/'restored.json').read_text())['restored']
pack=Path('logs')/(name+'.tar.gz')
with tarfile.open(pack,'x:gz',compresslevel=3) as t:
    t.add(base);t.add(Path('logs')/(name+'.out'))
    for i in json.loads((base/'complete.json').read_text())['executed']:
        p=Path('raw')/i
        assert (p/'successful.json').exists()
        t.add(p)
print(hashlib.sha256(pack.read_bytes()).hexdigest(),pack)
