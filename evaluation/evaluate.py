"""Strict input gate around the historical evaluator, preserving its AP/P/R math."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def validate(images, labels, preds, classes):
    files = sorted(x for x in images.iterdir() if x.is_file() and x.suffix.lower() in EXTS)
    stems = {x.stem for x in files}
    if not files or len(stems) != len(files): raise ValueError('Empty set or duplicate image stems')
    actual = {x.stem for x in preds.glob('*.txt')}
    if actual != stems:
        raise ValueError(f'Prediction identities differ: missing={len(stems-actual)}, extra={len(actual-stems)}')
    for stem in sorted(stems):
        for path, columns in [(labels / (stem+'.txt'), 5), (preds / (stem+'.txt'), 6)]:
            if not path.is_file(): raise FileNotFoundError(path)
            for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                if not line.strip(): continue
                v = list(map(float, line.split()))
                if len(v) != columns or not all(math.isfinite(x) for x in v):
                    raise ValueError(f'Invalid row: {path}:{i}')
                if v[0] != int(v[0]) or not 0 <= v[0] < classes:
                    raise ValueError(f'Class out of range: {path}:{i}')
                if not all(0 <= x <= 1 for x in v[1:]) or any(x <= 0 for x in v[-2:]):
                    raise ValueError(f'Invalid normalized confidence/xywh: {path}:{i}')
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--dataset-id', required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True)
    p.add_argument('--preds', type=Path, required=True)
    p.add_argument('--num-classes', type=int, required=True)
    p.add_argument('--expected-images', type=int, required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--metric-protocol', choices=['historical-v1', 'empty-class-fixed-v2'], default='historical-v1')
    p.add_argument('--export-route', choices=['official_rknn', 'legacy_manual', 'historical_unverified'], required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    images = a.dataset_root/'images'/a.split
    labels = a.dataset_root/'labels'/a.split
    files = validate(images, labels, a.preds, a.num_classes)
    if len(files) != a.expected_images: raise ValueError('Unexpected image count')
    evaluator = Path(__file__).with_name('eval_rknn_map.py' if a.metric_protocol == 'historical-v1' else 'eval_rknn_map_v2.py')
    result = subprocess.run([sys.executable, str(evaluator), '--images', str(images),
        '--labels', str(labels), '--preds', str(a.preds), '--num-classes', str(a.num_classes)],
        capture_output=True, text=True, check=True)
    metrics = {}
    for key, pattern in [('precision', r'^Precision\s*:'), ('recall', r'^Recall\s*:'),
                         ('map50', r'^mAP@0\.50\s*:'), ('map50_95', r'^mAP@0\.50:0\.95\s*:')]:
        m = re.search(pattern+r'\s*([0-9.eE+-]+)', result.stdout, re.MULTILINE)
        if not m or not math.isfinite(float(m[1])): raise ValueError('Invalid evaluator output')
        metrics[key] = float(m[1])
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    identities = [{'image': x.name, 'image_sha256': sha(x),
                   'label_sha256': sha(labels/(x.stem+'.txt')),
                   'prediction_sha256': sha(a.preds/(x.stem+'.txt'))} for x in files]
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'metrics.log').write_text(result.stdout, encoding='utf-8')
    (a.output/'metrics.json').write_text(json.dumps({'dataset_id': a.dataset_id, 'split': a.split,
        'images': len(files), 'model_id': a.model_id, 'export_route': a.export_route,
        'metric_protocol': a.metric_protocol,
        'evaluator_sha256': sha(evaluator), 'metrics': metrics, 'files': identities}, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__': main()
