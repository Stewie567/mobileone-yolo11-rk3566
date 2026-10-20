"""Parse measured pure-run logs without implicitly merging accuracy/export routes."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--logs', nargs='+', type=Path, required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--export-route', required=True)
    p.add_argument('--expected-runs', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if len(a.logs) != a.expected_runs or len(set(x.resolve() for x in a.logs)) != a.expected_runs:
        raise ValueError('Wrong number of independent runs')
    rows = []
    for path in a.logs:
        text = path.read_text(encoding='utf-8', errors='replace')
        row = {'log': path.name}
        for field, pattern in [('loops', r'^loops\s*:\s*(\d+)'), ('warmup', r'^warmup\s*:\s*(\d+)'),
                              ('latency_ms', r'^average latency\s*:\s*([\d.]+)'),
                              ('fps', r'^pure rknn_run FPS\s*:\s*([\d.]+)')]:
            matches = re.findall(pattern, text, re.MULTILINE)
            if not matches: raise ValueError(f'Missing {field}: {path}')
            row[field] = float(matches[-1])
        if row['loops'] != 200 or row['warmup'] != 20 or row['latency_ms'] <= 0 or row['fps'] <= 0:
            raise ValueError(f'Unexpected timing protocol: {path}')
        if not math.isclose(row['fps'], 1000/row['latency_ms'], rel_tol=0.002):
            raise ValueError(f'FPS/latency mismatch: {path}')
        rows.append(row)
    summary = {'model_id': a.model_id, 'export_route': a.export_route, 'scope': 'pure rknn_run', 'runs': rows}
    for key in ['latency_ms', 'fps']:
        v = [r[key] for r in rows]
        summary[key+'_mean'] = statistics.mean(v)
        summary[key+'_sample_sd'] = statistics.stdev(v) if len(v)>1 else 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f: json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
