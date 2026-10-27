"""Recompute processing summaries from a released per-image timing table."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(path):
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
    result = []
    for model in dict.fromkeys(r['model'] for r in rows):
        selected = [r for r in rows if r['model'] == model]
        rounds = sorted({int(r['round']) for r in selected})
        if rounds != [1,2,3]:
            raise ValueError('Expected three rounds per model')
        means = []
        for round_id in rounds:
            part = [r for r in selected if int(r['round']) == round_id]
            if len(part) != 234 or len({r['image'] for r in part}) != 234:
                raise ValueError('Expected 234 distinct images in each round')
            means.append(np.mean([float(r['total_ms']) for r in part]))
        values = np.array([float(r['total_ms']) for r in selected])
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError('Invalid processing time')
        output = {'config_id':model, 'total_mean_ms':float(np.mean(means)),
                  'total_round_sd_ms':float(np.std(means,ddof=1)),
                  'total_p50_ms':float(np.quantile(values,.5)),
                  'total_p95_ms':float(np.quantile(values,.95)),
                  'processing_fps_pooled':float(1000/np.mean(values))}
        for stage in ['preprocess','inputs_set','rknn_run','outputs_get','postprocess','cleanup']:
            output[stage+'_ms'] = float(np.mean([float(r[stage+'_ms']) for r in selected]))
        result.append(output)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=summarize(a.input)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
