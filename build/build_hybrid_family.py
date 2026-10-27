"""Build explicitly named FP16 prefixes from a fresh shared RKNN step-1 graph."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'export'))
from onnx_contract import inspect, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--boundaries', type=Path, default=Path(__file__).resolve().parents[1]/'configs/boundaries_paper.json')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--classes', type=int, required=True)
    p.add_argument('--expected-rows', type=int, default=500)
    a = p.parse_args()
    if a.classes != 4:
        raise ValueError('The published six-prefix family is defined for the four-class conveyor graph')
    onnx = a.onnx.resolve(); dataset = a.dataset.resolve()
    audit = inspect(onnx, a.classes)
    rows = [x.strip() for x in dataset.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    paths = [(dataset.parent / x).resolve() if not Path(x).is_absolute() else Path(x) for x in rows]
    if len(paths) != a.expected_rows or len(set(paths)) != len(paths):
        raise ValueError('Calibration row count/uniqueness mismatch')
    for x in paths:
        if not x.is_file(): raise FileNotFoundError(x)
    boundary_file = a.boundaries.resolve()
    boundaries = json.loads(boundary_file.read_text(encoding='utf-8'))['boundaries']
    expected_names = {f'MobileOne_Hybrid-{i}' for i in range(1,7)}
    if set(boundaries) != expected_names:
        raise ValueError('Use all six paper-numbered boundary names')
    registry=json.loads((Path(__file__).resolve().parents[1]/'configs/hybrid_registry.json').read_text())['models']
    canonical={Path(row['model_file']).stem:row['fp16_layers'] for row in registry}
    if boundaries != canonical:
        raise ValueError('Boundary layers must match the paper-numbered registry')
    boundaries={key:boundaries[key] for key in canonical}
    if not boundaries or any(not k.replace('_', '').replace('-', '').isalnum() or not v for k, v in boundaries.items()):
        raise ValueError('Invalid boundary definitions')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    root = a.output_dir.resolve()
    shutil.copy2(onnx, root / onnx.name)
    for item in audit['external_data']:
        dest = root / item['location']; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx.parent / item['location'], dest)
    listing = root / 'calibration.runtime.txt'
    listing.write_text(''.join(str(x)+'\n' for x in paths), encoding='utf-8')
    from rknn.api import RKNN
    from ruamel.yaml import YAML
    def ok(ret, label):
        if ret != 0: raise RuntimeError(f'{label}: {ret}')
    previous = Path.cwd()
    try:
        os.chdir(root)
        r = RKNN(verbose=True)
        try:
            ok(r.config(mean_values=[[0,0,0]], std_values=[[255,255,255]], target_platform='rk3566'), 'config')
            ok(r.load_onnx(model=onnx.name), 'load_onnx')
            ok(r.hybrid_quantization_step1(dataset=str(listing), proposal=False), 'step1')
        finally: r.release()
        cfg = root / (onnx.stem+'.quantization.cfg')
        yaml = YAML(); results = []
        for name, layers in boundaries.items():
            config = yaml.load(cfg.read_text(encoding='utf-8'))
            missing = set(layers) - set(config.get('quantize_parameters', {}))
            if missing: raise ValueError(f'{name}: layers absent from fresh graph: {sorted(missing)}')
            config['custom_quantize_layers'] = {x: 'float16' for x in layers}
            variant = root / (name+'.quantization.cfg')
            with variant.open('w', encoding='utf-8') as f: yaml.dump(config, f)
            output = root / (name+'.rknn')
            r = RKNN(verbose=True)
            try:
                ok(r.hybrid_quantization_step2(model_input=str(root/(onnx.stem+'.model')),
                    data_input=str(root/(onnx.stem+'.data')), model_quantization_cfg=str(variant)), 'step2')
                ok(r.export_rknn(str(output)), 'export')
            finally: r.release()
            results.append({'variant': name, 'fp16_layers': layers, 'sha256': sha256(output),
                            'cfg_sha256': sha256(variant), 'size': output.stat().st_size})
        (root/'manifest.json').write_text(json.dumps({'onnx': audit, 'dataset_sha256': sha256(dataset),
            'boundaries_sha256': sha256(boundary_file), 'models': results}, indent=2), encoding='utf-8')
    finally: os.chdir(previous)


if __name__ == '__main__': main()
