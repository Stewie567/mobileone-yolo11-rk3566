"""Verify the six measured Hybrid artifacts and write a local run manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-root', type=Path, required=True, help='Contains MobileOne_Hybrid-1.rknn through -6.rknn')
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--historical-root', type=Path, required=True, help='Contains Hybrid-1 through Hybrid-6 prediction directories')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    registry = json.loads((Path(__file__).resolve().parents[1]/'configs/hybrid_registry.json').read_text())
    images = sorted(x for x in a.images.iterdir() if x.suffix in {'.jpg','.jpeg','.png','.bmp'})
    if len(images) != 234 or len({x.stem for x in images}) != 234:
        raise ValueError('Expected 234 uniquely named original validation images')
    models = []
    for m in registry['models']:
        path = (a.model_root/Path(m['model_file']).name).resolve()
        if sha(path) != m['sha256']:
            raise ValueError('Model differs from the measured artifact: '+m['id'])
        pred = (a.historical_root/m['id']).resolve()
        if {x.stem for x in pred.glob('*.txt')} != {x.stem for x in images}:
            raise ValueError('Historical prediction coverage mismatch: '+m['id'])
        models.append({'label':m['id'], 'path':str(path), 'sha256':m['sha256'], 'historical_predictions':str(pred)})
    result = {'models':models, 'image_directory':str(a.images.resolve()),
              'images':[{'name':x.name,'sha256':sha(x)} for x in images],
              'formal_orders':[[0,1,2,3,4,5],[5,4,3,2,1,0],[2,5,1,4,0,3]]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
