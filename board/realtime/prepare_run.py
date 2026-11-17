"""Create a fresh board run from verified external artifacts; does not start inference."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True, help='Directory with original artifact stems from artifact_manifest.json')
    p.add_argument('--model-map', type=Path, help='Optional JSON object: paper model label -> absolute model filename')
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--micro', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    public = repo / 'realtime'
    m = json.loads((public / 'artifact_manifest.json').read_text())
    mapping = json.loads(a.model_map.read_text()) if a.model_map else {}
    for x in m['models']:
        model = Path(mapping.get(x['label'], a.models / (x['stem'] + '.rknn'))).resolve()
        if sha(model) != x['sha256']:
            raise ValueError('Model SHA-256 mismatch: ' + x['label'])
        x['path'] = str(model)
    images = a.images.resolve()
    found = {x.name for x in images.iterdir() if x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}}
    if found != {x['name'] for x in m['images']}:
        raise ValueError('Expected exactly the original 234 validation image names')
    for x in m['images']:
        if sha(images / x['name']) != x['sha256']:
            raise ValueError('Image SHA-256 mismatch: ' + x['name'])
    runtime = a.runtime.resolve()
    reference = json.loads((public / 'prior_context.json').read_text())
    if sha(runtime) != reference['runtime_sha256']:
        raise ValueError('Runtime SHA-256 mismatch; a changed runtime requires a new protocol')
    # Validate all inputs before creating any output or running privileged code.
    for binary in [a.experiment, a.micro]:
        if not binary.is_file():
            raise ValueError('Missing built executable: ' + str(binary))
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    m['image_directory'] = str(images)
    (out / 'expected_manifest.json').write_text(json.dumps(m, indent=2))
    for name in ['run_suite.py','gate_and_plan.py','run_all.py']:
        shutil.copy2(Path(__file__).parent / name, out / name)
    for name in ['pilot_plan.json','validation_plan.json']:
        shutil.copy2(public / 'plans' / name, out / name)
    shutil.copy2(public / 'prediction_text_sha256.json', out / 'prediction_text_sha256.json')
    for src, name in [(a.experiment,'experiment'),(a.micro,'input_micro')]:
        shutil.copy2(src, out / name)
    (out / 'model').mkdir()
    shutil.copy2(repo / 'configs/conveyor_classes.txt', out / 'model/labels.txt')
    identity = {'models_and_234_images_verified':True, 'runtime':{'path':str(runtime),'sha256':sha(runtime)},
                'binaries':{name:sha(out/name) for name in ['experiment','input_micro']},
                'scope':'New run preparation; public source build is not assumed byte-identical to archived binaries'}
    (out/'evidence').mkdir()
    (out/'evidence/identity.json').write_text(json.dumps(identity,indent=2))
    print('Verified 9 artifact identities and 234 images; prepared', out)
    print('Inspect linked runtime with ldd before starting measurements. Use only an idle dedicated board.')


if __name__ == '__main__':
    main()
