"""Inspect real ONNX metadata and all referenced external tensor files."""
import hashlib
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect(path, classes, size=640):
    import onnx
    path = Path(path).resolve()
    graph = onnx.load(str(path), load_external_data=False)
    def shape(item):
        return [d.dim_value if d.HasField('dim_value') else d.dim_param
                for d in item.type.tensor_type.shape.dim]
    inputs = [{'name': x.name, 'shape': shape(x)} for x in graph.graph.input]
    outputs = [{'name': x.name, 'shape': shape(x)} for x in graph.graph.output]
    if inputs != [{'name': 'images', 'shape': [1, 3, size, size]}]:
        raise ValueError(f'Unexpected inputs: {inputs}')
    expected = []
    for stride in (8, 16, 32):
        for channels in (64, classes, 1):
            expected.append([1, channels, size // stride, size // stride])
    if [x['shape'] for x in outputs] != expected:
        raise ValueError(f'Expected YOLO11 box/class/sum per scale, got {outputs}')
    def tensors(g):
        yield from g.initializer
        for node in g.node:
            for attr in node.attribute:
                if attr.HasField('t'): yield attr.t
                yield from attr.tensors
                if attr.HasField('g'): yield from tensors(attr.g)
                for child in attr.graphs: yield from tensors(child)
    locations = sorted({e.value for t in tensors(graph.graph)
                        for e in t.external_data if e.key == 'location'})
    external = []
    for location in locations:
        item = (path.parent / location).resolve()
        if path.parent not in item.parents or not item.is_file() or item.stat().st_size == 0:
            raise ValueError(f'Missing or unsafe ONNX external data: {location}')
        external.append({'location': location, 'sha256': sha256(item), 'size': item.stat().st_size})
    onnx.checker.check_model(str(path))
    return {'onnx_sha256': sha256(path), 'size': path.stat().st_size,
            'opsets': {x.domain or 'ai.onnx': x.version for x in graph.opset_import},
            'inputs': inputs, 'outputs': outputs, 'external_data': external}
