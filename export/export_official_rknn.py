#!/usr/bin/env python3
"""Export MobileOne-AIFI-Gate through the pinned RKNN Ultralytics exporter.

The trained checkpoint contains the custom ``AIFI_Gate`` class.  The class is
registered in memory against the RKNN export project, so the official exporter
source remains unmodified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--expected-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--classes", type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    EXPORT_PROJECT = args.project.resolve()
    if Path(sys.executable).resolve() != args.expected_python.resolve():
        raise RuntimeError(f"Wrong Python: {sys.executable}")
    if not (EXPORT_PROJECT / "ultralytics/engine/exporter.py").is_file():
        raise FileNotFoundError("Missing pinned exporter project")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(os.environ.get("TEMP", ".")) / "rknn_export_settings"))

    sys.path.insert(0, str(EXPORT_PROJECT))
    import torch
    import torch.nn as nn
    import ultralytics
    import ultralytics.nn.modules as exported_modules
    import ultralytics.nn.modules.block as block_module
    from ultralytics import YOLO
    from ultralytics.nn.modules.transformer import TransformerEncoderLayer

    if EXPORT_PROJECT.resolve() not in Path(ultralytics.__file__).resolve().parents:
        raise RuntimeError(f"Wrong Ultralytics source: {ultralytics.__file__}")
    from onnx_contract import inspect
    exporter = EXPORT_PROJECT / "ultralytics/engine/exporter.py"
    source = exporter.read_text(encoding="utf-8")
    if "def export_rknn(" not in source:
        raise RuntimeError("Pinned exporter has no export_rknn")
    environment = {"python": sys.version, "python_executable": sys.executable,
                   "torch_version": torch.__version__, "ultralytics_version": ultralytics.__version__,
                   "ultralytics_source": str(Path(ultralytics.__file__).resolve()),
                   "exporter_source": str(exporter), "exporter_sha256": sha256(exporter),
                   "export_route": "official_rknn"}
    if args.check_only:
        print(json.dumps(environment, indent=2))
        return 0
    if not args.weights or not args.weights.is_file() or not args.output_dir or not args.classes:
        parser.error("Export requires --weights, --output-dir and --classes")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    weights = args.output_dir.resolve() / args.weights.name
    shutil.copy2(args.weights, weights)

    class AIFI_Gate(TransformerEncoderLayer):
        def __init__(
            self,
            c1,
            cm=2048,
            num_heads=8,
            dropout=0,
            act=nn.GELU(),
            normalize_before=False,
        ):
            super().__init__(c1, cm, num_heads, dropout, act, normalize_before)
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.max_pool = nn.AdaptiveMaxPool2d(1)
            self.gate_mlp = nn.Sequential(
                nn.Conv2d(c1, c1 // 2, 1, bias=False),
                nn.SiLU(),
                nn.Conv2d(c1 // 2, c1, 1, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, x):
            c, h, w = x.shape[1:]
            residual = x
            pos_embed = self.build_2d_sincos_position_embedding(w, h, c)
            x_tran = super().forward(
                x.flatten(2).permute(0, 2, 1), pos=pos_embed.to(x.device, x.dtype)
            )
            x_tran = x_tran.permute(0, 2, 1).view(-1, c, h, w).contiguous()
            gate = self.gate_mlp(self.avg_pool(x_tran) + self.max_pool(x_tran))
            return x_tran * gate + residual

        @staticmethod
        def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
            if embed_dim % 4:
                raise ValueError("embed_dim must be divisible by four")
            grid_w = torch.arange(w, dtype=torch.float32)
            grid_h = torch.arange(h, dtype=torch.float32)
            grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
            pos_dim = embed_dim // 4
            omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
            omega = 1.0 / (temperature**omega)
            out_w = grid_w.flatten()[..., None] @ omega[None]
            out_h = grid_h.flatten()[..., None] @ omega[None]
            return torch.cat(
                [torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], 1
            )[None]

    # torch.load resolves the checkpoint symbol from this module path.
    AIFI_Gate.__module__ = block_module.__name__
    setattr(block_module, "AIFI_Gate", AIFI_Gate)
    setattr(exported_modules, "AIFI_Gate", AIFI_Gate)

    model = YOLO(str(weights))
    exported = Path(
        model.export(
            format="rknn",
            imgsz=args.imgsz,
            batch=1,
            dynamic=False,
            half=False,
            opset=12,
        )
    ).resolve()

    import onnx

    audit = inspect(exported, args.classes, args.imgsz)
    graph = onnx.load(str(exported), load_external_data=False)
    outputs = [item.name for item in graph.graph.output]
    if len(outputs) != 9:
        raise RuntimeError(f"Expected nine RKNN outputs, got {len(outputs)}: {outputs}")
    external = Path(f"{exported}.data")
    manifest = {
        **environment,
        "requested_opset": 12,
        "onnx_contract": audit,
        "export_project": str(EXPORT_PROJECT),
        "ultralytics_source": str(Path(ultralytics.__file__).resolve()),
        "torch_version": torch.__version__,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "onnx": str(exported),
        "onnx_sha256": sha256(exported),
        "external_data": str(external) if external.is_file() else None,
        "external_data_sha256": sha256(external) if external.is_file() else None,
        "opsets": {item.domain or "ai.onnx": item.version for item in graph.opset_import},
        "outputs": outputs,
    }
    exported.with_suffix(".export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
