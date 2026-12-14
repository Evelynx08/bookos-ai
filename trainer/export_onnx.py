"""Convert LightGBM boosters to ONNX (float32) and quantize to int8.

Output:
  /var/lib/bookos-ai/model_median.onnx   (quantized)
  /var/lib/bookos-ai/model_p10.onnx
  /var/lib/bookos-ai/model_p90.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
from onnxmltools import convert_lightgbm
from onnxconverter_common.data_types import FloatTensorType
from onnxruntime.quantization import quantize_dynamic, QuantType

OUT_DIR = Path("/var/lib/bookos-ai")


def convert_one(booster_path: Path, n_features: int, out_path: Path) -> None:
    booster = lgb.Booster(model_file=str(booster_path))
    initial_type = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_lightgbm(booster, initial_types=initial_type, target_opset=15)
    tmp = out_path.with_suffix(".fp32.onnx")
    with open(tmp, "wb") as f:
        f.write(onnx_model.SerializeToString())
    quantize_dynamic(tmp, out_path, weight_type=QuantType.QInt8)
    tmp.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT_DIR))
    args = ap.parse_args()
    d = Path(args.dir)
    meta = json.loads((d / "model_meta.json").read_text())
    n = len(meta["features"])
    for name in ("model_median", "model_p10", "model_p90"):
        src = d / f"{name}.txt"
        dst = d / f"{name}.onnx"
        convert_one(src, n, dst)
        print(f"{dst.name}: {dst.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
