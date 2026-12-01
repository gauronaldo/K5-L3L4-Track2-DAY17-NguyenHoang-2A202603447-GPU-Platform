"""S3 evidence: latency / throughput of the S1 model (ResNet-18, 64x64) per batch size.

Not part of the frozen lab. Used to size the serving tier in DESIGN.md:
  * GPU: fp16 + channels_last, exactly like prepare_for_inference() in lab/s1/pipeline.py
  * CPU: fp32, same model, to compare a CPU-only alternative
Input is uint8 32x32 and goes through gpu_preprocess(), like the real request path.

Run from the repo root:  .venv/Scripts/python -m submission.s3.evidence.serve_curve
Writes submission/s3/evidence/serve_curve.json
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import torch

from lab.s1 import pipeline as P

OUT = Path(__file__).with_name("serve_curve.json")
BATCHES = [1, 8, 16, 32, 64, 128, 256]


def measure(model, device, batch, reps):
    x = torch.randint(0, 256, (batch, 3, 32, 32), dtype=torch.uint8)
    lat = []
    with torch.no_grad():
        for i in range(reps + 5):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            P.infer_step(model, x.to(device, non_blocking=True)).float().argmax(1).cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 5:                                   # first 5 = warm-up
                lat.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(lat, n=20)
    return {"batch": batch, "p50_ms": statistics.median(lat), "p95_ms": q[18],
            "img_s": batch / (statistics.median(lat) / 1000)}


def main():
    out = {"time": time.time(), "torch": torch.__version__, "cpu_count": os.cpu_count(), "runs": {}}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        m = P.prepare_for_inference(P.build_model(), dev)
        out["gpu"] = torch.cuda.get_device_name(0)
        out["runs"]["gpu_fp16"] = [measure(m, dev, b, 200) for b in BATCHES]
    torch.set_num_threads(6)                             # 6 physical cores on my laptop
    dev = torch.device("cpu")
    m = P.prepare_for_inference(P.build_model(), dev)    # stays fp32 on CPU
    out["cpu_threads"] = torch.get_num_threads()
    out["runs"]["cpu_fp32_6threads"] = [measure(m, dev, b, 30) for b in BATCHES]
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for k, rows in out["runs"].items():
        print(k)
        for r in rows:
            print(f"  batch {r['batch']:4d}  p50 {r['p50_ms']:7.2f} ms  p95 {r['p95_ms']:7.2f} ms  {r['img_s']:9.0f} img/s")


if __name__ == "__main__":
    main()
