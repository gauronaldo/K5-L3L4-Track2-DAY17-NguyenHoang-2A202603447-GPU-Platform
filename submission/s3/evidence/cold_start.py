"""S3 evidence: cold start of a fresh serving process, split by phase.

results/s1.json T_cold_s only covers build + load weights + first batch inside a process that
already imported torch and created a CUDA context. A new pod pays everything below.
Each run is a NEW Python process (like a new container), repeated 5 times.

Run from the repo root:  .venv/Scripts/python -m submission.s3.evidence.cold_start
Writes submission/s3/evidence/cold_start.json
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).with_name("cold_start.json")

CHILD = r"""
import time, json
t = {"t0": time.perf_counter()}
import torch, torchvision
t["import"] = time.perf_counter()
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
t["cuda_ctx"] = time.perf_counter()
from lab.s1 import pipeline as P
m = P.build_model()
t["build"] = time.perf_counter()
m = P.prepare_for_inference(m, torch.device("cuda"))
t["to_gpu"] = time.perf_counter()
x = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8).cuda()
P.infer_step(m, x).float().argmax(1).cpu()
t["first_batch"] = time.perf_counter()
print(json.dumps(t))
"""


def main():
    runs = []
    for _ in range(5):
        t_spawn = time.perf_counter()
        r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, check=True)
        t_end = time.perf_counter()
        t = json.loads(r.stdout.strip().splitlines()[-1])
        runs.append({
            "interpreter_start_s": None,     # not separable from outside; included in total
            "import_torch_s": t["import"] - t["t0"],
            "cuda_context_s": t["cuda_ctx"] - t["import"],
            "build_model_s": t["build"] - t["cuda_ctx"],
            "to_gpu_fp16_s": t["to_gpu"] - t["build"],
            "first_batch_s": t["first_batch"] - t["to_gpu"],
            "total_process_s": t_end - t_spawn,
        })
    keys = [k for k in runs[0] if k != "interpreter_start_s"]
    med = {k: statistics.median(r[k] for r in runs) for k in keys}
    OUT.write_text(json.dumps({"time": time.time(), "median": med, "runs": runs}, indent=2) + "\n", encoding="utf-8")
    for k, v in med.items():
        print(f"  {k:18s} {v:6.2f} s")


if __name__ == "__main__":
    main()
