"""Collect only actual metrics.json files; do not invent missing values."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("runs",type=Path,nargs="+");p.add_argument("--out",type=Path,default=Path("comparison.csv"));a=p.parse_args()
fields=["run","arch","device","onnx","test_count","accuracy","macro_f1","parameters","estimated_flops_2mac","artifact_bytes","inference_mean_ms","inference_p95_ms"]
with a.out.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for path in a.runs:
        d=json.loads(path.read_text());w.writerow({k:(str(path.parent) if k=="run" else d.get(k)) for k in fields})
