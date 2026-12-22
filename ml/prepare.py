"""Build a deterministic stratified manifest from human-reviewed images.
Input: CSV with columns path,label[,group] (path relative to CSV parent).
An optional group identifies related photos of one physical item/session.
"""
import argparse, csv, hashlib, random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter, UnidentifiedImageError
import numpy as np
from ml.labels import CLASSES

def read_rows(source, blur_threshold):
    seen, group_labels = set(), {}
    rows, skipped = [], Counter()
    with source.open(encoding="utf-8-sig", newline="") as f:
        for line in csv.DictReader(f):
            label = line["label"].strip()
            if label not in CLASSES:
                skipped["invalid_label"] += 1
                continue
            path = (source.parent / line["path"]).resolve()
            try:
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    if min(img.size) < 64:
                        skipped["small"] += 1; continue
                    # Digest decoded pixels, so exact pixel duplicates with different metadata are removed.
                    digest = hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()
                    if digest in seen:
                        skipped["duplicate"] += 1; continue
                    gray = np.asarray(img.convert("L").resize((224,224)), dtype=np.float32)
                    lap = -4*gray[1:-1,1:-1]+gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]
                    if blur_threshold > 0 and lap.var() < blur_threshold:
                        skipped["blurry"] += 1; continue
                group = line.get("group","").strip() or digest
                if group in group_labels and group_labels[group] != label:
                    raise ValueError(f"group {group} has conflicting labels; review manifest")
                group_labels[group] = label
                seen.add(digest)
                rows.append(dict(path=str(path),label=label,group=group,sha256=digest))
            except (OSError, UnidentifiedImageError):
                skipped["unreadable"] += 1
    return rows, skipped

def split_rows(rows, seed):
    by_class = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_class[row["label"]][row["group"]].append(row)
    result = []
    rng = random.Random(seed)
    for label in CLASSES:
        groups = list(by_class[label].values())
        if len(groups) < 3:
            raise ValueError(f"{label}: need at least 3 independent groups")
        rng.shuffle(groups)
        total = sum(map(len,groups))
        assigned = {"train": [], "val": [], "test": []}
        desired = {"train":total*.70,"val":total*.15,"test":total*.15}
        # Allocate each group intact; ensure all splits contain the class.
        for split in ("val","test","train"):
            assigned[split].extend(groups.pop())
        for g in sorted(groups,key=len,reverse=True):
            split = max(assigned,key=lambda s: desired[s]-len(assigned[s]))
            assigned[split].extend(g)
        for split, group_rows in assigned.items():
            result.extend(dict(row,split=split) for row in group_rows)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--blur-threshold",type=float,default=25.0)
    a=p.parse_args(); rows,skipped=read_rows(a.input,a.blur_threshold)
    result=split_rows(rows,a.seed); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["path","label","group","sha256","split"]);w.writeheader();w.writerows(result)
    print("Skipped:",dict(skipped))
    print("Counts:",dict(Counter((r["split"],r["label"]) for r in result)))
    print("Total:",len(result),"target >= 5000:",len(result)>=5000)
if __name__=="__main__":main()
