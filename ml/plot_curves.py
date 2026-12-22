import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument("csv",type=Path);a=p.parse_args()
rows=list(csv.DictReader(a.csv.open()))
x=[int(r["epoch"]) for r in rows]
fig,ax=plt.subplots(1,2,figsize=(11,4))
for k in ["train_loss","val_loss"]:ax[0].plot(x,[float(r[k]) for r in rows],label=k)
for k in ["val_accuracy","val_macro_f1"]:ax[1].plot(x,[float(r[k]) for r in rows],label=k)
for a2 in ax:a2.legend();a2.set_xlabel("Epoch");a2.grid(alpha=.2)
fig.tight_layout();fig.savefig(a.csv.with_suffix(".png"),dpi=150)
