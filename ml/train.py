"""Training with shared manifest, weighted CE/Focal, Mixup, optional distillation and hard sampling."""
import argparse,csv,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from sklearn.metrics import accuracy_score,f1_score
from ml.models import create_model
from ml.data import WasteDataset
from ml.labels import CLASSES

def loss_per(logits,y,weight,gamma):
    logp=logits.log_softmax(dim=1);lp=logp.gather(1,y[:,None]).squeeze(1)
    return -weight[y]*(1-lp.exp()).pow(gamma)*lp

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--model",choices=["resnet50","vgg16","mobilenet_v3","efficientnet_b0"],default="mobilenet_v3")
    p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=40);p.add_argument("--batch",type=int,default=32);p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--patience",type=int,default=8);p.add_argument("--seed",type=int,default=42);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--mixup",type=float,default=.2);p.add_argument("--focal",type=float,default=0);p.add_argument("--attention",action="store_true");p.add_argument("--hard-mining",action="store_true");p.add_argument("--teacher");p.add_argument("--no-pretrained",action="store_true")
    a=p.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu");a.out.mkdir(parents=True,exist_ok=True)
    train=WasteDataset(a.manifest,"train");val=WasteDataset(a.manifest,"val")
    count=np.bincount(train.labels,minlength=len(CLASSES))
    if np.any(count==0):raise ValueError("training manifest must contain all classes")
    weight=torch.tensor(count.sum()/(len(CLASSES)*count),device=device,dtype=torch.float32)
    model=create_model(a.model,not a.no_pretrained,a.attention).to(device)
    teacher=None
    if a.teacher:
        ck=torch.load(a.teacher,map_location=device,weights_only=True);teacher=create_model(ck["arch"],False,ck["attention"]).to(device);teacher.load_state_dict(ck["state"]);teacher.eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs)
    val_loader=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=a.workers)
    hardness=np.ones(len(train));best=-1;stale=0
    with (a.out/"curves.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["epoch","train_loss","val_loss","val_accuracy","val_macro_f1","lr"])
        for epoch in range(1,a.epochs+1):
            sampler=WeightedRandomSampler(torch.tensor(hardness,dtype=torch.double),len(train),replacement=True) if a.hard_mining and epoch>1 else None
            loader=DataLoader(train,batch_size=a.batch,shuffle=sampler is None,sampler=sampler,num_workers=a.workers)
            model.train();total=0.;n=0
            for x,y,idx in loader:
                x,y=x.to(device),y.to(device)
                if a.hard_mining:
                    model.eval()
                    with torch.no_grad():hardness[idx.numpy()]=1+2*(1-model(x).softmax(1).gather(1,y[:,None]).squeeze(1)).cpu().numpy()
                    model.train()
                lam=float(np.random.beta(a.mixup,a.mixup)) if a.mixup>0 else 1.
                order=torch.randperm(x.size(0),device=device);mixed=x*lam+x[order]*(1-lam)
                logits=model(mixed)
                loss=(lam*loss_per(logits,y,weight,a.focal)+(1-lam)*loss_per(logits,y[order],weight,a.focal)).mean()
                if teacher is not None:
                    # Temperature 2 for both teacher and student.
                    with torch.no_grad():target=(teacher(mixed)/2).softmax(1)
                    loss=.7*loss+.3*4*nn.functional.kl_div((logits/2).log_softmax(1),target,reduction="batchmean")
                optimizer.zero_grad();loss.backward();optimizer.step();total+=loss.item()*len(y);n+=len(y)
            model.eval();truth=[];pred=[];vtotal=0.
            with torch.no_grad():
                for x,y,_ in val_loader:
                    x,y=x.to(device),y.to(device);logits=model(x)
                    vtotal+=loss_per(logits,y,weight,0).sum().item();truth+=y.cpu().tolist();pred+=logits.argmax(1).cpu().tolist()
            acc=accuracy_score(truth,pred);f1=f1_score(truth,pred,average="macro",labels=list(range(len(CLASSES))),zero_division=0)
            row=[epoch,total/n,vtotal/len(val),acc,f1,optimizer.param_groups[0]["lr"]];writer.writerow(row);f.flush();print(row,flush=True)
            if f1>best:
                best=f1;stale=0;torch.save({"arch":a.model,"attention":a.attention,"classes":list(CLASSES),"state":model.state_dict()},a.out/"best.pt")
            else:stale+=1
            schedule.step()
            if stale>=a.patience:break
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2),encoding="utf-8")
if __name__=="__main__":main()
