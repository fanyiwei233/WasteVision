"""Train the lightweight six-class CNN for JVM/Android offline demo deployment.
The RealWaste images remain local to training; only weights/metrics are shared.
"""
import argparse, hashlib, io, json, math, random, struct, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ml.labels import CLASSES

SIZE=64
MAP={"Plastic":"plastic","Paper":"paper","Cardboard":"paper","Metal":"metal","Glass":"glass","Food Organics":"food","Miscellaneous Trash":"other","Textile Trash":"other","Vegetation":"other"}
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(i,o,3,2,1),nn.BatchNorm2d(o),nn.ReLU()) for i,o in [(3,16),(16,24),(24,40),(40,64)]])
        self.fc=nn.Linear(64*4*4,96);self.head=nn.Linear(96,6);self.dropout=nn.Dropout(.20)
    def forward(self,x):
        for b in self.blocks:x=b(x)
        return self.head(self.dropout(self.fc(x.flatten(1)).relu()))
def load_images(file):
    x=[];y=[]; digests=set()
    with zipfile.ZipFile(file) as z:
        for name in sorted(z.namelist()):
            p=Path(name)
            if p.suffix.lower() not in {".jpg",".jpeg",".png"} or p.parent.name not in MAP:continue
            try:
                b=z.read(name)
                with Image.open(io.BytesIO(b)) as im:
                    pix=np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.uint8)
                digest=hashlib.sha256(pix.tobytes()).digest()
                if digest in digests:continue
                digests.add(digest);x.append(pix);y.append(CLASSES.index(MAP[p.parent.name]))
            except (OSError,ValueError):continue
    if len(x)<1000 or len(set(y))!=6:raise RuntimeError(f"unexpected dataset: {len(x)} samples, labels {set(y)}")
    return torch.from_numpy(np.stack(x)).permute(0,3,1,2),torch.tensor(y)
def partition(y,seed):
    train=[];val=[];test=[];rng=np.random.default_rng(seed)
    for k in range(6):
        index=np.flatnonzero(y.numpy()==k);rng.shuffle(index);n=len(index);v=max(1,round(n*.15));t=max(1,round(n*.15))
        test.extend(index[:t]);val.extend(index[t:t+v]);train.extend(index[t+v:])
    return np.array(train),np.array(val),np.array(test)
def prepare(x,augment=False):
    x=x.float()/255.
    if augment:
        if random.random()<.5:x=x.flip(3)
        x=(x*(.8+random.random()*.4)+random.uniform(-.08,.08)).clamp(0,1)
    return x*2-1
def assess(model,loader,device):
    truth=[];pred=[];model.eval()
    with torch.inference_mode():
        for x,y in loader:
            logits=model(prepare(x.to(device)))
            truth.extend(y.tolist());pred.extend(logits.argmax(1).cpu().tolist())
    cm=np.zeros((6,6),dtype=int)
    for t,p in zip(truth,pred):cm[t,p]+=1
    den=cm.sum(0)+cm.sum(1);f1=np.divide(2*np.diag(cm),den,out=np.zeros(6,dtype=float),where=den!=0)
    return {"accuracy":float(np.trace(cm)/max(1,cm.sum())),"macro_f1":float(f1.mean()),"confusion_matrix":cm.tolist(),"count":int(cm.sum())}
def fold_export(model,path):
    model.eval()
    with path.open("wb") as f:
        f.write(b"WVCNN001")
        def write(v):
            f.write(v.detach().cpu().numpy().astype(">f4").tobytes())
        for conv,bn,_ in model.blocks:
            scale=bn.weight/(bn.running_var+bn.eps).sqrt()
            write(conv.weight*scale[:,None,None,None]);write((conv.bias-bn.running_mean)*scale+bn.bias)
        write(model.fc.weight);write(model.fc.bias);write(model.head.weight);write(model.head.bias)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--epochs",type=int,default=16);p.add_argument("--threads",type=int,default=4);p.add_argument("--seed",type=int,default=42);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True);x,y=load_images(a.data);train,val,test=partition(y,a.seed)
    print("Dataset",len(x),"train/val/test",len(train),len(val),len(test),flush=True)
    device=torch.device("cpu");model=TinyCNN().to(device)
    def loader(idx,shuffle=False):return DataLoader(TensorDataset(x[idx],y[idx]),batch_size=64,shuffle=shuffle)
    tr,va,te=loader(train,True),loader(val),loader(test)
    count=torch.bincount(y[train],minlength=6).float()
    criterion=nn.CrossEntropyLoss(weight=(count.sum()/6/count).sqrt());opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    best=-1.;state=None;curve=[]
    for epoch in range(a.epochs):
        model.train();loss_sum=0.;n=0
        for batch,target in tr:
            batch=prepare(batch,True);out=model(batch);loss=criterion(out,target)
            opt.zero_grad();loss.backward();opt.step();loss_sum+=loss.item()*len(batch);n+=len(batch)
        stats=assess(model,va,device);row={"epoch":epoch+1,"loss":loss_sum/n,"val_accuracy":stats["accuracy"],"val_macro_f1":stats["macro_f1"]};curve.append(row);print(json.dumps(row),flush=True)
        if stats["macro_f1"]>best:best=stats["macro_f1"];state={k:v.detach().clone() for k,v in model.state_dict().items()}
        scheduler.step()
    model.load_state_dict(state);report=assess(model,te,device)
    report.update({"model":"WasteVision TinyCNN","dataset":"RealWaste (UCI DOI 10.24432/C5SS4G)","classes":list(CLASSES),"source_class_mapping":MAP,"input_size":64,"num_images":len(x),"train":len(train),"validation":len(val),"test":len(test),"seed":a.seed,"epochs":a.epochs,"best_validation_macro_f1":best,"parameters":sum(p.numel() for p in model.parameters()),"curves":curve,"caveat":"Demo test split is image-level stratified, not device/scene-grouped; not the thesis final experiment."})
    fold_export(model,a.out/"offline_model.wvcnn")
    # deterministic actual held-out image tensors with expected probabilities for JVM parity test.
    with (a.out/"parity.bin").open("wb") as f,torch.inference_mode():
        indices=test[:12];f.write(struct.pack(">i",len(indices)))
        for idx in indices:
            image=x[idx:idx+1];prob=model(prepare(image)).softmax(1)[0]
            f.write(image[0].permute(1,2,0).numpy().tobytes());f.write(prob.numpy().astype(">f4").tobytes())
    report["weights_sha256"]=hashlib.sha256((a.out/"offline_model.wvcnn").read_bytes()).hexdigest()
    (a.out/"offline_metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("TEST",json.dumps({k:v for k,v in report.items() if k!="curves"}),flush=True)
if __name__=="__main__":main()
