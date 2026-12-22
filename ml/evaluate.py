"""Evaluate on untouched test split; produce report, confusion matrix and latency."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score
from ml.data import WasteDataset
from ml.labels import CLASSES
from ml.models import create_model

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--weights",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--onnx",help="Evaluate exported ONNX instead of PyTorch logits");a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);device=torch.device(a.device)
    ck=torch.load(a.weights,map_location=device,weights_only=True)
    model=create_model(ck["arch"],False,ck["attention"]).to(device);model.load_state_dict(ck["state"]);model.eval()
    ops=None
    try:
        from thop import profile
        macs,_=profile(model,inputs=(torch.zeros(1,3,224,224,device=device),),verbose=False);ops=int(macs*2)
    except Exception:pass
    parameters=sum(p.numel() for p in model.parameters())
    if a.onnx:
        import onnxruntime as ort
        sess=ort.InferenceSession(a.onnx,providers=["CUDAExecutionProvider","CPUExecutionProvider"] if a.device=="cuda" else ["CPUExecutionProvider"])
        if a.device=="cuda" and "CUDAExecutionProvider" not in sess.get_providers():raise RuntimeError("CUDA provider unavailable")
        parameters=int(sess.get_modelmeta().custom_metadata_map.get("parameters",parameters));ops=None
        def inference(x):return torch.from_numpy(sess.run(None,{sess.get_inputs()[0].name:x.cpu().numpy()})[0])
    else:
        def inference(x):return model(x)
    def sync():
        if device.type=="cuda":torch.cuda.synchronize()
    ds=WasteDataset(a.manifest,"test",False);loader=DataLoader(ds,batch_size=1,shuffle=False)
    truth=[];pred=[];duration=[];errors=[]
    with torch.inference_mode():
        warm=torch.zeros(1,3,224,224,device=device)
        for _ in range(10):inference(warm)
        sync()
        for x,y,idx in loader:
            x=x.to(device);sync();t=time.perf_counter();output=inference(x);sync();duration.append((time.perf_counter()-t)*1000)
            k=int(output.argmax(1).item());v=int(y.item());truth.append(v);pred.append(k)
            if k!=v:errors.append([ds.rows[int(idx.item())]["path"],CLASSES[v],CLASSES[k]])
    report={"arch":ck["arch"],"device":str(device),"onnx":a.onnx,"artifact_bytes":Path(a.onnx or a.weights).stat().st_size,"test_count":len(ds),"accuracy":accuracy_score(truth,pred),"macro_f1":f1_score(truth,pred,labels=list(range(len(CLASSES))),average="macro",zero_division=0),"parameters":parameters,"estimated_flops_2mac":ops,"inference_mean_ms":float(np.mean(duration)),"inference_p95_ms":float(np.percentile(duration,95)),"per_class":classification_report(truth,pred,labels=list(range(len(CLASSES))),target_names=CLASSES,zero_division=0,output_dict=True)}
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    cm=confusion_matrix(truth,pred,labels=list(range(len(CLASSES))))
    np.savetxt(a.output/"confusion.csv",cm,delimiter=",",fmt="%d",header=",".join(CLASSES),comments="")
    with (a.output/"errors.csv").open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["path","true","predicted"]);w.writerows(errors)
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(cm,cmap="Greens")
        ax.set_xticks(range(6),CLASSES,rotation=30);ax.set_yticks(range(6),CLASSES);ax.set_xlabel("Predicted");ax.set_ylabel("Ground truth")
        for i in range(6):
            for j in range(6):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        fig.colorbar(im);fig.tight_layout();fig.savefig(a.output/"confusion.png",dpi=150);plt.close(fig)
    except ImportError:pass
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
