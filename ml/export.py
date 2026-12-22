"""Export six-class logits and optionally calibrate an INT8 ONNX model using train samples."""
import argparse
from pathlib import Path
import torch
from torch import nn
import json
import numpy as np
from ml.models import create_model
from ml.labels import CLASSES

def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prune",type=float,default=0,help="Physically remove final feature channels of MobileNetV3/EfficientNet-B0")
    p.add_argument("--int8",type=Path);p.add_argument("--manifest");a=p.parse_args()
    ck=torch.load(a.weights,map_location="cpu",weights_only=True)
    if tuple(ck["classes"])!=CLASSES:raise ValueError("class mismatch")
    model=create_model(ck["arch"],False,ck["attention"]);model.load_state_dict(ck["state"]);model.eval()
    if not 0<=a.prune<1:raise ValueError("prune must be in [0,1)")
    if a.prune>0:
        if ck["arch"] not in {"mobilenet_v3","efficientnet_b0"}:
            raise ValueError("physical pruning currently supports only the two lightweight backbones")
        features=model.features[0] if ck["attention"] else model.features
        block=features[-1]
        old_conv,old_bn=block[0],block[1]
        if ck["arch"]=="efficientnet_b0" and ck["attention"]:
            raise ValueError("EfficientNet attention head pruning is not supported; use MobileNetV3 or disable attention")
        old_fc=model.classifier[0] if ck["arch"]=="mobilenet_v3" else model.classifier[1]
        n=old_conv.out_channels
        keep=max(8,int(n*(1-a.prune)))
        score=old_conv.weight.detach().abs().sum((1,2,3))*old_bn.weight.detach().abs()
        idx=score.topk(keep).indices.sort().values
        conv=nn.Conv2d(old_conv.in_channels,keep,old_conv.kernel_size,old_conv.stride,old_conv.padding,dilation=old_conv.dilation,bias=old_conv.bias is not None)
        bn=nn.BatchNorm2d(keep,eps=old_bn.eps,momentum=old_bn.momentum)
        fc=nn.Linear(keep,old_fc.out_features,bias=old_fc.bias is not None)
        with torch.no_grad():
            conv.weight.copy_(old_conv.weight[idx])
            if old_conv.bias is not None:conv.bias.copy_(old_conv.bias[idx])
            bn.weight.copy_(old_bn.weight[idx]);bn.bias.copy_(old_bn.bias[idx]);bn.running_mean.copy_(old_bn.running_mean[idx]);bn.running_var.copy_(old_bn.running_var[idx])
            fc.weight.copy_(old_fc.weight[:,idx])
            if old_fc.bias is not None:fc.bias.copy_(old_fc.bias)
        block[0]=conv;block[1]=bn
        if ck["arch"]=="mobilenet_v3":model.classifier[0]=fc
        else:model.classifier[1]=fc
        model.eval()
        print(f"Final feature channels: {n} -> {keep}")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(model,torch.zeros(1,3,224,224),str(a.out),input_names=["image"],output_names=["logits"],opset_version=17,dynamic_axes={"image":{0:"batch"},"logits":{0:"batch"}},dynamo=False)
    import onnx
    graph=onnx.load(str(a.out));onnx.helper.set_model_props(graph,{"classes":json.dumps(list(CLASSES)),"arch":ck["arch"],"prune_ratio":str(a.prune),"parameters":str(sum(p.numel() for p in model.parameters()))});onnx.save(graph,str(a.out))
    onnx.checker.check_model(str(a.out))
    if a.int8:
        if not a.manifest:raise ValueError("--manifest required for calibration")
        from ml.data import WasteDataset
        from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantFormat,QuantType
        import random
        ds=WasteDataset(a.manifest,"train",False)
        class Reader(CalibrationDataReader):
            def __init__(self):
                ids=list(range(len(ds)));random.Random(42).shuffle(ids);self.ids=iter(ids[:200])
            def get_next(self):
                i=next(self.ids,None);return None if i is None else {"image":ds[i][0].unsqueeze(0).numpy()}
        a.int8.parent.mkdir(parents=True,exist_ok=True)
        quantize_static(str(a.out),str(a.int8),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
        quantized=onnx.load(str(a.int8));onnx.helper.set_model_props(quantized,{"classes":json.dumps(list(CLASSES)),"arch":ck["arch"],"prune_ratio":str(a.prune),"parameters":str(sum(p.numel() for p in model.parameters())),"precision":"INT8 QDQ"});onnx.save(quantized,str(a.int8))
        onnx.checker.check_model(str(a.int8))
if __name__=="__main__":main()
