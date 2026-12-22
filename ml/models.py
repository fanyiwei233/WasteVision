import torch
from torch import nn
from torchvision import models
from ml.labels import CLASSES

class Attention(nn.Module):
    """Channel attention over the final feature vector (not spatial attention)."""
    def __init__(self,n):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(n,max(n//16,8)),nn.ReLU(),nn.Linear(max(n//16,8),n),nn.Sigmoid())
    def forward(self,x):return x*self.gate(x)

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(2,1,7,padding=3,bias=False)
    def forward(self,x):
        return x*self.conv(torch.cat((x.mean(1,keepdim=True),x.amax(1,keepdim=True)),1)).sigmoid()

def create_model(name,pretrained=False,attention=False):
    def head(n):return nn.Sequential(Attention(n),nn.Linear(n,len(CLASSES))) if attention else nn.Linear(n,len(CLASSES))
    if name=="resnet50":
        m=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None);m.fc=head(m.fc.in_features)
    elif name=="vgg16":
        m=models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None);m.classifier[-1]=head(m.classifier[-1].in_features)
    elif name=="mobilenet_v3":
        m=models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None);m.classifier[-1]=head(m.classifier[-1].in_features)
    elif name=="efficientnet_b0":
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None);m.classifier[-1]=head(m.classifier[-1].in_features)
    else:raise ValueError(name)
    if attention:
        if name=="resnet50":m.layer4=nn.Sequential(m.layer4,SpatialAttention())
        else:m.features=nn.Sequential(m.features,SpatialAttention())
    return m
