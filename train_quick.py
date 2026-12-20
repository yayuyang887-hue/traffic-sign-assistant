#!/usr/bin/env python3
"""Fast train seed=456 (15ep), pack into 3-model ensemble with existing 2 models."""
import os, random, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim, torchvision.models as M, torchvision.transforms as T
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm
warnings.filterwarnings('ignore')

SIZE=224; BS=64; EPOCHS=15; LR=2e-4; WD=0.01; LS=0.1; MA=0.3
DEV="cuda"; DATA="train"; OUT="best_competition.pth"

_TF=T.Compose([T.RandomResizedCrop(SIZE,scale=(0.5,1.0)),T.RandomRotation(15),
    T.ColorJitter(0.3,0.3,0.3,0.05),T.RandomAffine(0,translate=(0.1,0.1),shear=10),
    T.RandomGrayscale(p=0.02),T.ToTensor(),T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def bm():
    m=M.convnext_tiny(weights="DEFAULT"); m.classifier[2]=nn.Linear(m.classifier[2].in_features,25); return m

def main():
    print(f"Fast train seed=456 (15ep) + 打包3模型集成...")
    seed_all(456)

    ds=ImageFolder(root=DATA, transform=_TF)
    loader=DataLoader(ds,BS,shuffle=True,num_workers=0,pin_memory=True)

    model=bm().to(DEV); opt=optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sched=CosineAnnealingWarmRestarts(opt,T_0=10,T_mult=2,eta_min=1e-6)
    scaler=GradScaler()
    best_loss=999.0; best_sd=None

    for ep in range(1,EPOCHS+1):
        model.train(); running=0.0
        for x,y in tqdm(loader,desc=f"E{ep}/{EPOCHS}",leave=False):
            x,y=x.to(DEV),y.to(DEV)
            lam=np.random.beta(MA,MA); idx=torch.randperm(x.size(0))
            x_m=lam*x+(1-lam)*x[idx]
            opt.zero_grad()
            with autocast():
                loss=lam*F.cross_entropy(model(x_m),y,label_smoothing=LS)+(1-lam)*F.cross_entropy(model(x_m),y[idx],label_smoothing=LS)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running+=loss.item()*x.size(0)
        tloss=running/len(ds); sched.step()
        if tloss<best_loss: best_loss=tloss; best_sd={k:v.cpu().clone() for k,v in model.state_dict().items()}
        s=" *" if tloss<=best_loss+0.001 else ""
        print(f"  ep{ep:3d} loss={tloss:.4f}{s}")

    model.load_state_dict(best_sd)
    sd3={k:v.half().cpu() for k,v in best_sd.items()}

    # 加载现有 2 模型集成
    existing=torch.load("best_competition.pth",map_location="cpu",weights_only=False)
    old_states=existing['model_states']; cn=existing['class_names']

    # 打包 3 模型
    torch.save({
        'model_states': old_states + [sd3],
        'model_name': 'ensemble_convnext_tiny_x3',
        'num_classes': 25, 'class_names': cn, 'input_size': SIZE
    }, OUT)
    print(f"\n[DONE] 3-model ensemble: {OUT} ({os.path.getsize(OUT)/1e6:.0f} MB)")

if __name__=="__main__":
    main()
