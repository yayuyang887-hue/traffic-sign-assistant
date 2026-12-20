"""
main.py — ConvNeXt-Tiny classifier + TTA
Supports: single model, ensemble, FP16, INT8 formats
Interface: predict(np.ndarray) -> str
"""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import torchvision.models as tv_models
import torchvision.transforms as T

CLASSES_PATH = Path(__file__).resolve().parent / 'classes.txt'
MODEL_PATH = Path('/home/jovyan/work/results/best_competition.pth')
if not MODEL_PATH.is_file():
    MODEL_PATH = Path(__file__).resolve().parent / 'best_competition.pth'

NUM_CLASSES = 25
_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_LOCK = Lock()

def normalize_label(label):
    return ' '.join(str(label).strip().split())

def load_classes():
    if CLASSES_PATH.exists():
        indexed = {}
        with CLASSES_PATH.open('r', encoding='utf-8-sig') as f:
            for line in f:
                line = line.rstrip('\r\n')
                if not line: continue
                idx, name = line.split('\t', 1)
                indexed[int(idx)] = normalize_label(name)
        if sorted(indexed) != list(range(NUM_CLASSES)):
            raise ValueError('classes.txt invalid')
        return [indexed[i] for i in range(NUM_CLASSES)]
    return None

def safe_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)

def build_convnext():
    m = tv_models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, 25)
    return m

def _dequant(q_sd):
    return {k: (v['data'].float() * v['scale'] + v['v_min']).half()
            if isinstance(v, dict) and 'data' in v
            else (v.float() if v.dtype == torch.float16 else v)
            for k, v in q_sd.items()}

# ============================ Globals ============================
_models = None
_classes = None
_BASE = None
_TTA = None

def _init():
    global _models, _classes, _BASE, _TTA
    if _models is not None: return

    with _LOCK:
        if _models is not None: return
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f'Model not found: {MODEL_PATH}')

        ckpt = safe_load(MODEL_PATH, _DEVICE)
        states = []

        if isinstance(ckpt, dict):
            # INT8 ensemble
            if 'model_states_q8' in ckpt:
                states = [_dequant(sd) for sd in ckpt['model_states_q8']]
            # FP16 ensemble
            elif 'model_states' in ckpt:
                states = ckpt['model_states']
            # Single model
            elif 'model_state_dict' in ckpt:
                states = [ckpt['model_state_dict']]
            elif 'state_dict' in ckpt:
                states = [ckpt['state_dict']]
            else:
                # raw dict → treat as state_dict
                states = [ckpt]
        else:
            states = [ckpt]

        # Class names
        ckpt_names = ckpt.get('class_names') if isinstance(ckpt, dict) else None
        txt_cls = load_classes()
        if ckpt_names:
            _classes = [normalize_label(n) for n in ckpt_names]
        elif txt_cls:
            _classes = txt_cls
        else:
            _classes = [str(i) for i in range(NUM_CLASSES)]

        # Input size
        sz = ckpt.get('input_size', 224) if isinstance(ckpt, dict) else 224
        size = int(sz[0] if isinstance(sz, (list, tuple)) else sz)

        # Build models
        _models = []
        for sd in states:
            sd_fp32 = {k: v.float() if v.dtype in (torch.float16, torch.uint8) else v
                       for k, v in sd.items()}
            m = build_convnext().to(_DEVICE)
            m.load_state_dict(sd_fp32)
            m.eval()
            _models.append(m)

        _BASE = T.Compose([
            T.Resize((size, size)), T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        _TTA = T.Compose([
            T.Resize((size + 32, size + 32)),
            T.RandomResizedCrop(size, scale=(0.7, 1.0)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])

def _bgr_to_pil(image):
    if image.ndim == 2:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
    if image.ndim == 3 and image.shape[2] == 1:
        return Image.fromarray(cv2.cvtColor(image[:,:,0], cv2.COLOR_GRAY2RGB))
    if image.ndim == 3 and image.shape[2] == 3:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if image.ndim == 3 and image.shape[2] == 4:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGB))
    raise ValueError('Bad shape')

def predict(X):
    _init()
    pil = _bgr_to_pil(X)

    tensors = [_BASE(pil).unsqueeze(0)]
    for _ in range(12):
        tensors.append(_TTA(pil).unsqueeze(0))
    batch = torch.cat(tensors, dim=0).to(_DEVICE)

    with torch.no_grad():
        all_logits = torch.stack([m(batch) for m in _models], dim=0)
        avg = all_logits.mean(dim=0).mean(dim=0)
        idx = int(avg.argmax().item())

    return normalize_label(_classes[idx])
