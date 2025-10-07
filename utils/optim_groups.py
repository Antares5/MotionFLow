# utils/optim_groups.py
import torch
import torch.nn as nn

def build_param_groups(model,
                       base_lr=2e-4,
                       text_lr=2e-5,
                       base_wd=0.01,
                       text_wd=0.0,
                       text_name_prefixes=('text_pre_proj', 'textTransEncoder', 'text_ln', 'text_proj')):
    """
    返回四个参数组：
      - base_decay / base_no_decay
      - text_decay / text_no_decay
    其中 no_decay 约定给 bias 和 (LayerNorm/BatchNorm) 的权重，避免数值漂移。
    """
    def is_text_param(name):
        return any(name.startswith(p) for p in text_name_prefixes)

    base_decay, base_no_decay = [], []
    text_decay, text_no_decay = [], []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay_flag = n.endswith('.bias') or ('ln' in n.lower()) or ('norm' in n.lower()) or ('bn' in n.lower())
        if is_text_param(n):
            (text_no_decay if no_decay_flag else text_decay).append(p)
        else:
            (base_no_decay if no_decay_flag else base_decay).append(p)

    param_groups = [
        {"params": base_decay,     "lr": base_lr, "weight_decay": base_wd,  "name": "base_decay"},
        {"params": base_no_decay,  "lr": base_lr, "weight_decay": 0.0,      "name": "base_no_decay"},
        {"params": text_decay,     "lr": text_lr, "weight_decay": text_wd,  "name": "text_decay"},
        {"params": text_no_decay,  "lr": text_lr, "weight_decay": 0.0,      "name": "text_no_decay"},
    ]
    counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in param_groups}
    print("[param groups]", counts)
    return param_groups
