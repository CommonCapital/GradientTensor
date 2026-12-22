"""Keep device selection identical during preflight and in the training process."""
from typing import Literal

Device = Literal['auto','cpu','cuda','mps']


def available(torch):
    mps=getattr(torch.backends,'mps',None)
    return dict(cuda=bool(torch.cuda.is_available()),mps=bool(mps and mps.is_available()))


def resolve(spec, requested, hardware):
    if requested not in ('auto','cpu','cuda','mps'):
        raise ValueError('Unknown compute device')
    selected=('cuda' if hardware['cuda'] else 'cpu') if requested=='auto' else requested
    if spec.method=='qlora' and selected!='cuda':
        raise ValueError('QLoRA requires NVIDIA CUDA. Select Kaggle GPU or switch to LoRA.')
    if selected=='mps' and spec.objective!='sft':
        raise ValueError('Apple Metal currently supports supervised LoRA only.')
    if selected!='cpu' and not hardware[selected]:
        raise ValueError(f'{selected.upper()} unavailable on this host. Select CPU or Kaggle.')
    return selected


if __name__=='__main__':
    import json
    import torch
    print(json.dumps(available(torch)))
