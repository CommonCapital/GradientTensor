"""Planning estimate for one process and a full studio context window."""
from .core import QWEN, Spec


def estimate(spec: Spec):
    # parameters, layers, width, vocabulary, LoRA parameters per rank
    shapes = {'smollm2':(134515008,30,576,49152,30*(1152+768)),
              'distilgpt2':(81912576,6,768,50257,6*3072),
              QWEN:(494032768,24,896,151936,24*(1792+1024)),
              'demo':(125000,2,64,257,2*256)}
    if spec.model not in shapes:
        return None
    params,layers,width,vocab,adapter = shapes[spec.model]
    base = params*4
    if spec.method=='qlora':
        # Tied embeddings and norms remain FP32 after PEFT preparation.
        full = vocab*width+(layers*2+1)*width
        base = full*4+int((params-full)*.55)
    trainable = adapter*spec.rank*16  # FP32 tensors, gradients and Adam moments
    tokens = (128 if spec.model=='demo' else 512)*(spec.reward.group if spec.reward else 1)
    workspace = tokens*(layers*width*48+vocab*8)
    # Reload verification keeps two copies of the base resident.
    return dict(base_bytes=base,adapter_bytes=trainable,workspace_bytes=workspace,
                planned_bytes=2*base+trainable+workspace+256*1024**2)
