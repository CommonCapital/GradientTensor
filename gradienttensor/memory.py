"""Planning estimate for one process and a full studio context window."""
from .core import QWEN, Spec


def lora_width(model, width):
    """Input plus output features of each adaptable layer: LoRA parameters per rank in one block."""
    if model in ('smollm2',QWEN):
        kv,mlp = (192,1536) if model=='smollm2' else (128,4864)
        return dict(q_proj=2*width,k_proj=width+kv,v_proj=width+kv,o_proj=2*width,
                    gate_proj=width+mlp,up_proj=width+mlp,down_proj=width+mlp)
    return {'c_attn':4*width,'attn.c_proj':2*width,'mlp.c_fc':5*width,'mlp.c_proj':5*width}


def estimate(spec: Spec):
    # parameters, layers, width, vocabulary
    shapes = {'smollm2':(134515008,30,576,49152),
              'distilgpt2':(81912576,6,768,50257),
              QWEN:(494032768,24,896,151936),
              'demo':(125000,2,64,257)}
    if spec.model not in shapes:
        return None
    params,layers,width,vocab = shapes[spec.model]
    per_rank = lora_width(spec.model,width)
    adapter = layers*sum(per_rank[t] for t in spec.lora()['targets'])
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
