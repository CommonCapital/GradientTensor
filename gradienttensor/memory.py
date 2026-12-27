"""Planning estimate for one process and a full studio context window."""
from . import local
from .answers import BATCH
from .core import QWEN, QWEN3, Spec


T4_BYTES = 15_630_000_000  # What PyTorch can use on a T4, slightly less than its nominal 16 GB.
MARGIN = .3  # For large models. Full runs on a T4 used 1.11 times (Qwen2.5-7B) and 1.29 times (Nemotron 3 Nano 4B) the sum of the known parts.
FULL = .9  # Above this share of the GPU, GRPO recomputes activations instead of storing them.


def tight(planned, available):
    return planned>FULL*available


def refuse(spec: Spec):
    """Stop a Kaggle run that cannot work because the weights alone fill the GPU. The rest of the estimate is too cautious for that."""
    plan = estimate(spec)
    if plan and plan['base_bytes']>T4_BYTES:
        raise ValueError(f'The base model alone needs {plan["base_bytes"]/1e9:.0f} GB in this mode, and a Kaggle T4 has 16 GB. '
                         +('GRPO needs LoRA, so use a smaller model' if spec.reward else 'Use method qlora, which needs about a quarter'))


def lora_width(model, width, shape=None):
    """Input plus output features of each adaptable layer: LoRA parameters per rank in one block."""
    if model==QWEN3:
        shape = dict(q=2048,kv=1024,mlp=3072)
    if shape:
        q,kv,mlp = shape['q'],shape['kv'],shape['mlp']
        return dict(q_proj=width+q,k_proj=width+kv,v_proj=width+kv,o_proj=width+q,
                    gate_proj=width+mlp,up_proj=width+mlp,down_proj=width+mlp)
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
              QWEN3:(596049920,28,1024,151936),
              'demo':(125000,2,64,257)}
    shape = local.describe(spec.model)
    if shape:
        shapes[spec.model] = shape['params'],shape['layers'],shape['width'],shape['vocab']
    if spec.model not in shapes:
        return None
    params,layers,width,vocab = shapes[spec.model]
    if shape and 'lora' in shape:
        adapter = sum(shape['lora'][t] for t in spec.lora()['targets'])
    else:
        per_rank = lora_width(spec.model,width,shape)
        adapter = layers*sum(per_rank[t] for t in spec.lora()['targets'])
    base = params*(2 if spec.precision=='fast' else 4)
    large = params>local.LARGE
    if spec.method=='qlora':
        # Embeddings, a separate output layer and norms remain FP32 after PEFT preparation.
        full = vocab*width*(shape['embeddings'] if shape else 1)+(layers*2+1)*width
        base = full*(2 if large else 4)+int((params-full)*.55)
    trainable = adapter*spec.rank*16  # FP32 tensors, gradients and Adam moments
    tokens = (128 if spec.model=='demo' else 512)*(spec.reward.group if spec.reward else 1)
    stored = layers*width*48  # Per token, in all layers
    if shape and 'activations' in shape:
        stored = shape['kinds']['mamba']*shape['activations']+(layers-shape['kinds']['mamba'])*width*48
        if large:  # Fine-tuning keeps only the input of each layer and recomputes one layer at a time.
            stored = layers*width*4+shape['activations']
    workspace = tokens*(stored+vocab*8)
    # Reload verification keeps two copies of the base resident, except for large models.
    planned = (1 if large else 2)*base+trainable+workspace+256*1024**2
    out = dict(base_bytes=base,adapter_bytes=trainable,workspace_bytes=workspace)
    if shape and 'state' in shape:  # Mamba-2 layers keep a state for every answer that is being written.
        out['state_bytes'] = BATCH*shape['state']
        planned += out['state_bytes']
    if large:
        out['copies'] = 1
        out['margin_bytes'] = int(planned*MARGIN)
        planned += out['margin_bytes']
    out['planned_bytes'] = planned
    if spec.reward:
        # With recomputed activations only one layer is stored at a time.
        out['reduced_bytes'] = planned-tokens*(stored-stored//layers)
    return out
