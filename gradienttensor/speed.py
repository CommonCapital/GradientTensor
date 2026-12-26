"""Where a run spends its time, the optional 16-bit mode for NVIDIA GPUs, and batches of short examples."""
import time
from contextlib import contextmanager


class Clock:
    """Seconds per stage. A stage inside another one is not counted twice, so the parts add up to the run."""
    def __init__(self,sync=None,now=time.monotonic):
        self.sync,self.now=sync,now
        self.seconds={}
        self.stages=['setup']
        self.since=now()

    def turn(self):
        """Charge the time since the last change to the current stage."""
        if self.sync:
            self.sync()  # A GPU works in the background: wait, so its work counts where it was started.
        now=self.now()
        self.seconds[self.stages[-1]]=self.seconds.get(self.stages[-1],0)+now-self.since
        self.since=now

    def switch(self,stage):
        """Everything from here on, outside other stages."""
        self.turn()
        self.stages[-1]=stage

    @contextmanager
    def __call__(self,stage):
        self.turn()
        self.stages.append(stage)
        try:
            yield
        finally:
            self.turn()
            self.stages.pop()

    def report(self):
        self.turn()
        return {k:round(v,3) for k,v in self.seconds.items()}


# Small gradients would become zero in 16 bits. A fixed factor needs no state in checkpoints, and a power of two
# is undone exactly.
SCALE=1024.


def halve(model):
    """Store the frozen base in FP16. Buffers, such as rotary frequencies, and the output scores stay exact."""
    import torch
    for p in model.parameters():
        if p.dtype.is_floating_point:
            p.data=p.data.to(torch.float16)
    model.get_output_embeddings().register_forward_hook(lambda module,inputs,output:output.float())
    return model


def protect(params):
    """Undo SCALE as gradients arrive at the FP32 adapter, before they are added, clipped or used."""
    for p in params:
        p.register_hook(lambda grad:grad/SCALE)


OVERFLOW='A gradient exceeded the 16-bit range. Start the run again with precision standard'


def finite(params):
    import torch
    if not all(bool(torch.isfinite(p.grad).all()) for p in params if p.grad is not None):
        raise ArithmeticError(OVERFLOW)


def slim(model):
    """Prepare a large 4-bit model: embeddings and output layer in FP16, which saves gigabytes. Everything between
    them, and the output scores, computes as in smaller models, whose embeddings are kept in FP32."""
    import torch
    inside,head=model.get_input_embeddings(),model.get_output_embeddings()
    wide={id(inside.weight),id(head.weight)}
    for p in model.parameters():
        p.requires_grad=False
        if p.dtype.is_floating_point and type(p).__name__!='Params4bit':
            p.data=p.data.to(torch.float16 if id(p) in wide else torch.float32)
    inside.register_forward_hook(lambda module,inputs,output:output.float())
    head.register_forward_pre_hook(lambda module,inputs:(inputs[0].to(module.weight.dtype),*inputs[1:]))
    head.register_forward_hook(lambda module,inputs,output:output.float())
    return model


def batches(lengths,room):
    """Positions grouped so that each group, padded to its longest member, fits in room tokens.
    Similar lengths go together, which wastes the least on padding. Memory stays within that of one full example."""
    out=[]
    for i in sorted(range(len(lengths)),key=lambda i:(-lengths[i],i)):
        if out and (len(out[-1])+1)*lengths[out[-1][0]]<=room:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def losses(model,examples,device):
    """The mean loss of each example, as if it were computed alone.
    Padding goes on the right, where a causal model never looks back from, so no attention mask is needed.
    Any token will do: the first one, because Transformers warns about its own padding token without a mask."""
    import torch
    width=max(len(ids) for ids,_,_ in examples)
    ids=torch.tensor([ids+ids[:1]*(width-len(ids)) for ids,_,_ in examples],device=device)
    labels=torch.tensor([labels+[-100]*(width-len(labels)) for _,labels,_ in examples],device=device)[:,1:]
    trained=labels!=-100
    scores=model(input_ids=ids).logits[:,:-1][trained].float()
    each=torch.nn.functional.cross_entropy(scores,labels[trained],reduction='none')
    row=trained.nonzero()[:,0]
    return each.new_zeros(len(examples)).index_add(0,row,each)/trained.sum(1)
