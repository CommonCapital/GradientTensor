"""NVIDIA's hybrid Nemotron models (Nemotron 3 Nano 4B, Nemotron Nano 9B v2) in plain PyTorch.

Their layers are Mamba-2 state-space layers, a few attention layers without position embeddings, and MLPs. The
transformers version this project trains with does not have them, and NVIDIA's own files need custom code and
compiled CUDA extensions. This version needs neither, gives the same scores and has the same weight names, so
published weights load unchanged and merged models work elsewhere.

A Mamba-2 head keeps a matrix S (state size x head size) and reads one token x at a time:
    S <- exp(-a*dt) * S + dt * outer(B, x)      y = S.T @ C + D*x
where B, C and dt depend on the token. scan() computes this for a whole text: directly between the tokens of a
short chunk, and through S from one chunk to the next. The usual fallback without CUDA extensions expands
B and C to every head and state at once, about 3 GB per layer for 256 tokens of the 4B model. Multiplying them
first needs a few MB.

Mixture-of-experts variants (Nemotron 3 Nano 30B and larger) are not included.
The structure follows the Apache-2.0 implementation of Nemotron-H in Hugging Face Transformers.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache, GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

KINDS = {'M':'mamba','*':'attention','-':'mlp'}
CHUNK = 64  # Any size gives the same result. This one balances memory against the number of steps.


class NemotronHConfig(PretrainedConfig):
    model_type = 'nemotron_h'

    def __init__(self,vocab_size=131072,hidden_size=3136,hybrid_override_pattern='M-*-',intermediate_size=12544,
                 num_attention_heads=40,num_key_value_heads=8,head_dim=128,ssm_state_size=128,mamba_num_heads=96,mamba_head_dim=80,
                 n_groups=8,conv_kernel=4,layer_norm_epsilon=1e-5,max_position_embeddings=131072,initializer_range=.02,
                 use_cache=True,tie_word_embeddings=False,**kwargs):
        for unused in ('auto_map','num_hidden_layers'):  # Custom code is never used, and the pattern gives the number.
            kwargs.pop(unused,None)
        self.vocab_size,self.hidden_size,self.intermediate_size=vocab_size,hidden_size,intermediate_size
        self.hybrid_override_pattern=hybrid_override_pattern
        self.num_hidden_layers=len(hybrid_override_pattern)
        self.num_attention_heads,self.num_key_value_heads,self.head_dim=num_attention_heads,num_key_value_heads,head_dim
        self.ssm_state_size,self.mamba_num_heads,self.mamba_head_dim=ssm_state_size,mamba_num_heads,mamba_head_dim
        self.n_groups,self.conv_kernel=n_groups,conv_kernel
        self.layer_norm_epsilon,self.initializer_range=layer_norm_epsilon,initializer_range
        self.max_position_embeddings,self.use_cache=max_position_embeddings,use_cache
        super().__init__(tie_word_embeddings=tie_word_embeddings,**kwargs)


class RMSNorm(nn.Module):
    """Over groups of features if there are several, as inside Mamba-2 layers."""
    def __init__(self,width,eps,groups=1):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(width))
        self.eps,self.groups=eps,groups

    def forward(self,x):
        wide=x.float().unflatten(-1,(self.groups,-1))
        wide=wide*torch.rsqrt(wide.pow(2).mean(-1,keepdim=True)+self.eps)
        return self.weight*wide.flatten(-2).to(x.dtype)


def scan(x,b,c,dt,rate,state):
    """x: batch, tokens, heads, size. b and c: batch, tokens, groups, state size. dt: batch, tokens, heads.
    rate: heads. state: batch, heads, state size, size, before the first token, or None for zeros.
    Returns y without its D*x part, and the state after the last token."""
    batch,length,heads,size=x.shape
    groups=b.shape[2]
    each=heads//groups
    x=(x*dt[...,None]).transpose(1,2)              # batch, heads, tokens, size
    b,c=b.transpose(1,2),c.transpose(1,2)          # batch, groups, tokens, state size
    decay=(rate*dt).transpose(1,2)                 # batch, heads, tokens
    if state is None:
        state=x.new_zeros(batch,heads,b.shape[-1],size)
    out=[]
    for start in range(0,length,CHUNK):
        part=slice(start,start+CHUNK)
        xs,bs,cs=x[:,:,part],b[:,:,part],c[:,:,part]
        total=decay[:,:,part].cumsum(-1)           # Decay from the start of the chunk through each token.
        n=total.shape[-1]
        # Between tokens i >= j of this chunk: exp of the decay after j through i, times C_i . B_j
        gap=(total[...,None]-total[...,None,:]).masked_fill(torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1),-torch.inf)
        direct=gap.exp()*(cs@bs.transpose(-1,-2)).repeat_interleave(each,1)
        carried=cs.repeat_interleave(each,1)@state*total.exp()[...,None]
        out.append(direct@xs+carried)
        fade=(total[...,-1:]-total).exp()
        state=state*total[...,-1].exp()[...,None,None]+bs.repeat_interleave(each,1).transpose(-1,-2)@(xs*fade[...,None])
    return torch.cat(out,2).transpose(1,2),state


class Mamba(nn.Module):
    def __init__(self,config,layer):
        super().__init__()
        c=config
        self.layer,self.heads,self.size,self.groups,self.states,self.kernel=layer,c.mamba_num_heads,c.mamba_head_dim,c.n_groups,c.ssm_state_size,c.conv_kernel
        self.width=self.heads*self.size
        self.mixed=self.width+2*self.groups*self.states
        self.in_proj=nn.Linear(c.hidden_size,self.width+self.mixed+self.heads,bias=False)
        self.conv1d=nn.Conv1d(self.mixed,self.mixed,self.kernel,groups=self.mixed,padding=self.kernel-1)
        self.A_log=nn.Parameter(torch.arange(1,self.heads+1).float().log())
        self.D=nn.Parameter(torch.ones(self.heads))
        self.dt_bias=nn.Parameter(torch.full((self.heads,),-4.6))  # softplus gives .01
        self.norm=RMSNorm(self.width,c.layer_norm_epsilon,self.groups)
        self.out_proj=nn.Linear(self.width,c.hidden_size,bias=False)

    def forward(self,x,mask,cache):
        kind=x.dtype
        length=x.shape[1]
        if mask is not None:  # Padding must not reach the state.
            x=x*mask[...,None].to(kind)
        gate,mixed,dt=self.in_proj(x).split([self.width,self.mixed,self.heads],-1)
        before,state=cache.get(self.layer,(None,None)) if cache is not None else (None,None)
        mixed=mixed.transpose(1,2)
        # The convolution looks back a few tokens: at the cached ones, or at zeros before the text.
        seen=F.pad(mixed,(self.kernel-1,0)) if before is None else torch.cat([before,mixed],-1)
        mixed=F.silu(F.conv1d(seen.to(self.conv1d.weight.dtype),self.conv1d.weight,self.conv1d.bias,groups=self.mixed)).transpose(1,2)
        if mask is not None:
            mixed=mixed*mask[...,None].to(mixed.dtype)
        # The state is a long sum of small terms, so it is always computed in FP32.
        inner,b,c=mixed.float().split([self.width,self.groups*self.states,self.groups*self.states],-1)
        inner=inner.unflatten(-1,(self.heads,self.size))
        b,c=(t.unflatten(-1,(self.groups,self.states)) for t in (b,c))
        dt=F.softplus(dt.float()+self.dt_bias.float())
        y,state=scan(inner,b,c,dt,-self.A_log.float().exp(),state)
        if cache is not None:
            cache[self.layer]=seen[...,-(self.kernel-1):].detach(),state.detach()
        y=(y+inner*self.D.float()[:,None]).flatten(-2)
        return self.out_proj(self.norm(y*F.silu(gate.float())).to(kind))


class Attention(nn.Module):
    def __init__(self,config,layer):
        super().__init__()
        c=config
        # Caches count tokens in their first layer, so attention layers are numbered among themselves.
        self.layer,self.size,self.repeat=c.hybrid_override_pattern[:layer].count('*'),c.head_dim,c.num_attention_heads//c.num_key_value_heads
        self.q_proj=nn.Linear(c.hidden_size,c.num_attention_heads*c.head_dim,bias=False)
        self.k_proj=nn.Linear(c.hidden_size,c.num_key_value_heads*c.head_dim,bias=False)
        self.v_proj=nn.Linear(c.hidden_size,c.num_key_value_heads*c.head_dim,bias=False)
        self.o_proj=nn.Linear(c.num_attention_heads*c.head_dim,c.hidden_size,bias=False)

    def forward(self,x,mask,past):
        q,k,v=(p(x).unflatten(-1,(-1,self.size)).transpose(1,2) for p in (self.q_proj,self.k_proj,self.v_proj))
        if past is not None:
            k,v=past.update(k,v,self.layer)
        length,total=q.shape[2],k.shape[2]
        k,v=(t.repeat_interleave(self.repeat,1) for t in (k,v))
        allowed=None
        if length>1 or mask is not None:
            allowed=torch.ones(length,total,dtype=torch.bool,device=x.device).tril(total-length)[None,None]
            if mask is not None:
                allowed=allowed&mask[:,None,None].bool()
                # Rows of padding tokens would be empty, which gives NaN. Nothing reads their result.
                allowed=allowed|torch.eye(length,total,dtype=torch.bool,device=x.device).roll(total-length,1) if length>1 else allowed
        return self.o_proj(F.scaled_dot_product_attention(q,k,v,attn_mask=allowed).transpose(1,2).flatten(2))


class MLP(nn.Module):
    def __init__(self,config,layer):
        super().__init__()
        self.up_proj=nn.Linear(config.hidden_size,config.intermediate_size,bias=False)
        self.down_proj=nn.Linear(config.intermediate_size,config.hidden_size,bias=False)

    def forward(self,x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class Block(nn.Module):
    def __init__(self,config,layer):
        super().__init__()
        self.kind=KINDS[config.hybrid_override_pattern[layer]]
        self.norm=RMSNorm(config.hidden_size,config.layer_norm_epsilon)
        self.mixer=dict(mamba=Mamba,attention=Attention,mlp=MLP)[self.kind](config,layer)

    def forward(self,x,recent,mask,past,states):
        inside=self.norm(x)
        if self.kind=='mamba':
            return x+self.mixer(inside,recent,states)
        return x+(self.mixer(inside,mask,past) if self.kind=='attention' else self.mixer(inside))


class NemotronHPreTrainedModel(PreTrainedModel):
    config_class = NemotronHConfig
    base_model_prefix = 'backbone'
    supports_gradient_checkpointing = True
    _no_split_modules = ['Block']
    _supports_sdpa = True

    def _init_weights(self,module):
        if isinstance(module,(nn.Linear,nn.Embedding)) and not getattr(module.weight,'_is_hf_initialized',False):
            module.weight.data.normal_(0,self.config.initializer_range)


class NemotronHModel(NemotronHPreTrainedModel):
    def __init__(self,config):
        super().__init__(config)
        self.embeddings=nn.Embedding(config.vocab_size,config.hidden_size)
        self.layers=nn.ModuleList(Block(config,i) for i in range(config.num_hidden_layers))
        self.norm_f=RMSNorm(config.hidden_size,config.layer_norm_epsilon)
        self.gradient_checkpointing=False
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self,new):
        self.embeddings=new

    def forward(self,input_ids=None,attention_mask=None,past_key_values=None,inputs_embeds=None,use_cache=None):
        x=self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        recompute=self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        use_cache=(self.config.use_cache if use_cache is None else use_cache) and not recompute
        past=(DynamicCache() if past_key_values is None else past_key_values) if use_cache else None
        states=None
        if past is not None:
            # The states of the Mamba layers travel with the cache of the attention layers.
            if not hasattr(past,'mamba'):
                past.mamba={}
            states=past.mamba
        mask=attention_mask
        if mask is not None and bool((mask!=0).all()):
            mask=None
        recent=None if mask is None else mask[:,-x.shape[1]:]
        for layer in self.layers:
            x=(self._gradient_checkpointing_func(layer.__call__,x,recent,mask,past,states) if recompute
               else layer(x,recent,mask,past,states))
        return self.norm_f(x),past


class NemotronHForCausalLM(NemotronHPreTrainedModel, GenerationMixin):
    def __init__(self,config):
        super().__init__(config)
        self.backbone=NemotronHModel(config)
        self.lm_head=nn.Linear(config.hidden_size,config.vocab_size,bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.backbone.embeddings

    def set_input_embeddings(self,new):
        self.backbone.embeddings=new

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self,new):
        self.lm_head=new

    def forward(self,input_ids=None,attention_mask=None,past_key_values=None,inputs_embeds=None,labels=None,use_cache=None,
                logits_to_keep=0,**kwargs):
        x,past=self.backbone(input_ids,attention_mask,past_key_values,inputs_embeds,use_cache)
        logits=self.lm_head(x[:,-logits_to_keep:] if isinstance(logits_to_keep,int) else x[:,logits_to_keep])
        loss=None
        if labels is not None:
            loss=F.cross_entropy(logits[:,:-1].float().flatten(0,1),labels[:,1:].flatten(),ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss,logits=logits,past_key_values=past)


# Newer transformers versions have a class of their own. Every environment uses this one, so results agree.
AutoConfig.register('nemotron_h',NemotronHConfig,exist_ok=True)
AutoModelForCausalLM.register(NemotronHConfig,NemotronHForCausalLM,exist_ok=True)
try:
    # They also rename the published weights to fit their own class.
    from transformers.conversion_mapping import register_checkpoint_conversion_mapping
except ImportError:
    pass
else:
    register_checkpoint_conversion_mapping('nemotron_h',[],overwrite=True)
