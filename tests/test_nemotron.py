"""Hybrid Nemotron models: Mamba-2, attention and MLP layers, computed by nemotron.py."""
import json

import pytest

from gradienttensor import checks, history, local, memory, merge, models, playground, train
from gradienttensor.core import Pair, Spec, chat, layers, thinks
from gradienttensor.rewards import Reward
from test_chat import pairs
from test_families import isolate, tokens  # noqa: F401 (isolate is a fixture)
from test_local import run, single
from test_qwen import resume, same_adapter

# The published rules. Nemotron 3: a switch, and an empty thinking block before every reply.
THREE = ("{% if messages[0].role == 'system' %}{% set system = messages[0].content %}{% set messages = messages[1:] %}{% else %}{% set system = '' %}{% endif %}"
         "<|im_start|>system\n{{ system }}<|im_end|>\n{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think></think>{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}"
         "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and not enable_thinking %}<think></think>{% else %}<think>\n{% endif %}{% endif %}")
# Nano 9B v2: a word in the system message, a line break before the end token, and no block before earlier replies.
TWO = ("{% set ns = namespace(on=true) %}{% for m in messages %}{% if m.role != 'assistant' and '/no_think' in m.content %}{% set ns.on = false %}{% endif %}{% endfor %}"
       "{% if messages[0].role == 'system' %}{% set system = messages[0].content.replace('/no_think', '').strip() %}{% set messages = messages[1:] %}{% else %}{% set system = '' %}{% endif %}"
       "<|im_start|>System\n{{ system }}\n{% for m in messages %}{% if m.role == 'user' %}<|user|>User\n{{ m.content.replace('/no_think', '').strip() }}\n"
       "{% else %}<|user|>Assistant\n{{ m.content.strip() }}\n<|im_end|>\n{% endif %}{% endfor %}"
       "{% if add_generation_prompt %}<|user|>Assistant\n{% if ns.on %}<think>\n{% else %}<think></think>{% endif %}{% endif %}")
SIZES = dict(hidden_size=32,intermediate_size=48,num_attention_heads=4,num_key_value_heads=2,head_dim=8,ssm_state_size=8,
             mamba_num_heads=4,mamba_head_dim=12,n_groups=2,conv_kernel=4,max_position_embeddings=512)


def hybrid(path, template=THREE, pattern='M-M*-', **config):
    import torch
    from gradienttensor.nemotron import NemotronHConfig, NemotronHForCausalLM
    vocab = tokens(path,['<unk>','<s>','<|im_end|>','<|im_start|>','<|user|>'],template,bos_token='<s>',eos_token='<|im_end|>')
    torch.manual_seed(1)
    NemotronHForCausalLM(NemotronHConfig(vocab_size=len(vocab),hybrid_override_pattern=pattern,bos_token_id=1,eos_token_id=2,
                                         **{**SIZES,**config})).to(torch.bfloat16).save_pretrained(path)
    # As published: custom code that must never run, and the older number of layers.
    file = path/'config.json'
    file.write_text(json.dumps(dict(json.loads(file.read_text()),num_hidden_layers=len(pattern),mlp_hidden_act='relu2',
                                    auto_map=dict(AutoModelForCausalLM='modeling_nemotron_h.NemotronHForCausalLM'))))
    return path


def random_model(pattern='M-MM*-M*-'):
    import torch
    from gradienttensor.nemotron import NemotronHConfig, NemotronHForCausalLM
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(vocab_size=97,hybrid_override_pattern=pattern,**SIZES)).eval()
    with torch.no_grad():  # Untrained states fade at once. Slower ones reach across chunks.
        for name,p in model.named_parameters():
            if name.endswith('A_log'):
                p.uniform_(0,2.5)
            if name.endswith('dt_bias'):
                p.uniform_(-5,1)
    return model


def test_a_whole_text_equals_one_token_at_a_time():
    import torch
    from gradienttensor.nemotron import CHUNK
    model = random_model()
    ids = torch.randint(0,97,(2,2*CHUNK+7),generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        whole = model(ids).logits
        past,steps = None,[]
        for part in [ids[:,:CHUNK+3],*ids[:,CHUNK+3:].split(1,1)]:
            out = model(part,past_key_values=past,use_cache=True)
            past = out.past_key_values
            steps.append(out.logits)
    torch.testing.assert_close(torch.cat(steps,1),whole,atol=2e-6,rtol=1e-5)


def test_matches_the_recurrence_written_out():
    import torch
    from gradienttensor.nemotron import scan
    g = torch.Generator().manual_seed(5)
    x,b,c = torch.randn(1,150,4,3,generator=g),torch.randn(1,150,2,5,generator=g),torch.randn(1,150,2,5,generator=g)
    dt,rate = torch.rand(1,150,4,generator=g)*.2,-torch.rand(4,generator=g)
    y,last = scan(x,b,c,dt,rate,None)
    for head in range(4):
        state = torch.zeros(5,3)
        for t in range(150):
            state = state*(rate[head]*dt[0,t,head]).exp()+dt[0,t,head]*torch.outer(b[0,t,head//2],x[0,t,head])
            torch.testing.assert_close(y[0,t,head],state.T@c[0,t,head//2],atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(last[0,head],state,atol=1e-5,rtol=1e-4)


def test_padding_and_recomputing_change_nothing():
    import torch
    model = random_model()
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(1,97,(n,),generator=g).tolist() for n in (3,20,90)]
    ids = torch.tensor([[0]*(90-len(p))+p for p in prompts])
    mask = torch.tensor([[0]*(90-len(p))+[1]*len(p) for p in prompts])
    options = dict(max_new_tokens=12,do_sample=False,pad_token_id=0,eos_token_id=None)
    together = model.generate(ids,attention_mask=mask,**options)[:,90:]
    for p,found in zip(prompts,together):
        alone = torch.tensor([p])
        assert torch.equal(model.generate(alone,attention_mask=torch.ones_like(alone),**options)[0,len(p):],found)
    model.train()
    grads = []
    for recompute in (False,True):
        if recompute:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        model.zero_grad()
        model(ids[2:],labels=ids[2:]).loss.backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    assert all(torch.equal(a,b) for a,b in zip(*grads))


@pytest.mark.parametrize('template,shown',[
    (THREE,'<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nitem 0<|im_end|>\n<|im_start|>assistant\n<think></think>noted 0<|im_end|>\n'
           '<|im_start|>user\nnext?<|im_end|>\n<|im_start|>assistant\n<think></think>'),
    (TWO,'<|im_start|>System\nBe brief.\n<|user|>User\nitem 0\n<|user|>Assistant\nnoted 0\n<|im_end|>\n<|user|>User\nnext?\n<|user|>Assistant\n<think></think>')])
def test_thinking_is_off(tmp_path,template,shown):
    model = models.register(hybrid(tmp_path/'m',template))
    assert model.startswith('nemotronh-chat-') and chat(model) and thinks(model)
    assert layers(model)[1]==('q_proj','v_proj','in_proj','out_proj')
    tok = local.tokenizer(local.folder(model))
    row = pairs()[0]
    assert models.render(tok,model,'sft',row.prompt,row.history)==local.chat_text(local.folder(model),row.prompt,row.history)==shown
    assert models.render(tok,model,'sft','hi')==local.chat_text(local.folder(model),'hi') and models.render(tok,model,'sft','hi').endswith('<think></think>')
    ids,labels,_ = train.encode(tok,row,512,model)
    gap = '\n' if template is TWO else ''
    assert tok.decode([i for i,l in zip(ids,labels) if l!=-100])==f'noted 0{gap}<|im_end|>1<|im_end|>'
    assert row.history[0].content=='Be brief.'
    with pytest.raises(ValueError,match='thinking turned off'):
        Spec(model=model,rows=[*pairs(),Pair(prompt='p',completion='<think>x</think>y')])


@pytest.mark.parametrize('large',[False,True])
def test_train_resume_playground_and_merge(tmp_path,monkeypatch,large):
    if large:
        monkeypatch.setattr(local,'LARGE',1000)
    model = models.register(hybrid(tmp_path/'m'))
    spec = lambda steps:Spec(model=model,steps=steps,lr=.01,rank=4,seed=7,rows=pairs())
    root = tmp_path/'runs'
    control = run(spec(5))
    assert same_adapter(root,resume(root,run(spec(2)),2,5),control)
    report = history.read(control)['report']
    assert report['reload_verified'] and report.get('recomputed_activations',False)==large
    from safetensors.torch import load_file
    weights = load_file(root/control/'adapter'/'adapter_model.safetensors')
    assert sum(w.numel() for w in weights.values())*16==memory.estimate(spec(5))['adapter_bytes']
    assert {k.split('.')[-3] for k in weights}=={'q_proj','v_proj','in_proj','out_proj'}
    shown = checks.run(checks.Check(rows=pairs(),model=model))['tokens']
    assert [shown[k] for k in ('longest','median')]==[report['data'][k] for k in ('longest','median')]
    result = playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=report['data']['budget'],
        items=[playground.Item(text=r.prompt,reference=r.completion,history=r.history) for r in spec(5).split()['test']]))
    assert [i['outputs'][control]['text'] for i in result['items']]==report['test_after']['predictions']
    found = merge.export(control,tmp_path/'merged')
    assert found['checks']['same_as_adapter']==found['checks']['prompts']
    assert 'from gradienttensor import nemotron' in (tmp_path/'merged'/'README.md').read_text()
    # Usable elsewhere: the published weight names, and no reference to code that is not in the folder.
    assert set(local.header(tmp_path/'merged'/'model.safetensors'))==set(local.header(tmp_path/'m'/'model.safetensors'))
    config = json.loads((tmp_path/'merged'/'config.json').read_text())
    assert 'auto_map' not in config and config['hybrid_override_pattern']=='M-M*-'
    assert models.register(tmp_path/'merged').startswith('nemotronh-chat-')


def test_grpo(tmp_path,monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,text:dict(correctness=0.,format=1.,total=(sum(map(ord,text))%7)/6))
    job = run(Spec(model=models.register(hybrid(tmp_path/'m')),objective='grpo',steps=2,lr=.01,rank=4,rows=single(),reward=Reward(group=2,tokens=2,temperature=1.)))
    assert history.read(job)['report']['reload_verified']


def test_refused(tmp_path):
    source = hybrid(tmp_path/'m')
    file = source/'config.json'
    good = json.loads(file.read_text())
    for change,message in ((dict(hybrid_override_pattern='MEM*E'),'Mixture-of-experts'),(dict(hybrid_override_pattern='M-M*'),'hybrid_override_pattern'),
                           (dict(mlp_hidden_act='silu'),'mlp_hidden_act'),(dict(use_bias=True),'use_bias'),(dict(n_groups=3),'layer sizes'),
                           (dict(quantization_config={}|dict(bits=4)),'quantized'),(dict(hidden_size=48),'do not match')):
        file.write_text(json.dumps(dict(good,**change)))
        with pytest.raises(ValueError,match=message):
            models.register(source)
    file.write_text(json.dumps(good))
    model = models.register(source)
    with pytest.raises(ValueError,match='16-bit range'):
        Spec(model=model,precision='fast',rows=pairs())
    with pytest.raises(ValueError,match='Unknown layers'):
        Spec(model=model,targets=['gate_proj'],rows=pairs())


def test_estimate_of_the_published_sizes(monkeypatch,tmp_path):
    """Nemotron 3 Nano 4B with QLoRA: must fit a Kaggle T4."""
    config = dict(model_type='nemotron_h',hidden_size=3136,intermediate_size=12544,num_attention_heads=40,num_key_value_heads=8,head_dim=128,vocab_size=131072,
        max_position_embeddings=262144,num_hidden_layers=42,hybrid_override_pattern='M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-',
        ssm_state_size=128,mamba_num_heads=96,mamba_head_dim=80,n_groups=8,conv_kernel=4)
    (tmp_path/'config.json').write_text(json.dumps(config))
    monkeypatch.setattr(local,'tensors',lambda path:dict(all=('BF16',(3_970_000_000,)),**{'lm_head.weight':('BF16',(1,))}))
    shape = local.shape(str(tmp_path))
    assert shape['kinds']==dict(mamba=21,attention=4,mlp=17)
    monkeypatch.setattr(local,'describe',lambda model:shape)
    plan = memory.estimate(Spec(model='nemotronh-chat-'+'0'*64,method='qlora',rows=pairs()))
    assert 3e9<plan['base_bytes']<4e9 and plan['copies']==1 and 8.15e9<plan['planned_bytes']<.6*memory.T4_BYTES  # A full run used 8.15 GB.


def test_state_of_one_answer(tmp_path):
    """The memory estimate counts what the Mamba-2 layers really keep while answers are written."""
    import torch
    from gradienttensor.nemotron import NemotronHForCausalLM
    path = hybrid(tmp_path/'model')
    model = NemotronHForCausalLM.from_pretrained(path,dtype=torch.float32)
    with torch.no_grad():
        kept = model(torch.ones(3,9,dtype=torch.long),use_cache=True).past_key_values.mamba
    assert sum(t.nbytes for pair in kept.values() for t in pair)==3*local.shape(str(path))['state']
