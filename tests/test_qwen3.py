import json

import pytest

from gradienttensor import card, checks, cli, history, local, memory, merge, models, playground, store, train
from gradienttensor.core import QWEN3, Pair, Spec, chat, thinks
from gradienttensor.rewards import Reward
from test_chat import pairs
from test_qwen import resume, same_adapter, snapshot

# Traits of the published template: thinking is on unless refused, and the empty block that turns it off
# stands before the last reply only.
THINKING = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content.split('</think>')[-1] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)
    published=qwen3(tmp_path/'published')
    def locate(model):
        assert model==QWEN3
        return published
    monkeypatch.setattr(models,'qwen_snapshot',locate)


def qwen3(path):
    """Tiny random Qwen3 that also stores its shared output layer, as the published file does."""
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    snapshot(path)
    vocab=json.loads((path/'config.json').read_text())['vocab_size']
    torch.manual_seed(1)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=vocab,hidden_size=32,intermediate_size=48,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,head_dim=12,max_position_embeddings=512,tie_word_embeddings=True,bos_token_id=0,eos_token_id=2))
    model.to(torch.bfloat16).save_pretrained(path)
    weights=load_file(path/'model.safetensors')
    save_file({**weights,'lm_head.weight':weights['model.embed_tokens.weight'].clone()},path/'model.safetensors',metadata=dict(format='pt'))
    config=json.loads((path/'tokenizer_config.json').read_text())
    (path/'tokenizer_config.json').write_text(json.dumps(dict(config,chat_template=THINKING)))
    return path


def test_thinking_is_off_in_every_prompt(tmp_path):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(tmp_path/'published')
    model=models.register(tmp_path/'published')
    assert model.startswith('qwen3-chat-') and chat(model) and thinks(model) and thinks(QWEN3)
    assert not thinks('qwen2.5-0.5b') and not thinks('qwen3-'+'a'*64)
    row=pairs()[0]
    for history in ([],row.history):
        text=models.render(tok,QWEN3,'sft','next?',history)
        assert text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n') and text.count('<think>')==1
        assert text==models.qwen_text('next?',history,QWEN3)==models.render(tok,model,'grpo','next?',history)==local.chat_text(local.folder(model),'next?',history)
    # Earlier replies have no such block in the real format, and are still found and trained.
    ids,labels,n=train.encode(tok,row,512,QWEN3)
    assert tok.decode([i for i,l in zip(ids,labels) if l!=-100])=='noted 0<|im_end|>1<|im_end|>'
    assert labels[n:]==ids[n:]


def test_answers_with_thinking_are_refused():
    rows=pairs()
    reasoned=[Pair(prompt=r.prompt,history=r.history,completion='<think>hm</think>'+r.completion) for r in rows]
    for model in (QWEN3,'qwen3-chat-'+'a'*64):
        Spec(model=model,rows=rows)
        with pytest.raises(ValueError,match='thinking turned off'):
            Spec(model=model,rows=reasoned)
    Spec(model='qwen2.5-0.5b',rows=reasoned)


@pytest.mark.parametrize('kind',['built-in','imported'])
def test_train_resume_playground_and_merge(tmp_path,kind):
    model=QWEN3 if kind=='built-in' else models.register(tmp_path/'published')
    spec=lambda steps:Spec(model=model,steps=steps,lr=.01,rank=4,seed=7,rows=pairs())
    root=tmp_path/'runs'
    def run(s):
        job=cli.submit(s)
        train.run(job)
        return job
    control=run(spec(5))
    assert same_adapter(root,resume(root,run(spec(2)),2,5),control)
    report=history.read(control)['report']
    test=spec(5).split()['test']
    result=playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=report['data']['budget'],
        items=[playground.Item(text=r.prompt,reference=r.completion,history=r.history) for r in test]))
    assert [i['outputs'][control]['text'] for i in result['items']]==report['test_after']['predictions']
    text=card.render(report)
    assert 'enable_thinking=False' in text and 'thinking turned off' in text
    if kind=='built-in':
        assert report['source']==dict(repo='Qwen/Qwen3-0.6B',revision=models.PINS[QWEN3][1]) and '# Qwen3-0.6B' in text
        assert f"apply_chat_template([dict(role='user',content='YOUR PROMPT')],tokenize=False,add_generation_prompt=True,enable_thinking=False)" in text
    else:
        shown=checks.run(checks.Check(rows=pairs(),model=model))['tokens']
        assert [shown[k] for k in ('longest','median')]==[report['data'][k] for k in ('longest','median')]
        # The output layer shared with the embeddings is one tensor in memory.
        from transformers import AutoModelForCausalLM
        assert memory.estimate(spec(5))['base_bytes']==4*sum(p.numel() for p in AutoModelForCausalLM.from_pretrained(local.folder(model)).parameters())
    found=merge.export(control,tmp_path/'merged')
    assert found['checks']['same_as_adapter']==found['checks']['prompts'] and found['precision']=='bfloat16'
    assert 'enable_thinking=False' in (tmp_path/'merged'/'README.md').read_text()


def test_grpo(tmp_path,monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,text:dict(correctness=0.,format=1.,total=(sum(map(ord,text))%7)/6))
    seen=[]
    real=grpo.render
    monkeypatch.setattr(grpo,'render',lambda *a:seen.append(real(*a)) or seen[-1])
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    job=cli.submit(Spec(model=QWEN3,objective='grpo',steps=2,lr=.01,rank=4,rows=rows,reward=Reward(group=2,tokens=2,temperature=1.)))
    train.run(job)
    assert history.read(job)['report']['reload_verified']
    assert seen and all(t.endswith('</think>\n\n') for t in seen)


@pytest.mark.parametrize('model',[QWEN3,'demo'])
def test_recomputed_activations_change_nothing(tmp_path,monkeypatch,model):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,text:dict(correctness=0.,format=1.,total=(sum(map(ord,text))%7)/6))
    real=grpo.optimize
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    calls=[]
    from transformers import PreTrainedModel
    original=PreTrainedModel.gradient_checkpointing_enable
    monkeypatch.setattr(PreTrainedModel,'gradient_checkpointing_enable',lambda self,**k:(calls.append(k),original(self,**k))[1])
    def run(recompute):
        monkeypatch.setattr(grpo,'optimize',lambda *a:real(*a[:-2],recompute,a[-1]))
        # Dropout has to repeat the same random choices when a layer runs again.
        job=cli.submit(Spec(model=model,objective='grpo',steps=4,lr=.01,rank=4,dropout=.2,rows=rows,reward=Reward(group=4,tokens=6,temperature=1.)))
        train.run(job)
        return job
    stored=run(False)
    assert not calls
    recomputed=run(True)
    assert calls==[dict(gradient_checkpointing_kwargs=dict(use_reentrant=False))]*4
    assert same_adapter(tmp_path/'runs',stored,recomputed)
    predictions=[history.read(j)['report']['test_after']['predictions'] for j in (stored,recomputed)]
    assert predictions[0]==predictions[1]


def test_memory_saving_starts_before_the_gpu_is_full():
    from gradienttensor.memory import T4_BYTES, estimate, tight
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    plan=lambda model:estimate(Spec(model=model,objective='grpo',rank=8,rows=rows,reward=Reward(group=8,tokens=8)))
    # Qwen2.5 fits a T4 as it is; Qwen3 with the same settings ran out of memory there.
    assert not tight(plan('qwen2.5-0.5b')['planned_bytes'],T4_BYTES)
    large=plan(QWEN3)
    assert tight(large['planned_bytes'],T4_BYTES) and not tight(large['reduced_bytes'],T4_BYTES)
    assert 'reduced_bytes' not in estimate(Spec(model=QWEN3,rows=rows))


def test_planning_sizes():
    """Counted from the published file: 751,632,384 stored values less the repeated output layer."""
    estimate=memory.estimate(Spec(model=QWEN3,rows=pairs(),rank=8))
    assert estimate['base_bytes']==4*(751632384-151936*1024)
    assert estimate['adapter_bytes']==28*8*16*((1024+2048)+(1024+1024))
