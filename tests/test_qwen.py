import json

import pytest

from gradienttensor import cli, store, models, train, checkpoints
from gradienttensor.core import QWEN, Pair, Spec
from gradienttensor.rewards import Reward

CHAT = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    published=snapshot(tmp_path/'published')
    monkeypatch.setattr(models,'qwen_snapshot',lambda:published)


def snapshot(path):
    """Tiny random Qwen2 with the traits that matter: BF16 weights, chat template, sampling defaults."""
    import torch
    from tokenizers import Tokenizer, models as tm, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocab=['<|endoftext|>','<|im_start|>','<|im_end|>']+sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer=Tokenizer(tm.BPE(vocab={s:i for i,s in enumerate(vocab)},merges=[]))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    tokenizer.add_special_tokens(vocab[:3])
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,eos_token='<|im_end|>',pad_token='<|endoftext|>',
                                model_input_names=['input_ids','attention_mask'])
    tok.chat_template=CHAT
    torch.manual_seed(1)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok)+5,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
        tie_word_embeddings=True,bos_token_id=0,eos_token_id=2))
    model.to(torch.bfloat16).save_pretrained(path)
    tok.save_pretrained(path)
    # The published repository keeps the template inside tokenizer_config.json.
    (path/'chat_template.jinja').unlink(missing_ok=True)
    config=json.loads((path/'tokenizer_config.json').read_text())
    (path/'tokenizer_config.json').write_text(json.dumps(dict(config,chat_template=CHAT)))
    (path/'generation_config.json').write_text(json.dumps(dict(do_sample=True,repetition_penalty=1.1,
        temperature=.7,top_p=.8,top_k=20,bos_token_id=0,pad_token_id=0,eos_token_id=[2,0])))
    return path


def spec(steps,**extra):
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    return Spec(**{**dict(model=QWEN,steps=steps,lr=.01,rank=4,seed=7,rows=rows),**extra})


def resume(root,parent,step,total):
    continued,_=checkpoints.prepare(root/parent,step,total)
    child=cli.submit(continued)
    checkpoints.link(root/child,root/parent,step)
    train.run(child)
    return child


def same_adapter(root,a,b):
    import torch
    from safetensors.torch import load_file
    x,y=(load_file(root/j/'adapter'/'adapter_model.safetensors') for j in (a,b))
    return x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)


def test_spec_rules():
    spec(5,method='qlora')
    reward=Reward(group=2,tokens=2)
    spec(5,objective='grpo',reward=reward)
    with pytest.raises(ValueError,match='supervised'):
        spec(5,method='qlora',objective='grpo',reward=reward)
    with pytest.raises(ValueError,match='GRPO requires'):
        spec(5,model='smollm2',objective='grpo',reward=reward)


def test_loader_keeps_published_files_and_neutral_decoding(tmp_path):
    folder=tmp_path/'run'
    folder.mkdir()
    model,tok=models.qwen(folder,False)
    for name in ('config.json','model.safetensors','tokenizer.json','generation_config.json'):
        assert (folder/'base'/name).read_bytes()==(tmp_path/'published'/name).read_bytes()
    again,_=models.saved(folder,QWEN)
    for m in (model,again):
        g=m.generation_config
        assert not g.do_sample and g.repetition_penalty in (None,1.) and g.eos_token_id==tok.eos_token_id
        assert next(m.parameters()).dtype.is_floating_point and str(next(m.parameters()).dtype)=='torch.float32'
    text=models.render(tok,QWEN,'sft','hi')
    assert text=='<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n'
    assert text==models.render(tok,QWEN,'grpo','hi')
    ids,labels,n=train.encode(tok,Pair(prompt='hi',completion='yes'),128,QWEN)
    assert tok.decode(ids)==text+'yes<|im_end|>' and labels[:n]==[-100]*n and labels[n:]==ids[n:]
    assert ids[0]==tok.convert_tokens_to_ids('<|im_start|>')


def test_sft_resume_and_playground(tmp_path,monkeypatch):
    from gradienttensor import playground
    root=tmp_path/'runs'
    parent=cli.submit(spec(3))
    train.run(parent)
    child=resume(root,parent,3,6)
    control=cli.submit(spec(6))
    train.run(control)
    assert same_adapter(root,child,control)
    report=json.loads((root/control/'report.json').read_text())
    assert report['reload_verified'] and report['source']['revision']==models.QWEN_REVISION
    assert all('q_proj' in k or 'v_proj' in k for k in report['changed'])
    config=json.loads((root/control/'adapter'/'adapter_config.json').read_text())
    assert config['base_model_name_or_path']==models.QWEN_REPO
    rows=spec(6).split()['test']
    # The playground picks CUDA when present; this compares against CPU training outputs.
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)
    result=playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=12,
        items=[playground.Item(text=r.prompt,reference=r.completion) for r in rows]))
    for column,expected in (('base',report['test_before']),(control,report['test_after'])):
        assert [i['outputs'][column]['text'] for i in result['items']]==expected['predictions']


def test_grpo_resume_matches_uninterrupted(tmp_path,monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    def dense(config,reference,candidate):
        value=(sum(map(ord,candidate))%7)/6
        return dict(correctness=value,format=1.,total=value)
    monkeypatch.setattr(grpo,'score',dense)
    root=tmp_path/'runs'
    rl=dict(objective='grpo',reward=Reward(group=4,tokens=2,temperature=1.))
    parent=cli.submit(spec(3,**rl))
    train.run(parent)
    child=resume(root,parent,3,6)
    control=cli.submit(spec(6,**rl))
    train.run(control)
    assert same_adapter(root,child,control)
