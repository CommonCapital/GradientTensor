import json
import os

import pytest
from fastapi.testclient import TestClient

from gradienttensor import card, checks, cli, history, local, memory, models, playground, store, train
from gradienttensor.core import Pair, Spec, Turn, chat, layers
from gradienttensor.rewards import Reward
from test_chat import pairs
from test_qwen import resume, same_adapter, snapshot

# Traits of the Llama 3 template: a start token in the text, and today's date unless one is given.
LLAMA3 = ("{{- bos_token }}{% if not date_string is defined %}{% set date_string = strftime_now('%d %b %Y') %}{% endif %}"
          "{% if messages[0].role == 'system' %}{% set system = messages[0].content %}{% set messages = messages[1:] %}{% else %}{% set system = '' %}{% endif %}"
          "<|start|>system\n{{ date_string }} {{ system }}<|eot|>{% for m in messages %}<|start|>{{ m.role }}\n{{ m.content | trim }}<|eot|>{% endfor %}"
          "{% if add_generation_prompt %}<|start|>assistant\n{% endif %}")
# TinyLlama's prompt ends before the line break that precedes each reply, so replies cannot be placed exactly.
ZEPHYR = ("{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}<|eot|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)


def llama(path, template=None, tie=False, **config):
    """Tiny random Llama whose tokenizer adds a start token, as Llama's own tokenizers do."""
    import torch
    from tokenizers import Tokenizer, decoders, models as tm, pre_tokenizers, processors
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    vocab=['<|begin|>','<|eot|>','<|start|>']+sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer=Tokenizer(tm.BPE(vocab={s:i for i,s in enumerate(vocab)},merges=[]))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    tokenizer.add_special_tokens(vocab[:3])
    tokenizer.post_processor=processors.TemplateProcessing(single='<|begin|> $A',special_tokens=[('<|begin|>',0)])
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,bos_token='<|begin|>',eos_token='<|eot|>',
                                model_input_names=['input_ids','attention_mask'])
    if template:
        tok.chat_template=template
    torch.manual_seed(1)
    model=LlamaForCausalLM(LlamaConfig(**{**dict(vocab_size=len(tok),hidden_size=32,intermediate_size=48,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=12,max_position_embeddings=400,tie_word_embeddings=tie,
        bos_token_id=0,eos_token_id=1),**config}))
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def single(n=12):
    return [Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(n)]


def run(spec):
    job=cli.submit(spec)
    train.run(job)
    return job


def test_ids_state_what_a_model_can_do(tmp_path):
    plain=models.register(llama(tmp_path/'plain'))
    talks=models.register(llama(tmp_path/'talks',LLAMA3))
    odd=models.register(llama(tmp_path/'odd',ZEPHYR))
    qwen=models.register(snapshot(tmp_path/'qwen'))
    assert [m[:-64] for m in (plain,talks,odd,qwen)]==['llama-','llama-chat-','llama-','qwen2-chat-']
    assert [chat(m) for m in (plain,talks,odd,qwen)]==[False,True,False,True]
    assert models.register(tmp_path/'plain')==plain and local.info()[plain]['name']=='plain'
    assert layers(plain)[1]==('q_proj','v_proj')
    Spec(model=talks,rows=pairs())
    Spec(model=plain,rows=single(),method='qlora')
    Spec(model=plain,rows=single(),objective='grpo',reward=Reward(group=2,tokens=2))
    with pytest.raises(ValueError,match='chat model'):
        Spec(model=plain,rows=pairs())
    for bad in ('llama-'+'a'*63,'llama-chat-../x','mamba-'+'a'*64,plain+'/..'):
        with pytest.raises(ValueError):
            Spec(model=bad,rows=single())


def test_unsuitable_folders(tmp_path):
    good=llama(tmp_path/'good')
    def broken(name,change):
        import shutil
        path=tmp_path/name
        shutil.copytree(good,path)
        change(path)
        return path
    def config(**values):
        return lambda p:(p/'config.json').write_text(json.dumps({**json.loads((p/'config.json').read_text()),**values}))
    cases=dict(
        type=(config(model_type='mamba'),'Unsupported model type'),code=(config(auto_map={'AutoModel':'x.y'}),'custom code'),
        quant=(config(quantization_config={}|{'bits':4}),'quantized'),huge=(config(hidden_size=10**7),'hidden_size'),
        shape=(config(intermediate_size=64),'do not match'),layers=(config(num_hidden_layers=3),'do not match'),
        vocab=(config(vocab_size=100),'more tokens'),
        missing=(lambda p:(p/'tokenizer.json').unlink(),'Missing file: tokenizer.json'),
        damaged=(lambda p:(p/'model.safetensors').write_bytes(b'abc'),'damaged'),
        shards=(lambda p:((p/'model.safetensors').unlink(),(p/'model.safetensors.index.json').write_text('{}')),'index.json is damaged'))
    for name,(change,message) in cases.items():
        with pytest.raises(ValueError,match=message):
            models.register(broken(name,change))
    outside=tmp_path/'secret.txt'
    outside.write_text('x')
    def link(p):
        (p/'LICENSE').symlink_to(outside)
    with pytest.raises(ValueError,match='is a link'):
        models.register(broken('link',link))
    assert not list((tmp_path/'models').glob('*')) and not local.info()


def test_hugging_face_cache_folder(tmp_path):
    source=llama(tmp_path/'source')
    snapshots=tmp_path/'hub'/'models--some-org--tiny-llama'/'snapshots'/('a'*40)
    blobs=tmp_path/'hub'/'models--some-org--tiny-llama'/'blobs'
    snapshots.mkdir(parents=True)
    blobs.mkdir()
    for i,file in enumerate(sorted(source.iterdir())):
        file.rename(blobs/str(i))
        (snapshots/file.name).symlink_to(os.path.relpath(blobs/str(i),snapshots))
    model=models.register(snapshots)
    assert local.info()[model]['name']=='some-org/tiny-llama'
    assert not any(p.is_symlink() for p in local.folder(model).iterdir())


@pytest.mark.parametrize('kind',['plain','tied','chat'])
def test_train_resume_and_playground(tmp_path,kind):
    model=models.register(llama(tmp_path/'my-model',LLAMA3 if kind=='chat' else None,tie=kind=='tied'))
    rows=pairs() if kind=='chat' else single()
    spec=lambda steps:Spec(model=model,steps=steps,lr=.01,rank=4,seed=7,rows=rows)
    root=tmp_path/'runs'
    control=run(spec(5))
    assert same_adapter(root,resume(root,run(spec(2)),2,5),control)
    report=history.read(control)['report']
    # The studio, which only reads files, agrees with the worker about lengths and sizes.
    shown=checks.run(checks.Check(rows=rows,model=model))['tokens']
    assert [shown[k] for k in ('longest','median','limit')]==[report['data'][k] for k in ('longest','median','limit')]
    from safetensors.torch import load_file
    weights=load_file(root/control/'adapter'/'adapter_model.safetensors')
    assert sum(w.numel() for w in weights.values())*16==memory.estimate(spec(5))['adapter_bytes']
    assert memory.estimate(spec(5))['base_bytes']==4*sum(w.numel() for w in load_file(local.folder(model)/'model.safetensors').values())
    # The base is shared with the import, and exports name it without a path on this computer.
    assert (root/control/'base'/'model.safetensors').samefile(local.folder(model)/'model.safetensors')
    exported=''.join(p.read_text() for p in (root/control/'adapter').iterdir() if p.suffix in ('.json','.md'))
    assert str(tmp_path) not in exported and json.loads((root/control/'adapter'/'adapter_config.json').read_text())['base_model_name_or_path']=='my-model'
    assert '- Base: my-model' in card.render(report)
    test=spec(5).split()['test']
    result=playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=12,
        items=[playground.Item(text=r.prompt,reference=r.completion,history=r.history) for r in test]))
    assert [i['outputs'][control]['text'] for i in result['items']]==report['test_after']['predictions']


def test_prompts_start_as_the_tokenizer_expects(tmp_path):
    folder=tmp_path/'run'
    folder.mkdir()
    model=models.register(llama(tmp_path/'plain'))
    _,tok=models.local_decoder(folder,model,False)
    ids,_,n=train.encode(tok,Pair(prompt='hi',completion='yes'),400,model)
    assert ids[:n]==tok.encode('hi\n') and ids[0]==tok.bos_token_id and ids.count(tok.bos_token_id)==1
    (tmp_path/'chat').mkdir()
    model=models.register(llama(tmp_path/'talks',LLAMA3))
    _,tok=models.local_decoder(tmp_path/'chat',model,False)
    text=models.render(tok,model,'sft','hi',[Turn(role='system',content='Be kind.')])
    assert text==f'<|begin|><|start|>system\n{local.DATE} Be kind.<|eot|><|start|>user\nhi<|eot|><|start|>assistant\n'


def test_grpo(tmp_path,monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))
    model=models.register(llama(tmp_path/'plain'))
    job=run(Spec(model=model,steps=2,rows=single(),objective='grpo',reward=Reward(group=4,tokens=2,temperature=1.)))
    assert history.read(job)['report']['changed']


def test_import_is_the_first_thing_done(tmp_path,monkeypatch):
    fresh=tmp_path/'new'/'home'
    for module in (store,models):
        monkeypatch.setattr(module,'ROOT',fresh)
    assert (fresh/'models'/models.register(llama(tmp_path/'plain'))).is_dir()


def test_model_code_loads_on_a_real_device(tmp_path):
    """Some installations (Kaggle's) fail if model code is first imported while the meta device is active."""
    import subprocess
    import sys
    script="""
import sys, torch
class Watch:
    def find_spec(self,name,path=None,target=None):
        if name.startswith('transformers.models.') and '.modeling_' in name:
            print(name.rsplit('.',1)[1],torch.empty(0).device)
sys.meta_path.insert(0,Watch())
from gradienttensor.models import register
register(sys.argv[1])
"""
    out=subprocess.run([sys.executable,'-c',script,str(llama(tmp_path/'plain'))],capture_output=True,text=True,
                       env={**os.environ,'GT_HOME':str(tmp_path/'home')},check=True).stdout
    assert 'modeling_llama cpu' in out and 'meta' not in out


def test_changed_import_is_refused(tmp_path):
    model=models.register(llama(tmp_path/'plain'))
    config=local.folder(model)/'config.json'
    config.write_text(config.read_text()+' ')
    with pytest.raises(ValueError,match='changed'):
        local.verify(model)
    with pytest.raises(ValueError,match='not on this computer'):
        local.verify('llama-'+'a'*64)


def test_api(tmp_path,monkeypatch):
    client=TestClient(cli.application('test'),headers={'Authorization':'Bearer test'})
    monkeypatch.setenv('GT_HOME',str(tmp_path))
    source=llama(tmp_path/'friendly name')
    answer=client.post('/api/models',json=dict(path=str(source)))
    assert answer.status_code==200,answer.text
    model=answer.json()['id']
    setup=client.get('/api/setup').json()
    assert model in setup['models'] and setup['names']=={model:'friendly name'}
    assert client.post('/api/memory',json=dict(model=model,rows=[r.model_dump() for r in single()])).json()['planned_bytes']>0
    (source/'tokenizer.json').unlink()
    assert client.post('/api/models',json=dict(path=str(source))).json()['detail']=='Missing file: tokenizer.json'
    for bad in ('relative',str(tmp_path/'none')):
        assert 'full path' in client.post('/api/models',json=dict(path=bad)).json()['detail']
    assert client.post('/api/notebook',json=dict(model=model,rows=[r.model_dump() for r in single()])).status_code==422
