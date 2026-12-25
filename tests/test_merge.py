import json

import pytest
from fastapi.testclient import TestClient

from gradienttensor import cli, history, merge, models, store, train
from gradienttensor.core import Spec, fixture
from test_chat import pairs
from test_local import LLAMA3, llama, run, single


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)


def small():
    spec=fixture()
    spec.steps=3
    return run(spec)


@pytest.mark.parametrize('kind',['plain','tied','chat'])
def test_merged_model_works_alone(tmp_path,kind):
    """The folder must give the trained answers with nothing but transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    model=models.register(llama(tmp_path/'my-model',LLAMA3 if kind=='chat' else None,tie=kind=='tied'))
    spec=Spec(model=model,steps=5,lr=.01,rank=4,seed=7,rows=pairs() if kind=='chat' else single())
    job=run(spec)
    out=tmp_path/'out'/'merged'
    found=merge.export(job,out)
    report=history.read(job)['report']
    assert found['checks']['same_as_adapter']==found['checks']['prompts']==found['checks']['same_as_run']==len(spec.split()['test'])
    assert found['precision']=='float32' and not found['warnings']
    before,after=load_file(tmp_path/'runs'/job/'base'/'model.safetensors'),load_file(out/'model.safetensors')
    assert before.keys()==after.keys() and any(not torch.equal(before[k],after[k]) for k in before)
    net,tok=AutoModelForCausalLM.from_pretrained(out),AutoTokenizer.from_pretrained(out)
    row=spec.split()['test'][0]
    ids=torch.tensor([tok.encode(models.render(tok,model,'sft',row.prompt,row.history),add_special_tokens=False)])
    text=tok.decode(net.generate(ids,max_new_tokens=report['data']['budget'])[0,ids.shape[1]:],skip_special_tokens=True)
    assert text==report['test_after']['predictions'][0]
    # Nothing about this computer or the examples may travel with the model.
    shared=''.join(p.read_text() for p in out.iterdir() if p.suffix in ('.json','.md') and p.name!='tokenizer.json')
    assert str(tmp_path) not in shared and row.prompt not in shared
    assert 'complete model' in shared and 'PeftModel' not in shared
    assert [p.name for p in out.parent.iterdir()]==['merged']


def test_precision_follows_the_base(tmp_path):
    import torch
    from transformers import LlamaForCausalLM
    from safetensors.torch import load_file
    source=llama(tmp_path/'half')
    LlamaForCausalLM.from_pretrained(source).to(torch.bfloat16).save_pretrained(source)
    job=run(Spec(model=models.register(source),steps=3,lr=.01,rank=4,seed=7,rows=single()))
    small=merge.export(job,tmp_path/'a')
    exact=merge.export(job,tmp_path/'b','float32')
    kinds=lambda name:{t.dtype for t in load_file(tmp_path/name/'model.safetensors').values()}
    assert (small['precision'],kinds('a'))==('bfloat16',{torch.bfloat16})
    assert (exact['precision'],kinds('b'))==('float32',{torch.float32})
    assert exact['checks']['largest_logit_change']<=small['checks']['largest_logit_change'] and exact['bytes']>small['bytes']
    # Rounding that changes answers has to be said.
    assert bool(small['warnings'])==(small['checks']['same_as_adapter']<small['checks']['prompts'])


def test_refuses_and_leaves_nothing_behind(tmp_path,monkeypatch):
    job=small()
    taken=tmp_path/'taken'
    taken.mkdir()
    with pytest.raises(ValueError,match='already exists'):
        merge.export(job,taken)
    out=tmp_path/'out'
    weights=tmp_path/'runs'/job/'adapter'/'adapter_model.safetensors'
    original=weights.read_bytes()
    weights.write_bytes(original[:-1]+bytes([original[-1]^1]))
    with pytest.raises(ValueError,match='Missing or changed'):
        merge.export(job,out/'m')
    weights.write_bytes(original)
    class Dead:
        stdout,stderr,returncode='','',-9
    monkeypatch.setattr(merge.subprocess,'run',lambda *a,**k:Dead)
    with pytest.raises(ValueError,match='enough memory'):
        merge.export(job,out/'m')
    assert not list(out.iterdir())


def test_answers_are_compared_at_the_length_used_in_training(tmp_path,monkeypatch):
    job=small()
    saved=history.read(job)
    report=saved['report']
    budget=report['data']['budget']
    assert merge.held_out(job,report)[1]==budget
    # Older reports have no data section. GRPO used the reward's limit and supervised runs 12 tokens.
    old=dict(report,data=None)
    assert merge.held_out(job,old)[1]==12
    assert merge.held_out(job,dict(old,reward=dict(tokens=1)))[1]==1
    report['test_after']['predictions'][0]+='changed'
    monkeypatch.setattr(merge.history,'read',lambda key:saved)
    found=merge.export(job,tmp_path/'m')
    assert found['checks']['same_as_run']==9 and 'recorded in training' in found['warnings'][0]


def test_which_base_is_used(tmp_path,monkeypatch):
    """QLoRA runs keep only a 4-bit base, so the original has to be found or fetched."""
    from huggingface_hub.errors import LocalEntryNotFoundError
    imported=models.register(llama(tmp_path/'my-model'))
    entry=dict(kind='local',job='0'*32,method='qlora',model=imported,base={})
    assert merge.base_folder(entry)==tmp_path/'models'/imported
    hub=tmp_path/'hub'
    hub.mkdir()
    asked=[]
    def snapshot(repo,local_files_only,**options):
        asked.append((repo,options['revision'],options['token'],local_files_only))
        if local_files_only:
            raise LocalEntryNotFoundError('none')
        (hub/'model.safetensors').write_bytes(b'x')
        return str(hub)
    monkeypatch.setattr('huggingface_hub.snapshot_download',snapshot)
    qwen=dict(entry,model=models.QWEN)
    with pytest.raises(merge.NeedsDownload):
        merge.base_folder(qwen)
    assert merge.base_folder(qwen,download=True)==hub
    assert asked==[(models.QWEN_REPO,models.QWEN_REVISION,False,True),(models.QWEN_REPO,models.QWEN_REVISION,False,False)]
    with pytest.raises(ValueError,match='differ from those used'):
        merge.base_folder(dict(qwen,kind='kaggle',method='lora',base={'model.safetensors':'0'*64}),download=True)


def test_studio_and_imported_adapter(tmp_path,monkeypatch):
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    job=small()
    done=client.post(f'/api/adapters/{job}/merge',json={}).json()
    assert done['folder']==str(tmp_path/'merged'/f'demo-{job[:8]}') and done['checks']['same_as_adapter']==10
    again=client.post(f'/api/adapters/{job}/merge',json={})
    assert again.status_code==422 and 'already exists' in again.json()['detail']
    def absent(*a):
        raise merge.NeedsDownload('The base model x is not on this computer')
    monkeypatch.setattr(merge,'export',absent)
    assert 'needs_download' in client.post(f'/api/adapters/{job}/merge',json={}).json()
    # A failed merge must not block the next one.
    assert merge.BUSY.acquire(blocking=False)
    merge.BUSY.release()


def test_card_without_a_report():
    from gradienttensor import card
    text=card.brief(dict(model='demo',method='lora'),dict(precision='float32',warnings=['Check <it>'],
        checks=dict(prompts=3,same_as_adapter=2,same_as_run=0,recorded=0,largest_logit_change=.1)))
    assert '2 of 3 answers' in text and 'recorded in training' not in text and '<it>' not in text


def test_command(tmp_path,monkeypatch,capsys):
    from gradienttensor import commands
    monkeypatch.setenv('GT_HOME',str(tmp_path))
    job=small()
    capsys.readouterr()
    commands.main(['merge',job[:8],'-o',str(tmp_path/'m')])
    assert json.loads(capsys.readouterr().out)['checks']['same_as_run']==10
    def absent(*a):
        raise merge.NeedsDownload('The base model x is not on this computer')
    monkeypatch.setattr(merge,'export',absent)
    with pytest.raises(SystemExit):
        commands.main(['merge',job[:8],'-o',str(tmp_path/'n')])
    problem=json.loads(capsys.readouterr().out)['error']
    assert problem['code']=='needs_download' and '--download' in problem['fix']
