"""Models with several weight files, public models used without downloading them here, and large models."""
import base64
import io
import json
import re
import shutil

import pytest
from fastapi.testclient import TestClient

from gradienttensor import checks, cli, commands, execution, history, hub, local, memory, merge, models, playground, published, speed, store, train
from gradienttensor.core import Spec, chat, decoder, family, thinks
from gradienttensor.rewards import Reward
from test_chat import pairs
from test_local import LLAMA3, isolate, llama, run, single  # noqa: F401 (isolate is a fixture)
from test_qwen import resume, same_adapter

SHA = 'a'*40
NAME = 'some-org/tiny-chat-7B'


def split(source, path, size='12KB'):
    """The same model with its weights in several files."""
    from transformers import AutoModelForCausalLM
    shutil.copytree(source,path)
    (path/'model.safetensors').unlink()
    AutoModelForCausalLM.from_pretrained(source).save_pretrained(path,max_shard_size=size)
    assert len(local.shards(path))>2 and not (path/'model.safetensors').exists()
    return path


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Serves a folder as a public repository and records what was read."""
    folder = split(llama(tmp_path/'source',LLAMA3),tmp_path/'site')
    info = dict(sha=SHA,tags=['llama','license:apache-2.0'])
    seen = dict(folder=folder,info=info,bytes={},downloads=0)

    def metadata(path):
        assert path.startswith('/'+NAME)
        return dict(info,siblings=[dict(rfilename=p.name,size=p.stat().st_size) for p in folder.iterdir()])

    def urlopen(request, timeout):
        assert request.full_url.startswith(f'https://huggingface.co/{NAME}/resolve/{SHA}/')
        name = request.full_url.rsplit('/',1)[1]
        raw = (folder/name).read_bytes()
        part = request.get_header('Range')
        if part:
            raw = raw[:int(re.fullmatch(r'bytes=0-(\d+)',part)[1])+1]
        seen['bytes'][name] = part
        return io.BytesIO(raw)

    def snapshot_download(repo, revision, token, local_files_only, allow_patterns):
        assert (repo,revision,token)==(NAME,SHA,False) and all(local.SHARD.fullmatch(p) for p in allow_patterns)
        seen['downloads'] += 1
        return str(folder)

    monkeypatch.setattr(hub,'metadata',metadata)
    monkeypatch.setattr(published,'urlopen',urlopen)
    monkeypatch.setattr('huggingface_hub.snapshot_download',snapshot_download)
    monkeypatch.delenv('HF_HUB_OFFLINE',raising=False)
    return seen


def test_split_weights_train_like_one_file(tmp_path):
    whole = models.register(llama(tmp_path/'whole',LLAMA3))
    parts = models.register(split(tmp_path/'whole',tmp_path/'parts'))
    assert parts!=whole and local.describe(parts)==local.describe(whole)
    spec = lambda model:Spec(model=model,steps=3,lr=.01,rows=pairs())
    jobs = [run(spec(m)) for m in (whole,parts)]
    assert same_adapter(tmp_path/'runs',*jobs)
    base = tmp_path/'runs'/jobs[1]/'base'
    assert set(local.shards(base))<={p.name for p in base.iterdir()}
    out = merge.export(jobs[1],tmp_path/'merged')
    assert out['checks']['same_as_adapter']==out['checks']['prompts'] and (tmp_path/'merged'/'model.safetensors').is_file()


def test_damaged_parts(tmp_path):
    good = split(llama(tmp_path/'good'),tmp_path/'parts')
    index = json.loads((good/local.INDEX).read_text())
    first = local.shards(good)[0]
    def changed(name, **weights):
        path = tmp_path/name
        shutil.copytree(good,path)
        (path/local.INDEX).write_text(json.dumps(dict(index,weight_map={**index['weight_map'],**weights})))
        return path
    key = next(k for k,v in index['weight_map'].items() if v!=first)
    missing = tmp_path/'missing'
    shutil.copytree(good,missing)
    (missing/first).unlink()
    for path,message in ((missing,'Missing file: '+first),(changed('moved',**{key:first}),'does not match'),
                         (changed('extra',other=first),'does not match'),(changed('outside',**{key:'../x.safetensors'}),'Unexpected file names')):
        with pytest.raises(ValueError,match=re.escape(message)):
            models.register(path)
    assert not local.known()


def test_public_model_without_its_weights(tmp_path, site):
    found = published.add(NAME)
    model = found['id']
    assert model==f'hf:{NAME}@{SHA}#llama-chat' and found['license']=='apache-2.0'
    here = local.folder(model)
    assert not list(here.glob('*.safetensors')) and site['downloads']==0
    assert all((r is not None)==name.endswith('.safetensors') for name,r in site['bytes'].items())
    assert found['weight_bytes']==sum(p.stat().st_size for p in site['folder'].glob('*.safetensors'))
    # Everything the studio shows before training agrees with the same model on disk.
    disk = models.register(site['folder'])
    spec = lambda m,**k:Spec(model=m,steps=3,lr=.01,rows=pairs(),**k)
    assert memory.estimate(spec(model))==memory.estimate(spec(disk))
    assert checks.run(checks.Check(rows=pairs(),model=model))['tokens']==checks.run(checks.Check(rows=pairs(),model=disk))['tokens']
    assert [m['id'] for m in commands.models(None)['models']][-2:]==[model,disk]
    # Training downloads the weights and gives the same adapter.
    jobs = [run(spec(m)) for m in (model,disk)]
    assert site['downloads']==1 and same_adapter(tmp_path/'runs',*jobs)
    report = history.read(jobs[0])['report']
    assert report['source']==dict(name=NAME,repo=NAME,revision=SHA,license='apache-2.0',family='llama',chat=True)
    config = json.loads((tmp_path/'runs'/jobs[0]/'adapter'/'adapter_config.json').read_text())
    assert (config['base_model_name_or_path'],config['revision'])==(NAME,SHA)
    card = (tmp_path/'runs'/jobs[0]/'adapter'/'README.md').read_text()
    assert f'base_model: "{NAME}"' in card and 'Base licence: apache-2.0' in card and 'apply_chat_template' in card


@pytest.mark.skipif(not execution.TEMPLATE.is_file(),reason='the notebook does not contain itself')
def test_its_notebook_needs_no_attached_files():
    model = f'hf:{NAME}@{SHA}#llama-chat'
    source = next(''.join(c['source']) for c in execution.notebook(Spec(model=model,rows=pairs()))['cells'] if 'job = submit(spec)\n' in c['source'])
    assert model in base64.b64decode(re.search(r'spec = Spec.model_validate_json\(base64.b64decode\("([^"]+)',source)[1]).decode()


def test_a_fresh_machine_repeats_the_checks(tmp_path, site, monkeypatch):
    model = f'hf:{NAME}@{SHA}#llama-chat'
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    with pytest.raises(ValueError,match='has not been added'):
        published.ready(model)
    monkeypatch.delenv('HF_HUB_OFFLINE')
    with pytest.raises(ValueError,match='does not match its ID'):
        published.ready(model.removesuffix('-chat'))
    shutil.rmtree(tmp_path/'hub')
    assert published.ready(model).is_dir()
    # Weights that differ from the checked headers are refused.
    llama(tmp_path/'other',hidden_size=16)
    shutil.copyfile(tmp_path/'other'/'model.safetensors',site['folder']/local.shards(site['folder'])[0])
    with pytest.raises(ValueError,match='differs from the published file'):
        published.assemble(model)


def test_refused_repositories(tmp_path, site):
    config = site['folder']/'config.json'
    text = config.read_text()
    def refused(message):
        with pytest.raises(ValueError,match=message):
            published.add(NAME)
    site['info']['gated'] = 'manual'
    refused('asks for approval')
    site['info']['gated'] = False
    for change,message in (({'quantization_config':{'bits':4}},'quantized'),({'model_type':'mamba'},'Unsupported'),({'num_hidden_layers':3},'do not match')):
        config.write_text(json.dumps({**json.loads(text),**change}))
        refused(message)
    config.write_text(text)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(local,'WEIGHTS',1000)
        refused('The limit is')
    (site['folder']/local.shards(site['folder'])[0]).unlink()
    refused('does not have')
    (site['folder']/local.INDEX).unlink()
    refused('no safetensors weights')
    assert not local.known() and not list((tmp_path/'hub').iterdir())


@pytest.mark.parametrize('objective',['sft','grpo'])
def test_large_models_are_reloaded_alone(tmp_path, monkeypatch, objective):
    model = models.register(split(llama(tmp_path/'whole'),tmp_path/'parts'))
    extra = dict(objective='grpo',reward=Reward(group=2,tokens=2,temperature=1.)) if objective=='grpo' else {}
    if extra:
        pytest.importorskip('trl')
        from gradienttensor import grpo
        monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))
    spec = lambda steps:Spec(model=model,steps=steps,lr=.01,rows=single(),**extra)
    usual = run(spec(4))
    small = memory.estimate(spec(4))
    monkeypatch.setattr(local,'LARGE',1000)
    job = run(spec(4))
    root = tmp_path/'runs'
    assert same_adapter(root,usual,job) and same_adapter(root,resume(root,run(spec(2)),2,4),job)
    report = history.read(job)['report']
    assert report['source']['large'] and report['reload_verified'] and 'large' not in history.read(usual)['report']['source']
    assert report['test_after']==history.read(usual)['report']['test_after']
    plan = memory.estimate(spec(4))
    assert plan['copies']==1 and 'copies' not in small and small['planned_bytes']-(plan['planned_bytes']-plan['margin_bytes'])==plan['base_bytes']


def test_a_wrong_reload_is_still_noticed(tmp_path, monkeypatch):
    model = models.register(llama(tmp_path/'whole'))
    monkeypatch.setattr(local,'LARGE',1000)
    original = train.saved
    def damaged(*args):
        net,tok = original(*args)
        net.get_output_embeddings().weight.data.mul_(1.5)
        return net,tok
    monkeypatch.setattr(train,'saved',damaged)
    with pytest.raises(AssertionError):
        run(Spec(model=model,steps=2,rows=single()))


@pytest.mark.parametrize('tied',[False,True])
def test_slim_embeddings_change_only_rounding(tmp_path, tied):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    path = llama(tmp_path/'model',tie=tied)
    ids = torch.randint(3,200,(2,20))
    plain = AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32)
    slim = speed.slim(AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32))
    kinds = {n:p.dtype for n,p in slim.named_parameters()}
    assert {n for n,d in kinds.items() if d==torch.float16}=={'model.embed_tokens.weight'}|(set() if tied else {'lm_head.weight'})
    assert not any(p.requires_grad for p in slim.parameters())
    out = slim(ids).logits
    assert out.dtype==torch.float32
    torch.testing.assert_close(out,plain(ids).logits,atol=2e-3,rtol=2e-3)
    grads = []
    for net in (plain,slim):
        torch.manual_seed(0)
        tuned = get_peft_model(net,LoraConfig(task_type='CAUSAL_LM',r=2,target_modules=['q_proj','v_proj']))
        tuned(ids,labels=ids).loss.backward()
        grads.append([p.grad for p in tuned.parameters() if p.requires_grad])
        assert all(p.dtype==torch.float32 for p in tuned.parameters() if p.requires_grad)
        assert net.generate(ids,max_new_tokens=2,do_sample=False).shape==(2,22)
    for a,b in zip(*grads,strict=True):
        torch.testing.assert_close(a,b,atol=2e-3,rtol=5e-2)


def test_memory_of_a_7b_model(monkeypatch):
    # Qwen2.5-7B: 7.6 billion parameters, 28 layers.
    monkeypatch.setattr(local,'describe',lambda m:dict(params=7615616512,layers=28,width=3584,vocab=152064,mlp=18944,q=3584,kv=512,embeddings=2))
    spec = lambda **k:Spec(model=f'hf:Qwen/Qwen2.5-7B-Instruct@{SHA}#qwen2-chat',rows=single(),**k)
    # A full run on a T4 used 10.18 GB.
    assert 10.18e9<memory.estimate(spec(method='qlora'))['planned_bytes']<memory.T4_BYTES
    memory.refuse(spec(method='qlora'))
    with pytest.raises(ValueError,match='30 GB.*qlora'):
        memory.refuse(spec())
    with pytest.raises(ValueError,match='smaller model'):
        memory.refuse(spec(objective='grpo',reward=Reward(group=2,tokens=2)))
    seen = commands.examine(spec(),dict(duplicates=0,skipped=0,problems=[]))
    assert any('needs 30 GB' in w for w in seen['warnings'])
    assert 'copies' not in seen['memory_mib']


def test_ids():
    chats = f'hf:org/a-chat-b@{SHA}#qwen3-chat'
    plain = f'hf:org/a-chat-b@{SHA}#mistral'
    assert (chat(chats),chat(plain),thinks(chats),family(plain),decoder(plain))==(True,False,True,'mistral',True)
    assert not decoder(f'hf:org/gpt2@{SHA}')
    Spec(model=chats,rows=pairs(),method='qlora')
    Spec(model=plain,rows=single(),objective='grpo',reward=Reward(group=2,tokens=2))
    for bad in (plain+'-x',plain.replace('mistral','mamba'),f'hf:org/a@{SHA[:-1]}#llama',f'hf:../a@{SHA}#llama'):
        with pytest.raises(ValueError):
            Spec(model=bad,rows=single())


def test_search_and_routes(tmp_path, monkeypatch):
    files = [dict(rfilename=n) for n in ('config.json','tokenizer.json','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors')]
    monkeypatch.setattr(hub,'metadata',lambda path:[dict(id='o/'+n,tags=t,siblings=files if n!='bare' else []) for n,t in
        (('good',['qwen2']),('packed',['llama','gguf']),('other',['mamba']),('bare',['llama']))])
    assert {r['repo'][2:]:r['reason'] for r in hub.search('some')}==dict(good='',packed='Quantized or converted files',
        other='Unsupported model type',bare='Missing required files')
    info = dict(sha=SHA,tags=['qwen2'],siblings=[dict(f,size=5) for f in files])
    monkeypatch.setattr(hub,'metadata',lambda path:info)
    assert hub.resolve('o/good')=={'repo':'o/good','revision':SHA,'license':'unspecified','model':None,'size':10}
    client = TestClient(cli.application('test'),headers={'Authorization':'Bearer test'})
    monkeypatch.setattr(published,'request',lambda repo,revision=None:dict(id=f'hf:{repo}@{revision}#qwen2-chat'))
    assert client.post('/api/hub',json=dict(repo='o/good',revision=SHA)).json()['id'].endswith('#qwen2-chat')
    assert client.post('/api/hub',json=dict(repo='../x')).status_code==422


def test_merge_refuses_what_cannot_fit(tmp_path, monkeypatch):
    path = llama(tmp_path/'model')
    merge.fits_memory(path)
    monkeypatch.setattr(local,'LARGE',1000)
    monkeypatch.setattr('os.sysconf',lambda name:1)
    with pytest.raises(ValueError,match='needs about'):
        merge.fits_memory(path)
