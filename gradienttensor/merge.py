"""Write a run as one ordinary model: its base weights with the LoRA adapter added in.

The studio and command line call export(), which checks files and starts this module as a separate process,
because only that process may load a training backend. Nothing appears at the target until the merged
model has been reloaded and compared with the adapter it came from.
"""
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Literal

from . import card, execution, history, local, play_service, store
from .core import Strict, digest, hosted, imported
from .models import PINS, fingerprint, render
from .playground import Item, verify

PRECISIONS = ('base','float32')
WEIGHTS = 'model.safetensors'
TOKENIZER = ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json',
             'merges.txt','chat_template.jinja','LICENSE')
NEUTRAL = ('What is the capital of France?','Count from one to five.','Write one short sentence about rain.')


BUSY = threading.Lock()


class NeedsDownload(ValueError):
    pass


def pinned(model):
    if model.startswith('hf:') and not hosted(model):
        return tuple(model[3:].split('@'))
    return PINS.get(model)


def base_folder(entry,download=False):
    """The original full-precision base on this computer. QLoRA runs store only a 4-bit copy, Kaggle runs none here."""
    from .checkpoints import file_hash
    model=entry['model']
    run=store.ROOT/'runs'/entry['job']/'base'
    if entry['kind']=='local' and entry['method']=='lora':
        verify(run,entry['base'])
        return run
    if imported(model):
        return local.verify(model)
    if hosted(model):
        from huggingface_hub.errors import LocalEntryNotFoundError
        from . import published
        try:
            return published.assemble(model,download)
        except (LocalEntryNotFoundError,FileNotFoundError):
            raise NeedsDownload(f'The base model {published.parts(model)[0]} is not on this computer') from None
    if pinned(model):
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        repo,revision=pinned(model)
        options=dict(revision=revision,token=False,allow_patterns=['config.json','generation_config.json',WEIGHTS,*TOKENIZER])
        try:
            found=Path(snapshot_download(repo,local_files_only=not download,**options))
        except LocalEntryNotFoundError:
            found=None
        if found is None or not (found/WEIGHTS).is_file():
            raise NeedsDownload(f'The base model {repo} is not on this computer')
        # LoRA runs of newer models keep the published weights, so their recorded hash must match.
        recorded=entry['base'].get(WEIGHTS)
        if entry['method']=='lora' and model.startswith('qwen') and file_hash(found/WEIGHTS)!=recorded:
            raise ValueError('The base weights on this computer differ from those used in the run')
        return found
    folder=store.ROOT/'models'/model
    if folder.is_dir() and digest(json.dumps(fingerprint(folder)).encode())==model:
        return folder
    raise ValueError('The base weights of this run are not on this computer')


def held_out(key,report):
    """A few test prompts with the answers recorded in training, or neutral prompts if there are none."""
    try:
        found=play_service.prompts(key)['items']
    except (ValueError,OSError):
        found=[]
    report=report or {}
    # Reports from before the data checks do not state the answer length used for scoring.
    budget=(report.get('data') or {}).get('budget') or (report.get('reward') or {}).get('tokens') or 12
    recorded=(report.get('test_after') or {}).get('predictions') or []
    count=5 if budget>64 else 10
    items=[dict(text=i['text'],history=i['history'],recorded=recorded[n] if n<len(recorded) else None) for n,i in enumerate(found[:count])]
    return items or [dict(text=t,history=[],recorded=None) for t in NEUTRAL],budget


def export(key,target,precision='base',download=False):
    """Merge a run or imported adapter into `target`, a folder that must not exist yet."""
    if precision not in PRECISIONS:
        raise ValueError('Choose base or float32 precision')
    target=Path(target).expanduser().absolute()
    if target.exists():
        raise ValueError(f'{target} already exists. Move or rename it, or choose another folder')
    entry=play_service.lookup(key)
    with store.connect() as db:
        store.recover_abandoned(db)
        if db.execute("SELECT 1 FROM jobs WHERE status IN ('running','preparing','cancelling')").fetchone():
            raise ValueError('Wait until local training finishes')
    missing={'torch','transformers','peft'}.intersection(execution.capabilities()['missing'])
    if missing:
        raise ValueError('Missing local packages: '+', '.join(sorted(missing)))
    saved=history.read(entry['job']) if entry['kind']!='imported' else None
    report=saved['report'] if saved else None
    base=base_folder(entry,download)
    size=sum((base/n).stat().st_size for n in local.weight_files(base))
    if local.brought(base):
        fits_memory(base)
    target.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(target.parent).free<size*(2 if precision=='float32' else 1)+500_000_000:
        raise ValueError(f'Not enough disk space in {target.parent}')
    items,budget=held_out(key,report)
    with tempfile.TemporaryDirectory(prefix='.merge-',dir=target.parent) as tmp:
        adapter=play_service._adapter_folder(entry,tmp)
        verify(adapter,entry['adapter'])
        stage=Path(tmp)/'merged'
        stage.mkdir()
        request=dict(base=str(base),adapter=str(adapter),target=str(stage),precision=precision,model=entry['model'],
                     objective=entry['objective'],items=items,tokens=budget)
        proc=subprocess.run([sys.executable,'-m','gradienttensor.merge'],input=json.dumps(request),capture_output=True,
                            text=True,timeout=3600,env=execution.environment(True,True))
        try:
            result=json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError,IndexError):
            # A negative code means the system ended the process, which is usually a lack of memory.
            detail='The computer may not have enough memory.' if proc.returncode<0 else (proc.stderr.strip().splitlines() or ['No details'])[-1][:300]
            raise ValueError('The merge process stopped. '+detail) from None
        if 'error' in result:
            raise ValueError(result['error'])
        notes=[]
        if result['same_as_adapter']<result['prompts']:
            notes.append(f'{result["prompts"]-result["same_as_adapter"]} of {result["prompts"]} checked answers differ from base plus adapter, because of rounding. '
                         +('' if precision=='float32' else 'Use float32 precision for a closer copy.'))
        elif result['same_as_run']<result['recorded'] and entry['method']!='qlora':
            notes.append(f'{result["recorded"]-result["same_as_run"]} of {result["recorded"]} answers differ from those recorded in training, '
                         'although base plus adapter gives the same answers here. Other hardware, package versions or batch sizes can cause this.')
        if entry['method']=='qlora':
            notes.append('The adapter was trained on a 4-bit base and merged into the full-precision one, so answers can differ from the run. Check it on your own prompts.')
        info=dict(precision=result['dtype'],checks={k:result[k] for k in ('prompts','same_as_adapter','same_as_run','recorded','largest_logit_change')},
                  warnings=[n.strip() for n in notes])
        text=card.render(report,merged=info) if report else card.brief(play_service.manifest(entry),info)
        (stage/'README.md').write_text(text,encoding='utf-8')
        (stage/'gradienttensor.json').write_text(json.dumps(dict(play_service.manifest(entry),merged=info,files=fingerprint(stage)),indent=1))
        stage.rename(target)
    return dict(folder=str(target),bytes=sum(p.stat().st_size for p in target.iterdir()),**info)


def fits_memory(base):
    """Merging computes in FP32. Refuse at once instead of slowing the computer down for an hour first."""
    import os
    need=local.shape(str(base))['params']*4.2
    have=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES') if hasattr(os,'sysconf') else need
    if local.large(base) and need>have:
        raise ValueError(f'Merging this model needs about {need/1e9:.0f} GB of memory, and this computer has {have/1e9:.0f} GB. Export the adapter instead, or merge on a larger machine')


class Choice(Strict):
    precision: Literal['base','float32'] = 'base'
    download: bool = False


def studio(key,choice):
    """Merge into the workspace, where the studio can always write."""
    entry=play_service.lookup(key)
    name=re.sub(r'[^A-Za-z0-9._-]+','-',entry.get('label') or entry['model'].split('@')[0].split('/')[-1])[:40].strip('.-') or 'model'
    folder=store.ROOT/'merged'/f'{name}-{key[:8]}{"-float32" if choice.precision=="float32" else ""}'
    if not BUSY.acquire(blocking=False):
        raise ValueError('Another model is being merged. Wait until it finishes')
    try:
        return export(key,folder,choice.precision,choice.download)
    except NeedsDownload as exc:
        return dict(needs_download=str(exc))
    finally:
        BUSY.release()


# Worker -----------------------------------------------------------------------------------------

def answers(model,tok,request):
    import torch
    out=[]
    limit=min(getattr(model.config,'max_position_embeddings',512),4096)
    for item in request['items']:
        text=render(tok,request['model'],request['objective'],item['text'],Item(text='x',history=item['history']).history)
        ids=torch.tensor([tok.encode(text,add_special_tokens=False)])
        with torch.no_grad():
            logits=model(ids).logits[0,-1].float()
            found=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,max_new_tokens=min(request['tokens'],max(1,limit-ids.shape[1])))
        out.append((tok.decode(found[0,ids.shape[1]:],skip_special_tokens=True),logits))
    return out


def loaded(path,model):
    """Compute in FP32 like training, whatever the stored precision."""
    import torch
    from transformers import AutoTokenizer, GenerationConfig, PreTrainedTokenizerFast
    from .models import GPT2_INPUTS, special_tokens
    path=Path(path)
    net=local.auto().from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,dtype=torch.float32)
    if net.config.model_type=='gpt2':
        try:
            names=special_tokens(path)
        except ValueError:
            names=dict(eos_token=PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json')).convert_ids_to_tokens(net.config.eos_token_id))
        tok=PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),model_input_names=GPT2_INPUTS,**names)
    else:
        tok=local.tokenizer(path) if net.config.model_type in local.FAMILIES else AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    published=net.generation_config
    # Published sampling defaults (Qwen: temperature 0.7, repetition penalty 1.1) would make the exported
    # model answer differently from every score in the studio. End tokens are kept.
    ends=published.eos_token_id if isinstance(published.eos_token_id,list) else [published.eos_token_id]
    ends=[e for e in ends if e is not None]
    if tok.eos_token_id not in ends:
        ends.append(tok.eos_token_id)
    net.generation_config=GenerationConfig(bos_token_id=published.bos_token_id,eos_token_id=ends if len(ends)>1 else ends[0],
        pad_token_id=published.pad_token_id if published.pad_token_id is not None else tok.eos_token_id)
    return net.eval(),tok


def stored_dtype(path):
    """Precision of the largest tensor in the base file."""
    import torch
    kinds={}
    for kind,shape in local.tensors(Path(path)).values():
        kinds[kind]=kinds.get(kind,0)+math.prod(shape)
    return {'BF16':torch.bfloat16,'F16':torch.float16}.get(max(kinds,key=kinds.get),torch.float32)


def merge(request):
    import gc
    import torch
    from peft import PeftModel

    base,adapter,target=(Path(request[k]) for k in ('base','adapter','target'))
    net,tok=loaded(base,request['model'])
    tuned=PeftModel.from_pretrained(net,adapter).eval()
    expected=answers(tuned,tok,request)
    merged=tuned.merge_and_unload(safe_merge=True)
    dtype=torch.float32 if request['precision']=='float32' else stored_dtype(base)
    merged.to(dtype)
    # Transformers writes this field from the weights. A stale value would change how others load the model.
    merged.config.dtype=dtype
    merged.name_or_path=merged.config._name_or_path=''
    merged.save_pretrained(target,safe_serialization=True,max_shard_size='50GB')
    for name in TOKENIZER:
        if (base/name).is_file():
            shutil.copyfile((base/name).resolve(),target/name)
    del net,tuned,merged
    gc.collect()
    fresh,tok=loaded(target,request['model'])
    found=answers(fresh,tok,request)
    recorded=[(i['recorded'],a) for i,(a,_) in zip(request['items'],found) if i['recorded'] is not None]
    return dict(dtype=str(dtype).removeprefix('torch.'),prompts=len(found),
        same_as_adapter=sum(a==b for (a,_),(b,_) in zip(expected,found)),
        recorded=len(recorded),same_as_run=sum(a==b for a,b in recorded),
        largest_logit_change=round(max((x-y).abs().max().item() for (_,x),(_,y) in zip(expected,found)),4))


if __name__=='__main__':
    # Libraries may print, so the result is always the last line.
    try:
        answer=merge(json.load(sys.stdin))
    except (ValueError,RuntimeError,ImportError,OSError,KeyError) as exc:
        answer=dict(error=str(exc)[:500])
    print('\n'+json.dumps(answer),flush=True)
