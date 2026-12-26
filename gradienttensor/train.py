import gc
import json
import os
import platform
import sys
from . import local, speed, devices, checkpoints, checks, evaluation, card
import time
from importlib.metadata import version

from .answers import Writer
from .core import QWENS, Spec, digest, family, hosted, outside
from .memory import estimate, tight
from .models import compute, is_large, smollm, qwen, local_decoder, place, saved, render, demo, fingerprint, load
from .store import ROOT, connect, event, finish, worker_lock


def encode(tok, row, limit, model='demo', objective='sft'):
    prompt = tok.encode(render(tok,model,objective,row.prompt,row.history), add_special_tokens=False)
    answer = local.reply(tok,model,prompt,row.completion) + [tok.eos_token_id]
    if outside(model) and local.IMAGE in row.completion:
        raise ValueError(f'Remove {local.IMAGE} from the answers. This model reads text only')
    if not prompt or len(prompt + answer) > limit:
        raise ValueError(f'Empty prompt tokens or example exceeds {limit} tokens')
    labels = [-100]*len(prompt)
    # Earlier assistant replies are training targets too. Each is located by rendering the conversation up to it.
    for i,turn in enumerate(row.history):
        if turn.role=='assistant':
            start = len(tok.encode(render(tok,model,objective,row.history[i-1].content,row.history[:i-1],final=False),add_special_tokens=False))
            reply = local.reply(tok,model,prompt[:start],turn.content) + [tok.eos_token_id]
            if prompt[start+len(reply)-1:start+len(reply)] != reply[-1:]:  # Some formats put a line break before the end token.
                reply = local.reply(tok,model,prompt[:start],turn.content+'\n') + [tok.eos_token_id]
            if prompt[start:start+len(reply)] != reply:
                raise ValueError('An earlier reply could not be located in the chat format')
            labels[start:start+len(reply)] = reply
    return prompt + answer, labels + answer, len(prompt)


def run(job):
    with worker_lock(ROOT/'runs'/job):
        run_locked(job)


def run_locked(job):
    db = connect()
    try:
        train(db, job)
        if db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0]=='running':
            from .history import Result, save
            report=json.loads((ROOT/'runs'/job/'report.json').read_text())
            events=[json.loads(r[0]) for r in db.execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))]
            save(Result(report=report,events=events))
        finish(db,job,'completed')
    except Exception as error:
        finish(db,job,'failed',str(error))
        raise


def train(db, job):
    if sys.platform=='linux':
        # Read when CUDA starts. Answers of changing length otherwise leave unusable gaps in GPU memory.
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    import torch
    from transformers import set_seed
    from peft import LoraConfig, get_peft_model, PeftModel

    start = time.monotonic()
    folder = ROOT/'runs'/job
    spec = Spec.model_validate_json((folder/'job.json').read_text())
    set_seed(spec.seed)
    device=devices.resolve(spec,os.getenv('GT_DEVICE','auto'),devices.available(torch))
    event(db,job,device=device)
    mps_samples=[]
    clock=speed.Clock(torch.cuda.synchronize if device=='cuda' else None)
    fast=spec.precision=='fast'
    def sample_memory():
        if device=='mps':
            mps_samples.append(torch.mps.current_allocated_memory())
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    quant = spec.method=='qlora'
    resumed=0
    parent=None
    if hosted(spec.model):
        from . import published
        published.ready(spec.model)
    if (folder/'resume.json').is_file():
        import shutil
        from pathlib import Path
        link=json.loads((folder/'resume.json').read_text())
        parent=Path(link['parent'])
        resumed=link['step']
        expected=checkpoints.verify(parent,resumed,spec)
        if expected['device']!=device:
            raise ValueError('Resume requires the original device type')
        if checkpoints.signature(parent,spec,device)!=expected:
            raise ValueError('Parent base, split or training packages changed')
        shutil.copytree(parent/'base',folder/'base',copy_function=place)
        if (parent/'source.json').exists():
            shutil.copyfile(parent/'source.json',folder/'source.json')
        base,tok=saved(folder,spec.model,quant)
    elif spec.model=='smollm2':
        base,tok = smollm(folder,quant)
    elif spec.model in QWENS:
        base,tok = qwen(folder,quant,name=spec.model)
    elif outside(spec.model):
        base,tok = local_decoder(folder,spec.model,quant)
    elif spec.model.startswith('hf:'):
        from .models import hub_model
        base,tok = hub_model(folder,spec.model)
    elif spec.model == 'demo':
        base, tok = demo()
    elif spec.model == 'distilgpt2':
        from .models import pretrained
        base, tok = pretrained(folder)
    else:
        path = ROOT/'models'/spec.model
        if digest(json.dumps(fingerprint(path)).encode()) != spec.model:
            raise ValueError('Model snapshot changed')
        base, tok = load(path)
    if not (folder/'base').exists():
        base.save_pretrained(folder/'base')
        tok.save_pretrained(folder/'base')
    splits = spec.split()
    (folder/'splits.json').write_text(json.dumps(
        {k:[r.model_dump() for r in rows] for k,rows in splits.items()}))
    limit = min(base.config.max_position_embeddings,512)
    data = {k:[encode(tok,r,limit,spec.model,spec.objective) for r in rows]
            for k,rows in splits.items()}
    if spec.reward and any(n+spec.reward.tokens>limit for rows in data.values() for _,_,n in rows):
        raise ValueError(f'Prompt plus rollout exceeds {limit} tokens')
    checked = checks.recorded(spec.rows,data,limit,spec.reward.tokens if spec.reward else None,
                              bool(spec.reward) and spec.reward.template=='answer-v1')
    gpt2 = base.config.model_type=='gpt2'
    lora = spec.lora()
    if fast:
        speed.halve(base)
    model = get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=spec.rank,
        lora_alpha=lora['alpha'],lora_dropout=lora['dropout'],target_modules=lora['targets'],
        fan_in_fan_out=gpt2))
    # The Mamba-2 layers of hybrid models store several times more per token than other layers.
    recompute = family(spec.model)=='nemotronh' and is_large(folder) and not spec.reward
    if recompute:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    if not quant:
        model.to(device)
    params = dict(model.named_parameters())
    initial = {k:p.detach().cpu().clone() for k,p in params.items()}
    trained = [p for p in params.values() if p.requires_grad]
    if fast:
        speed.protect(trained)
    optimizer = torch.optim.AdamW([p for p in params.values() if p.requires_grad],
                                  lr=spec.lr,weight_decay=0)
    def tensor(x):
        return torch.tensor([x],device=device)

    correct = evaluation.matcher(spec.reward)
    writer = Writer(device,tok.eos_token_id,checked['budget'],base.config.max_position_embeddings)

    def written(net, rows):
        found = writer(net,[ids[:n] for ids,_,n in rows])
        return [tok.decode(ids,skip_special_tokens=True) for ids,_ in found], sum(cut for _,cut in found)

    @torch.no_grad()
    def evaluate(net, split='validation', limit=None):
        with clock('scoring'):
            return scored_answers(net,split,limit)

    def scored_answers(net, split, count):
        net.eval()
        rows = data[split][:count]
        if spec.batching:
            losses = [0.]*len(rows)
            for batch in speed.batches([len(ids) for ids,_,_ in rows],limit):
                for i,loss in zip(batch,speed.losses(net,[rows[i] for i in batch],device).tolist()):
                    losses[i] = loss
        else:
            losses = [net(tensor(ids),labels=tensor(labels)).loss.item() for ids,labels,_ in rows]
        predictions, cut = written(net,rows)
        matches = sum(correct(p,row.completion) for p,row in zip(predictions,splits[split]))
        return dict(loss=sum(losses)/len(losses),predictions=predictions,cut=cut,correct=matches,
                    accuracy=matches/len(losses))

    with db:
        db.execute("UPDATE jobs SET status='running' WHERE id=? AND status='preparing'",(job,))
    sample_memory()
    before = evaluate(model)
    test_before = evaluate(model,"test")
    event(db,job,baseline=before['loss'])
    progress=[]
    scored=evaluation.progress_rows(checked['budget'])
    small=len(data['validation'])<=scored
    def track(step,score=None):
        # Greedy scoring uses no random numbers, so checks do not change training or exact resume.
        training=model.training
        score=score if score and small else evaluate(model,limit=scored)
        progress.append(dict(step=step,loss=score['loss'],accuracy=score['accuracy']))
        event(db,job,validation_step=step,validation_loss=score['loss'],validation_accuracy=score['accuracy'])
        model.train(training)
    if spec.objective=='grpo':
        from .grpo import optimize
        signature=checkpoints.signature(folder,spec,device)
        source=None
        if parent:
            if signature!=expected:
                raise ValueError('Resume fingerprint mismatch')
            source=checkpoints.location(parent,resumed)
            event(db,job,parent=parent.name,resumed_from=resumed)
        if device=='cuda':
            torch.cuda.empty_cache()
            plan = estimate(spec)
            recompute = bool(plan) and tight(plan['planned_bytes'],torch.cuda.get_device_properties(0).total_memory)
        if not optimize(model,tok,spec,splits['train'],folder,db,job,signature,source,track,recompute,clock):
            return
    else:
        signature=checkpoints.signature(folder,spec,device)
        if parent:
            if signature!=expected:
                raise ValueError('Resume fingerprint mismatch')
            checkpoints.restore(checkpoints.location(parent,resumed),resumed,model,optimizer,device)
            event(db,job,parent=parent.name,resumed_from=resumed)
            track(resumed)
        else:
            track(0,before)
        model.train()
        for step in range(resumed+1,spec.steps+1):
            if db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0]=='cancelling':
                if step-1>resumed and step-1 not in checkpoints.checkpoints(folder):
                    checkpoints.save(folder,step-1,model,optimizer,signature)
                return
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            window = [data['train'][i%len(data['train'])] for i in range((step-1)*spec.accumulation,step*spec.accumulation)]
            # One forward pass per example, or per group of examples that fit one context window together.
            for batch in speed.batches([len(ids) for ids,_,_ in window],limit) if spec.batching else [[i] for i in range(len(window))]:
                with clock('learning'):
                    if spec.batching:
                        loss = speed.losses(model,[window[i] for i in batch],device).sum()/spec.accumulation
                    else:
                        ids, labels, _ = window[batch[0]]
                        loss = model(tensor(ids),labels=tensor(labels)).loss/spec.accumulation
                    if not torch.isfinite(loss):
                        raise ArithmeticError('Nonfinite training loss')
                    (loss*speed.SCALE if fast else loss).backward()
                    total += loss.item()
                sample_memory()
            with clock('learning'):
                if fast:
                    speed.finite(trained)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            sample_memory()
            event(db,job,step=step,loss=total)
            if step%25==0 or step==spec.steps:
                with clock('saving'):
                    checkpoints.save(folder,step,model,optimizer,signature)
            if step%evaluation.PROGRESS_EVERY==0 and step<spec.steps:
                track(step)
    changed = [k for k,p in params.items() if not torch.equal(initial[k],p.detach().cpu())]
    if not changed and spec.reward:
        raise RuntimeError("No GRPO update. Inspect flat rewards and adjust the prompt, weights or rollout budget.")
    if not changed or any('lora_' not in k for k in changed):
        raise RuntimeError('Adapter update or base freeze check failed')
    after = evaluate(model)
    test_after = evaluate(model,"test")
    track(spec.steps,after)
    comparison={k:evaluation.compare(a['predictions'],b['predictions'],splits[k],spec.reward)
                for k,a,b in (('validation',before,after),('test',test_before,test_after))}
    export = folder/'adapter'
    model.save_pretrained(export)
    if outside(spec.model):
        # PEFT records where the base was loaded from: a private path on this machine.
        config = json.loads((export/'adapter_config.json').read_text())
        source = json.loads((folder/'source.json').read_text())
        config.update(base_model_name_or_path=source['name'],**({'revision':source['revision']} if 'revision' in source else {}))
        (export/'adapter_config.json').write_text(json.dumps(config,indent=2,sort_keys=True))
    tok.save_pretrained(export)
    train_peak = torch.cuda.max_memory_allocated() if device=='cuda' else None
    clock.switch('checking')
    large = is_large(folder)
    if large:
        # No room for two copies: keep the trained model's scores after each prompt, then make way for the saved one.
        with torch.no_grad():
            kept = [model(tensor(ids[:n])).logits[:,-1].cpu() for ids,_,n in data['validation']]
        del base,model,params,trained,optimizer
        gc.collect()
        if device=='cuda':
            torch.cuda.empty_cache()
    fresh, tokenizer = saved(folder,spec.model,quant)
    if fast:
        speed.halve(fresh)
    restored = PeftModel.from_pretrained(fresh,export)
    if not quant:
        restored.to(device)
    restored.eval()
    with torch.no_grad():
        for i,(ids,_,n) in enumerate(data['validation']):
            inputs = tensor(ids[:n])
            if large:
                torch.testing.assert_close(kept[i],restored(inputs).logits[:,-1].cpu(),atol=1e-4,rtol=1e-4)
                continue
            torch.testing.assert_close(model(inputs).logits,restored(inputs).logits,atol=1e-4,rtol=1e-4)
    size = writer.size
    expected_answers = after['predictions']
    reloaded = written(restored,data['validation'])[0]
    if writer.size != size and not large:  # Two models in memory left room only for smaller batches: compare like with like.
        expected_answers = written(model,data['validation'])[0]
    comparable = not large or writer.size == size
    if comparable and reloaded != expected_answers:
        raise RuntimeError('Export reload mismatch')
    sample_memory()
    report = dict(data=checked,comparison=comparison,progress=progress,counts={k:len(v) for k,v in splits.items()},
        parent_job=parent.name if parent else None,resumed_from=resumed,
        checkpoint_steps=checkpoints.checkpoints(folder),
        mps_sampled_bytes=max(mps_samples,default=None),split_hash=digest((folder/'splits.json').read_bytes()),
        settings=dict(spec.model_dump(exclude={'rows','reward'}),**lora),method=spec.method,memory=estimate(spec),train_peak_bytes=train_peak,
        reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None,
        quantization=dict(format='NF4',double_quant=True,compute=compute(spec.model),
                          bitsandbytes=version('bitsandbytes')) if quant else None,
        objective=spec.objective,reward=spec.reward.model_dump() if spec.reward else None,
        trainer=version('trl') if spec.reward else 'torch',model=spec.model,steps=spec.steps,job=job,
        source=json.loads((folder/'source.json').read_text()) if (folder/'source.json').exists() else None,
        test_before=test_before,test_after=test_after,before=before,after=after,changed=changed,device=device,
        hardware=torch.cuda.get_device_name() if device=='cuda' else ('Apple Metal · ' if device=='mps' else '')+platform.machine(),
        seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
        packages={k:version(k) for k in ['torch','transformers','peft']},
        base=fingerprint(folder/'base'),
        config_hash=digest((folder/'job.json').read_bytes()),reload_verified=True)
    report['stage_seconds'] = clock.report()
    if recompute:
        report['recomputed_activations'] = True
    if spec.reward:
        report['reward_scores'] = {k:evaluation.reward_scores(a['predictions'],b['predictions'],splits[k],spec.reward)
            for k,a,b in (('validation',before,after),('test',test_before,test_after))}
    conversations = sum(bool(r.history) for r in spec.rows)
    if conversations:
        report['conversations'] = conversations
    (export/'README.md').write_text(card.render(report),encoding='utf-8')
    report['adapter']=fingerprint(export)
    (folder/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    event(db,job,validation=after['loss'])


if __name__ == '__main__':
    import sys
    run(sys.argv[1])
