"""Model card for an exported adapter, generated only from the recorded run report.

Cards travel with shared adapters, so they never contain dataset examples or generated text.
"""
from .core import QWEN, QWEN3, chat, family, thinks
from .evaluation import cut_off, metric, summarize

NAMES={'demo':'Tiny GPT-2 (random fixture)','distilgpt2':'DistilGPT2','smollm2':'SmolLM2-135M',QWEN:'Qwen2.5-0.5B Instruct',QWEN3:'Qwen3-0.6B'}
LICENSES={'distilgpt2':'Apache-2.0','smollm2':'Apache-2.0',QWEN:'Apache-2.0',QWEN3:'Apache-2.0'}


def clean(value):
    """Reports can be imported from files: keep values on one line and inert in Markdown and YAML."""
    return ''.join(c for c in str(value) if c.isprintable() and c not in '`|<>[]"\\')[:200]


def score(s):
    return f'{s["correct"]}/{s["n"]} ({100*s["low"]:.0f}–{100*s["high"]:.0f}%)'


def merged_lines(info):
    """What a merged export is and how closely it was checked."""
    c=info['checks']
    out=[f'- Files: complete model. The LoRA adapter is merged into the base weights, stored as {clean(info["precision"])}. These are modified weights, not the published ones.',
         f'- Merge check: {c["same_as_adapter"]} of {c["prompts"]} answers identical to base plus adapter'
         +(f', {c["same_as_run"]} of {c["recorded"]} identical to those recorded in training' if c['recorded'] else '')+'.',
         '- Default decoding is greedy. Sampling settings published with the base were left out, because no score here used them.']
    return out+[f'- {clean(w)}' for w in info['warnings']]


def brief(manifest,info):
    """Card for a merged adapter that was imported without its run report."""
    source=manifest.get('source') or {}
    name=clean(NAMES.get(manifest['model']) or source.get('repo') or source.get('name') or manifest['model'])
    return '\n'.join(['---','library_name: transformers','tags:','- gradienttensor','---','',f'# {name} · merged {clean(manifest["method"])} adapter','',
        'Exported with GradientTensor from an imported adapter. Its training results are not available here.','',*merged_lines(info),
        '- Check the licence of the base model and of the adapter before sharing.',''])


def render(report,merged=None):
    model=report['model']
    source=report.get('source') or {}
    settings=report.get('settings') or {}
    summary=summarize(report)
    test=summary['test']
    rl=report.get('objective','sft')=='grpo'
    method='QLoRA' if report.get('method')=='qlora' else 'LoRA'
    name=clean(NAMES.get(model) or source.get('repo') or source.get('name') or model)
    repo=clean(source['repo']) if source.get('repo') else None
    revision=clean(source.get('revision') or source.get('sha') or '')
    license=clean(LICENSES.get(model) or source.get('license') or 'not recorded')
    out=['---','library_name: '+('transformers' if merged else 'peft')]
    if repo:
        out.append(f'base_model: "{repo}"')
    out+=['tags:','- gradienttensor','- '+('grpo' if rl else 'sft'),'- '+('merged' if merged else 'lora'),'---','',
        f'# {name} · {"GRPO" if rl else "supervised"} {method} {"model" if merged else "adapter"}','',
        'Trained with GradientTensor. This card was generated from the run report; nothing here was reviewed by a person.','',
        '## Model','',
        f'- Base: {name}'+(f' ({repo}'+(f' at {revision}' if revision else '')+')' if repo else ''),
        f'- Base licence: {license}. It applies to the base model; choose and state a licence for this {"model" if merged else "adapter"} before sharing it.',
        *(merged_lines(merged) if merged else ['- Files: LoRA adapter only. The base model is required.']),'','## Training','']
    if thinks(model):
        out.append('- Prompt format: trained and scored with thinking turned off. Use enable_thinking=False; the chat format turns thinking on by default.')
    counts=report.get('counts')
    if counts:
        out.append(f'- Data: {counts["train"]} training, {counts["validation"]} validation and {counts["test"]} test examples. '
                   'Source, consent and licence of the data are not recorded: add them before sharing.')
    if report.get('conversations'):
        out.append(f'- Conversations: {clean(report["conversations"])} examples have earlier messages. Training used every assistant reply; scores cover only the last one.')
    if report.get('split_hash'):
        out.append(f'- Split fingerprint: {clean(report["split_hash"])[:16]}')
    out.append(f'- Steps: {report["steps"]}'+''.join(f', {label} {clean(settings[k])}' for k,label in
        (('lr','learning rate'),('rank','rank'),('seed','seed')) if k in settings))
    lora=[f'{label} {clean(settings[k])}' for k,label in (('alpha','alpha'),('dropout','dropout')) if k in settings]
    if settings.get('targets'):
        lora.append('layers '+', '.join(clean(t) for t in settings['targets']))
    if settings.get('accumulation',1)!=1:
        lora.append(f'{clean(settings["accumulation"])} {"prompt groups" if rl else "examples"} per update')
    if settings.get('precision')=='fast':
        lora.append('base in 16-bit precision')
    if settings.get('batching'):
        lora.append('short examples batched')
    if lora:
        out.append('- LoRA: '+', '.join(lora))
    if rl and report.get('reward'):
        r=report['reward']
        out.append(f'- Reward: {clean(r["template"])}, correctness weight {clean(r["correctness"])}, format weight {clean(r["format"])}, '
                   f'{clean(r["group"])} responses per prompt, up to {clean(r["tokens"])} tokens')
    if report.get('parent_job'):
        out.append(f'- Continued from run {clean(report["parent_job"])[:12]} at step {clean(report.get("resumed_from"))}')
    out.append(f'- Hardware: {clean(report["hardware"])}, {report["seconds"]:.0f} s')
    if report.get('packages'):
        out.append('- Packages: '+', '.join(f'{clean(k)} {clean(v)}' for k,v in sorted(report['packages'].items())))
    out+=['','## Results','',f'{metric(report).capitalize()} with 95% ranges, on held-out examples not used for training.','',
        '| | Before | After |','|---|---:|---:|',
        f'| Test {metric(report)} | {score(test["before"])} | {score(test["after"])} |',
        f'| Validation loss | {report["before"]["loss"]:.4f} | {report["after"]["loss"]:.4f} |','']
    scored = (report.get('reward_scores') or {}).get('test')
    if scored:
        rows = ''.join(f'| {label} | {scored["before"][k]:.0%} | {scored["after"][k]:.0%} |\n' for k,label in
                       (('correctness','Correct by the reward'),('format','Well formed')))
        out[-1:-1] = rows.splitlines()
    cut = cut_off(report)
    if cut:
        out[-1:-1] = [f'| Test answers cut off at {report["data"]["budget"]} tokens | {cut[0]}/{test["before"]["n"]} | {cut[1]}/{test["after"]["n"]} |']
    if test['regressed'] is not None:
        out+=[f'Compared with the base model, {len(test["improved"])} test answers became correct and {len(test["regressed"])} became wrong.','']
    if summary['warnings']:
        out+=['**Check before relying on it:**','']+['- '+w for w in summary['warnings']]+['']
    out+=['## Intended use and limits','',
        '- Intended for experiments on prompts like the training data. Other uses are untested.',
        '- Test and training examples come from one dataset, so scores do not show wider ability.',
        '- Not evaluated for safety, bias or harmful output. Human review is needed before any use that affects people.',
        '- Reload check: '+('the saved adapter reproduced the trained model.' if report.get('reload_verified') else 'not verified.'),'']
    if merged or repo:
        separator="tokenizer.apply_chat_template([dict(role='user',content='YOUR PROMPT')],tokenize=False,add_generation_prompt=True"+(',enable_thinking=False)' if thinks(model) else ')') \
            if chat(model) else ("'YOUR PROMPT'" if rl else "'YOUR PROMPT'+'\\n'")
        pin=f",revision='{revision}'" if revision else ''
        load=[f"tokenizer=AutoTokenizer.from_pretrained('PATH_TO_THIS_FOLDER')","model=AutoModelForCausalLM.from_pretrained('PATH_TO_THIS_FOLDER')"] if merged else [
            f"tokenizer=AutoTokenizer.from_pretrained('{repo}'{pin})",
            f"base=AutoModelForCausalLM.from_pretrained('{repo}'{pin})",
            "model=PeftModel.from_pretrained(base,'PATH_TO_THIS_FOLDER')"]
        out+=['## Use','','```python',*([] if merged else ['from peft import PeftModel']),'from transformers import AutoModelForCausalLM, AutoTokenizer',
            *(['from gradienttensor import nemotron  # adds this model type to transformers'] if family(model)=='nemotronh' else []),'',*load,
            f'text={separator}',
            "inputs=tokenizer(text,return_tensors='pt',add_special_tokens=False)",
            'print(tokenizer.decode(model.generate(**inputs,max_new_tokens=32,do_sample=False,repetition_penalty=1.0)[0]))','```','']
    return '\n'.join(out)
