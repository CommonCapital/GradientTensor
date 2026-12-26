"""Mistral and Gemma 3 differ from Llama in their chat rules, end token and vocabulary."""
import json

import pytest

from gradienttensor import card, checks, cli, history, local, memory, merge, models, playground, store, train
from gradienttensor.core import Pair, Spec, Turn, chat, layers
from gradienttensor.rewards import Reward
from test_chat import pairs
from test_local import run, single
from test_qwen import resume, same_adapter

# Published rules: a system message is refused, or moved to the last question. Replies end with the end token.
REFUSES = ("{% for m in messages %}{% if m.role == 'user' %}<|prompt|>{{ m.content }}{{ eos_token }}"
           "{% elif m.role == 'system' %}{{ raise_exception('System role not supported') }}{% else %}<|answer|>{{ m.content }}{{ eos_token }}{% endif %}"
           "{% if loop.last and add_generation_prompt %}<|answer|>{% endif %}{% endfor %}")
MOVES = ("{% if messages[0].role == 'system' %}{% set system = messages[0].content %}{% set messages = messages[1:] %}{% endif %}{{ bos_token }}"
         "{% for m in messages %}{% if m.role == 'user' %}<|prompt|>{% if loop.last and system is defined %}{{ system }}\n\n{% endif %}{{ m.content }}<|answer|>"
         "{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}")
# Gemma puts the system message into the first question, calls the assistant "model" and trims every message.
GEMMA = ("{{ bos_token }}{% if messages[0].role == 'system' %}{% set first = messages[0].content + '\n\n' %}{% set messages = messages[1:] %}{% else %}{% set first = '' %}{% endif %}"
         "{% for m in messages %}<start_of_turn>{{ 'model' if m.role == 'assistant' else m.role }}\n{{ first if loop.first else '' }}{{ m.content | trim }}<end_of_turn>\n{% endfor %}"
         "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)


def tokens(path, special, template, **names):
    from tokenizers import Tokenizer, decoders, models as tm, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    # Gemma's image token is the last one, after the text vocabulary.
    first=[s for s in special if s!=local.IMAGE]
    vocab=first+sorted(pre_tokenizers.ByteLevel.alphabet())+[s for s in special if s==local.IMAGE]
    tokenizer=Tokenizer(tm.BPE(vocab={s:i for i,s in enumerate(vocab)},merges=[]))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    tokenizer.add_special_tokens(special)
    bos=names['bos_token']
    tokenizer.post_processor=processors.TemplateProcessing(single=f'{bos} $A',special_tokens=[(bos,vocab.index(bos))])
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,model_input_names=['input_ids','attention_mask'],**names)
    if template:
        tok.chat_template=template
    tok.save_pretrained(path)
    return vocab


def mistral(path, template=REFUSES):
    import torch
    from transformers import MistralConfig, MistralForCausalLM
    vocab=tokens(path,['<s>','</s>','<|prompt|>','<|answer|>'],template,bos_token='<s>',eos_token='</s>')
    torch.manual_seed(1)
    MistralForCausalLM(MistralConfig(vocab_size=len(vocab),hidden_size=32,intermediate_size=48,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,max_position_embeddings=512,sliding_window=None,bos_token_id=0,eos_token_id=1)).save_pretrained(path)
    return path


def gemma(path, eos='<eos>', template=GEMMA):
    """As published: one token more than the model has inputs, and <eos> named as the end token."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    vocab=tokens(path,['<pad>','<eos>','<bos>','<start_of_turn>','<end_of_turn>',local.IMAGE],template,bos_token='<bos>',eos_token=eos,pad_token='<pad>')
    torch.manual_seed(1)
    model=Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=len(vocab)-1,hidden_size=32,intermediate_size=48,num_hidden_layers=3,num_attention_heads=4,
        num_key_value_heads=1,head_dim=12,max_position_embeddings=512,sliding_window=64,sliding_window_pattern=2,query_pre_attn_scalar=12,
        pad_token_id=0,eos_token_id=1,bos_token_id=2))
    model.to(torch.bfloat16).save_pretrained(path)
    (path/'generation_config.json').write_text(json.dumps(dict(do_sample=True,top_k=64,top_p=.95,cache_implementation='hybrid',eos_token_id=[1,4],bos_token_id=2,pad_token_id=0)))
    return path


MAKE=dict(refuses=lambda p:mistral(p),moves=lambda p:mistral(p,MOVES),gemma=gemma)


@pytest.mark.parametrize('kind,shown',[
    ('refuses','<|prompt|>Be brief.\n\nitem 0</s><|answer|>noted 0</s><|prompt|>next?</s><|answer|>'),
    ('moves','<s><|prompt|>Be brief.\n\nitem 0<|answer|>noted 0</s><|prompt|>next?<|answer|>'),
    ('gemma','<bos><start_of_turn>user\nBe brief.\n\nitem 0<end_of_turn>\n<start_of_turn>model\nnoted 0<end_of_turn>\n<start_of_turn>user\nnext?<end_of_turn>\n<start_of_turn>model\n')])
def test_conversations(tmp_path,kind,shown):
    model=models.register(MAKE[kind](tmp_path/kind))
    assert model.startswith('gemma3-chat-' if kind=='gemma' else 'mistral-chat-') and chat(model) and layers(model)[1]==('q_proj','v_proj')
    tok=local.tokenizer(local.folder(model))
    row=pairs()[0]
    assert models.render(tok,model,'sft',row.prompt,row.history)==local.chat_text(local.folder(model),row.prompt,row.history)==shown
    ids,labels,_=train.encode(tok,row,512,model)
    end=tok.eos_token
    assert tok.decode([i for i,l in zip(ids,labels) if l!=-100])==f'noted 0{end}1{end}'
    # Folding the system message must not change the caller's data.
    assert row.history[0].role=='system' and row.history[1].content=='item 0'


def test_single_question_keeps_the_published_mistral_format(tmp_path):
    from transformers import AutoTokenizer
    model=models.register(mistral(tmp_path/'m',MOVES))
    tok=AutoTokenizer.from_pretrained(tmp_path/'m')
    messages=[dict(role='system',content='Be brief.'),dict(role='user',content='hi')]
    assert models.render(tok,model,'sft','hi',[Turn(role='system',content='Be brief.')])==tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)


@pytest.mark.parametrize('kind',['refuses','gemma'])
def test_train_resume_playground_and_merge(tmp_path,kind):
    model=models.register(MAKE[kind](tmp_path/kind))
    spec=lambda steps:Spec(model=model,steps=steps,lr=.01,rank=4,seed=7,rows=pairs())
    root=tmp_path/'runs'
    control=run(spec(5))
    assert same_adapter(root,resume(root,run(spec(2)),2,5),control)
    report=history.read(control)['report']
    from safetensors.torch import load_file
    assert sum(w.numel() for w in load_file(root/control/'adapter'/'adapter_model.safetensors').values())*16==memory.estimate(spec(5))['adapter_bytes']
    shown=checks.run(checks.Check(rows=pairs(),model=model))['tokens']
    assert [shown[k] for k in ('longest','median')]==[report['data'][k] for k in ('longest','median')]
    result=playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=report['data']['budget'],
        items=[playground.Item(text=r.prompt,reference=r.completion,history=r.history) for r in spec(5).split()['test']]))
    assert [i['outputs'][control]['text'] for i in result['items']]==report['test_after']['predictions']
    found=merge.export(control,tmp_path/'merged')
    assert found['checks']['same_as_adapter']==found['checks']['prompts']
    ends=json.loads((tmp_path/'merged'/'generation_config.json').read_text())['eos_token_id']
    assert ends==([1,4] if kind=='gemma' else 1)


@pytest.mark.parametrize('kind',['refuses','gemma'])
def test_grpo(tmp_path,monkeypatch,kind):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,text:dict(correctness=0.,format=1.,total=(sum(map(ord,text))%7)/6))
    job=run(Spec(model=models.register(MAKE[kind](tmp_path/kind)),objective='grpo',steps=2,lr=.01,rank=4,rows=single(),reward=Reward(group=2,tokens=2,temperature=1.)))
    assert history.read(job)['report']['reload_verified']


def test_gemma_tokens(tmp_path):
    source=gemma(tmp_path/'g')
    model=models.register(source)
    tok=local.tokenizer(source)
    assert tok.eos_token=='<end_of_turn>' and len(tok)==json.loads((source/'config.json').read_text())['vocab_size']+1
    # Text that would select the missing input is refused instead of crashing the worker.
    with pytest.raises(ValueError,match='reads text only'):
        models.render(tok,model,'sft','look '+local.IMAGE)
    with pytest.raises(ValueError,match='reads text only'):
        train.encode(tok,Pair(prompt='a',completion=local.IMAGE),512,model)
    # Without a chat format, text continues until the document ends.
    assert local.tokenizer(gemma(tmp_path/'base',template=None)).eos_token=='<eos>'
    assert models.register(tmp_path/'base').startswith('gemma3-') and not chat(models.register(tmp_path/'base'))


def test_other_surplus_tokens_are_refused(tmp_path):
    source=gemma(tmp_path/'g')
    for name in ('tokenizer.json','tokenizer_config.json'):
        (source/name).write_text((source/name).read_text().replace(local.IMAGE,'<other>'))
    with pytest.raises(ValueError,match='more tokens'):
        models.register(source)


def test_image_models_are_refused(tmp_path):
    source=gemma(tmp_path/'g')
    config=json.loads((source/'config.json').read_text())
    (source/'config.json').write_text(json.dumps(dict(config,model_type='gemma3')))
    with pytest.raises(ValueError,match='text-only Gemma 3'):
        models.register(source)


def test_four_bit_base(tmp_path):
    """QLoRA cannot run here, but its saved base must stay readable and Gemma must not compute in FP16."""
    source=gemma(tmp_path/'g')
    config=json.loads((source/'config.json').read_text())
    (source/'config.json').write_text(json.dumps(dict(config,quantization_config=dict(load_in_4bit=True))))
    assert local.family(source)=='gemma3' and local.tokenizer(source).eos_token=='<end_of_turn>'
    assert models.compute('gemma3-chat-'+'a'*64)==models.compute('gemma3')=='float32'
    assert {models.compute(m) for m in ('smollm2','qwen2.5-0.5b','qwen3-0.6b','mistral','llama')}=={'float16'}


@pytest.mark.parametrize('kind',['refuses','gemma'])
def test_batched_answers(tmp_path,kind):
    """Padding must not reach an answer, including past Gemma's sliding window (64 here)."""
    import torch
    from gradienttensor.answers import Writer
    from test_answers import alone
    from transformers import AutoModelForCausalLM
    path=MAKE[kind](tmp_path/kind)
    net=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32).eval()
    net.generation_config=type(net.generation_config)(eos_token_id=1,pad_token_id=1)
    prompts=[torch.randint(6,200,(n,)).tolist() for n in (5,90,17,120,33,70,2)]
    assert Writer('cpu',1,12,512,size=4)(net,prompts)==[alone(net,p,1,12,512) for p in prompts]


def prefixed(path, value=True, prepend=True):
    """A model with the tokenizer settings of older Llama and Mistral models, without tokenizer.model."""
    from tokenizers import Tokenizer, decoders, models as tm, normalizers
    mistral(path)
    vocab=['<unk>','<s>','</s>','\u2581']+[f'<0x{i:02X}>' for i in range(256)]+[chr(i) for i in range(33,127)]
    tok=Tokenizer(tm.BPE(vocab={t:i for i,t in enumerate(vocab)},merges=[],unk_token='<unk>',fuse_unk=True,byte_fallback=True))
    tok.normalizer=normalizers.Sequence([normalizers.Prepend('\u2581')]*prepend+[normalizers.Replace(' ','\u2581')])
    tok.decoder=decoders.Sequence([decoders.Replace('\u2581',' '),decoders.ByteFallback(),decoders.Fuse(),decoders.Strip(' ',1,0)])
    tok.add_special_tokens(['<unk>','<s>','</s>'])
    tok.save(str(path/'tokenizer.json'))
    for name in ('special_tokens_map.json','chat_template.jinja'):
        (path/name).unlink(missing_ok=True)
    (path/'tokenizer_config.json').write_text(json.dumps(dict(tokenizer_class='LlamaTokenizer',add_bos_token=False,add_eos_token=False,
        add_prefix_space=value,legacy=True,unk_token='<unk>',bos_token='<s>',eos_token='</s>',pad_token='<unk>',chat_template=REFUSES)))
    import torch
    from transformers import MistralConfig, MistralForCausalLM
    MistralForCausalLM(MistralConfig(vocab_size=len(vocab),hidden_size=32,intermediate_size=48,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,max_position_embeddings=512,sliding_window=None,bos_token_id=1,eos_token_id=2)).to(torch.bfloat16).save_pretrained(path)
    return path


def test_prefix_space_setting(tmp_path):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    source=prefixed(tmp_path/'p')
    before=(source/'tokenizer_config.json').read_text()
    model=models.register(source)
    assert model.startswith('mistral-chat-') and (source/'tokenizer_config.json').read_text()==before
    published=Tokenizer.from_file(str(source/'tokenizer.json'))
    text=models.render(local.tokenizer(local.folder(model)),model,'sft','two words')
    assert local.tokenizer(local.folder(model))(text,add_special_tokens=False)['input_ids']==published.encode(text,add_special_tokens=False).ids
    # Replies are trained exactly as they stand in a whole conversation, without an extra space.
    tok=local.tokenizer(local.folder(model))
    row=pairs()[0]
    ids,labels,start=train.encode(tok,row,512,model)
    whole=models.render(tok,model,'sft',row.prompt,row.history)+row.completion+tok.eos_token
    assert ids==published.encode(whole,add_special_tokens=False).ids
    assert tok.convert_ids_to_tokens(ids[start:])==[*row.completion,'</s>']
    job=run(Spec(model=model,steps=2,lr=.01,rank=4,rows=pairs()))
    shown=checks.run(checks.Check(rows=pairs(),model=model))['tokens']
    assert [shown[k] for k in ('longest','median')]==[history.read(job)['report']['data'][k] for k in ('longest','median')]
    merge.export(job,tmp_path/'merged')
    assert AutoTokenizer.from_pretrained(tmp_path/'merged')(text,add_special_tokens=False)['input_ids']==published.encode(text,add_special_tokens=False).ids


def test_prefix_space_conflict_is_refused(tmp_path):
    with pytest.raises(ValueError,match='disagree'):
        models.register(prefixed(tmp_path/'p',value=False))
