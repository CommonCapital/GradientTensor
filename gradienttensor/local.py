"""Import Llama-style, Qwen, Mistral, Gemma 3 and hybrid Nemotron models from a folder on this computer.

The studio reads configuration, tensor headers and the chat template without a training backend. Only
import_folder() needs torch and transformers. Nothing here runs code from the model folder.
"""
import json
import os
import re
import shutil
import stat
import struct
import tempfile
from functools import lru_cache
from pathlib import Path

from . import store
from .core import chat, digest, hosted, outside

# model_type in config.json -> family in the model ID
FAMILIES = {'llama':'llama','qwen2':'qwen2','qwen3':'qwen3','mistral':'mistral','gemma3_text':'gemma3','nemotron_h':'nemotronh'}
# Gemma's tokenizer has this token although its text models have no input for it.
IMAGE = '<image_soft_token>'
SWITCH = '/no_think'
EMPTY = '<think></think>'
SINGLE = 'model.safetensors'
INDEX = 'model.safetensors.index.json'  # Says which of several weight files holds each tensor.
SHARD = re.compile(r'model-[0-9]{5}-of-[0-9]{5}\.safetensors')
HEADERS = 'weights.json'  # Tensor tables of weights that are not on this computer (published.py).
REQUIRED = ('config.json','tokenizer.json')
OPTIONAL = ('generation_config.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','LICENSE')
WEIGHTS = 20_000_000_000
TEXT_FILE = 40_000_000
HEADER = 50_000_000
# Above this many parameters, a GPU has no room for a second copy or for FP32 embeddings next to 4-bit layers.
LARGE = 2_500_000_000
# Llama 3 templates insert today's date unless one is given, which would make runs differ from day to day.
DATE = '26 Jul 2024'
# id -> dict(name, bos). Outside the model folders, because their hashes identify the contents only.
INFO = 'model-info.json'


def folder(model):
    if hosted(model):
        return store.ROOT/'hub'/model.split('@')[1].split('#')[0]
    return store.ROOT/'models'/model


def known():
    """Models the user brought that are still on this computer, by ID."""
    return {k:v for k,v in info().items() if outside(k) and folder(k).is_dir()}


def info():
    path = store.ROOT/INFO
    return json.loads(path.read_text()) if path.is_file() else {}


def remember(model, **values):
    part = store.ROOT/f'{INFO}.{os.getpid()}.part'
    part.write_text(json.dumps({**info(),model:values},indent=1))
    part.replace(store.ROOT/INFO)


def display_name(source):
    source = Path(source).resolve()
    name = source.name
    if source.parent.name=='snapshots' and source.parents[1].name.startswith('models--'):
        name = source.parents[1].name.removeprefix('models--').replace('--','/')
    return ''.join(c for c in name if c.isprintable())[:80] or 'Imported model'


def regular(source, name):
    """The file to copy, or None. Links are followed only inside a Hugging Face cache, which is built from them."""
    path = Path(source)/name
    if not path.is_symlink():
        return path if path.is_file() else None
    here = Path(source).resolve()
    target = path.resolve()
    if here.parent.name=='snapshots' and target.is_file() and target.is_relative_to(here.parents[2]):
        return target
    raise ValueError(f'{name} is a link. Copy the real files into one folder first')


def header(path):
    """Tensor names, types and shapes of a safetensors file, without reading the weights."""
    with path.open('rb') as stream:
        size = struct.unpack('<Q',stream.read(8).ljust(8,b'\0'))[0]
        if not 2<=size<=HEADER:
            raise ValueError(f'{path.name} is damaged')
        return table(stream.read(size),path.name)


def table(raw, name):
    try:
        return {k:(v['dtype'],tuple(v['shape'])) for k,v in json.loads(raw).items() if k!='__metadata__'}
    except (ValueError,KeyError,TypeError,AttributeError) as exc:
        raise ValueError(f'{name} is damaged') from exc


def shards(path):
    """Names of the weight files an index lists."""
    try:
        names = sorted(set(json.loads((path/INDEX).read_text())['weight_map'].values()))
    except (ValueError,KeyError,TypeError,AttributeError) as exc:
        raise ValueError(f'{INDEX} is damaged') from exc
    if not 1<=len(names)<=100 or not all(isinstance(n,str) and SHARD.fullmatch(n) for n in names):
        raise ValueError(f'Unexpected file names in {INDEX}')
    return names


def weight_files(path):
    """One file, or several with their index. Transformers prefers the single file too."""
    return [SINGLE] if (path/SINGLE).is_file() or not (path/INDEX).is_file() else shards(path)


def tensors(path):
    """header() of all weight files together."""
    if (path/HEADERS).is_file():
        tables = {f:{k:(d,tuple(s)) for k,(d,s) in t.items()} for f,t in json.loads((path/HEADERS).read_text()).items()}
    else:
        tables = {f:header(path/f) for f in weight_files(path)}
    if (path/INDEX).is_file() and SINGLE not in tables:
        listed = json.loads((path/INDEX).read_text())['weight_map']
        if listed!={k:f for f,t in tables.items() for k in t} or len(listed)!=sum(map(len,tables.values())):
            raise ValueError(f'{INDEX} does not match the weight files')
    return {k:v for t in tables.values() for k,v in t.items()}


def configuration(path):
    """Checked config.json. Limits keep a wrong or hostile file from allocating huge tensors."""
    c = json.loads((path/'config.json').read_text())
    if c.get('model_type') not in FAMILIES:
        raise ValueError(f'Unsupported model type: {str(c.get("model_type"))[:40]}. Use a GPT-2, Llama-style, Qwen2, Qwen3, Mistral or hybrid Nemotron model, or a text-only Gemma 3 model (270M or 1B)')
    hybrid = c['model_type']=='nemotron_h'
    # Nemotron repositories contain custom code, which nemotron.py replaces. It is never used.
    if (c.get('auto_map') and not hybrid) or c.get('quantization_config'):
        raise ValueError('Models with custom code or quantized weights are not supported')
    for key,limit in (('num_hidden_layers',80),('hidden_size',8192),('intermediate_size',65536),
                      ('num_attention_heads',128),('vocab_size',400_000),('max_position_embeddings',20_000_000)):
        if type(c.get(key)) is not int or not 1<=c[key]<=limit:
            raise ValueError(f'Unsupported {key} in config.json')
    if hybrid:
        check_hybrid(c)
    return c


def check_hybrid(c):
    """Only the variant nemotron.py computes. Anything else would load and give wrong answers."""
    pattern = c.get('hybrid_override_pattern')
    if isinstance(pattern,str) and 'E' in pattern:
        raise ValueError('Mixture-of-experts Nemotron models (30B and larger) are not supported. Use Nemotron 3 Nano 4B or Nemotron Nano 9B v2')
    if not isinstance(pattern,str) or not re.fullmatch(r'[M*-]{1,80}',pattern) or len(pattern)!=c['num_hidden_layers'] or not {'M','*'}<=set(pattern):
        raise ValueError('Unsupported hybrid_override_pattern in config.json')
    for key,limit in (('head_dim',1024),('num_key_value_heads',128),('ssm_state_size',1024),('mamba_num_heads',1024),('mamba_head_dim',1024),
                      ('n_groups',64),('conv_kernel',16)):
        if type(c.get(key)) is not int or not 1<=c[key]<=limit:
            raise ValueError(f'Unsupported {key} in config.json')
    expected = dict(mlp_hidden_act='relu2',mamba_hidden_act='silu',attention_bias=False,mlp_bias=False,use_bias=False,use_conv_bias=True,
                    mamba_proj_bias=False,tie_word_embeddings=False,sliding_window=None,residual_in_fp32=False)
    wrong = [k for k,v in expected.items() if c.get(k,v)!=v]
    if wrong or c['mamba_num_heads']%c['n_groups'] or c['num_attention_heads']%c['num_key_value_heads'] or c['conv_kernel']<2:
        raise ValueError(f'Unsupported {wrong[0] if wrong else "layer sizes"} in config.json')


def auto():
    """AutoModelForCausalLM, which also knows the models transformers does not have."""
    from transformers import AutoModelForCausalLM
    from . import nemotron  # noqa: F401 (registers its model)
    return AutoModelForCausalLM


@lru_cache(maxsize=8)
def shape(path):
    """Sizes for the memory estimate."""
    path = Path(path)
    c = configuration(path)
    heads = c['num_attention_heads']
    head = c.get('head_dim') or c['hidden_size']//heads
    found = tensors(path)
    if c.get('tie_word_embeddings'):  # Some files store the shared output layer a second time.
        found.pop('lm_head.weight',None)
    def count(s):
        n = 1
        for d in s:
            n *= d
        return n
    if c['model_type']=='nemotron_h':
        # Per rank and layer type, summed over the model: its layers differ. Activations are those of one Mamba-2
        # layer (measured in the 4B model: 820 KB per token), the largest kind, because training a large model recomputes the others.
        mamba,attention,mlp = (c['hybrid_override_pattern'].count(k) for k in 'M*-')
        width,q,kv = c['hidden_size'],heads*head,c['num_key_value_heads']*head
        inner,mixed = c['mamba_num_heads']*c['mamba_head_dim'],2*c['n_groups']*c['ssm_state_size']
        projected = 2*inner+mixed+c['mamba_num_heads']
        return dict(params=sum(count(s) for _,s in found.values()),layers=c['num_hidden_layers'],width=width,vocab=c['vocab_size'],embeddings=2,
                    lora=dict(q_proj=attention*(width+q),k_proj=attention*(width+kv),v_proj=attention*(width+kv),o_proj=attention*(width+q),
                              in_proj=mamba*(width+projected),out_proj=mamba*(width+inner),
                              up_proj=mlp*(width+c['intermediate_size']),down_proj=mlp*(width+c['intermediate_size'])),
                    activations=8*(projected+8*inner+4*mixed+3*64*c['mamba_num_heads']),
                    state=4*mamba*(c['ssm_state_size']*inner+(c['conv_kernel']-1)*(inner+mixed)),  # Of one answer, in FP32.
                    kinds=dict(mamba=mamba,attention=attention,mlp=mlp))
    return dict(params=sum(count(s) for _,s in found.values()),layers=c['num_hidden_layers'],width=c['hidden_size'],
                vocab=c['vocab_size'],mlp=c['intermediate_size'],q=heads*head,kv=(c.get('num_key_value_heads') or heads)*head,
                embeddings=2 if 'lm_head.weight' in found else 1)


def describe(model):
    """shape() of a model the user brought, or None if it is not on this computer."""
    return shape(str(folder(model))) if outside(model) and folder(model).is_dir() else None


def brought(path):
    return json.loads((path/'config.json').read_text()).get('model_type') in FAMILIES


def large(path):
    return shape(str(path))['params']>LARGE


def template(path):
    if (path/'chat_template.jinja').is_file():
        return (path/'chat_template.jinja').read_text()
    if not (path/'tokenizer_config.json').is_file():
        return None
    found = json.loads((path/'tokenizer_config.json').read_text()).get('chat_template')
    if isinstance(found,list):
        found = next((t['template'] for t in found if t.get('name')=='default'),None)
    return found


@lru_cache(maxsize=4)
def _compiled(path):
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from .models import special_tokens
    def stop(message):
        raise TemplateError(message)
    # The same environment transformers uses.
    env = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson'] = lambda x,indent=None:json.dumps(x,ensure_ascii=False,indent=indent)
    env.globals['raise_exception'] = stop
    # As in models.render(), which passes this only to families that can think.
    fixed = dict(enable_thinking=False) if configuration(Path(path))['model_type'] in ('qwen3','nemotron_h') else {}
    return env.from_string(template(Path(path))),dict(special_tokens(Path(path)),**fixed)


def chat_text(path, text, history=()):
    """models.render() for an imported chat model without its tokenizer, for counting tokens in the studio."""
    compiled,tokens = _compiled(str(path))
    return compiled.render(messages=conversation(family(path),text,history,template(Path(path))),add_generation_prompt=True,date_string=DATE,tools=None,documents=None,**tokens)


def family(path):
    """Read directly: configuration() refuses the 4-bit base that QLoRA runs save."""
    return FAMILIES[json.loads((Path(path)/'config.json').read_text())['model_type']]


def conversation(kind, text, history=(), template=None):
    """Messages for a chat template, whose last one is the question."""
    messages = [dict(role=t.role,content=t.content) for t in history]+[dict(role='user',content=text)]
    if kind=='mistral' and messages[0]['role']=='system':
        # Some Mistral formats refuse a system message and others move it to the last question, which would
        # change the text before every earlier reply. Its place in a single question is the same as here.
        first = messages.pop(0)
        messages[0]['content'] = first['content']+'\n\n'+messages[0]['content']
    if kind=='nemotronh' and SWITCH in (template or ''):
        # Nemotron Nano 9B v2 turns thinking off with a word in the system message, which its template removes.
        if messages[0]['role']!='system':
            messages.insert(0,dict(role='system',content=''))
        messages[0]['content'] = (messages[0]['content']+' '+SWITCH).strip()
    return messages


def earlier(template, shown):
    """The text before a reply that is not the last one. Nemotron Nano 9B v2 leaves its empty thinking block out there."""
    return shown.removesuffix(EMPTY) if SWITCH in (template or '') else shown


def tokenizer(path):
    """The model's own tokenizer, with the token that ends a reply as its end token."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    # Gemma replies end with <end_of_turn>, but some copies name <eos>, which only ends documents.
    if family(path)=='gemma3' and '<end_of_turn>' in (template(Path(path)) or '') and '<end_of_turn>' in tok.get_vocab():
        tok.eos_token = '<end_of_turn>'
    return tok


def use_tokenizer_json(path):
    """Llama tokenizers that set add_prefix_space are rebuilt from tokenizer.model, which is not imported.

    tokenizer.json states the same rule, so the setting is removed from the copy if the two agree.
    """
    file = path/'tokenizer_config.json'
    settings = json.loads(file.read_text()) if file.is_file() else {}
    if settings.get('tokenizer_class') not in ('LlamaTokenizer','LlamaTokenizerFast') or settings.get('add_prefix_space') is None:
        return
    from tokenizers import Tokenizer
    first = Tokenizer.from_file(str(path/'tokenizer.json')).encode('a',add_special_tokens=False).tokens[:1]
    if bool(first and first[0].startswith('\u2581'))!=bool(settings.pop('add_prefix_space')):
        raise ValueError('tokenizer.json and tokenizer_config.json disagree about add_prefix_space')
    file.write_text(json.dumps(settings,indent=2,ensure_ascii=False))


def continues(line, last, added):
    """Whether text after this prompt token must be encoded as a continuation.

    SentencePiece-style tokenizers put a space token before any text encoded alone, and after added tokens,
    but not in the middle of a text. `line` is an encoded line break: two tokens if a space is added.
    """
    return len(line)==2 and last not in added


def reply(tok, model, prompt, text):
    """Token IDs of a reply as they follow these prompt tokens in the chat format."""
    encode = lambda x:tok.encode(x,add_special_tokens=False)
    if outside(model) and chat(model) and prompt:
        line = encode('\n')
        if continues(line,prompt[-1],set(tok.get_added_vocab().values())):
            return encode('\n'+text)[len(line):]
    return encode(text)


def fits(tok, vocabulary):
    """Whether every token has an input in the model, apart from Gemma's unused image token."""
    return len(tok)<=vocabulary or (len(tok)==vocabulary+1 and tok.convert_ids_to_tokens(vocabulary)==IMAGE)


def leading_bos(tok):
    """The start token this tokenizer normally adds. Chat templates already contain it; plain prompts need it."""
    bos = tok.bos_token_id
    if bos is not None and tok.encode('a')[:1]==[bos] and tok.encode('a',add_special_tokens=False)[:1]!=[bos]:
        return tok.bos_token
    return ''


def supports_chat(path, tok):
    """Whether whole conversations can be trained on: replies must follow the prompt directly and end with EOS."""
    from .core import Pair, Turn
    from .models import render
    from .train import encode
    text = template(path)
    if not text or ('strftime_now' in text and 'date_string' not in text):
        return False
    model = family(path)+'-chat-'+'0'*64
    turns = [Turn(role='system',content='Be brief.'),Turn(role='user',content='First question?'),
             Turn(role='assistant',content='First answer.')]
    try:
        for history in (turns,turns[1:],[]):
            shown = render(tok,model,'sft','Second question?',history)
            if shown!=chat_text(path,'Second question?',history) or any(t.content not in shown for t in history):
                return False
            encode(tok,Pair(history=history,prompt='Second question?',completion='Second answer.'),100_000,model)
    except Exception:  # Templates are arbitrary programs and fail in many ways.
        return False
    return True


def check_weights(path):
    """Compare tensor names and shapes with the architecture, without loading the weights."""
    import torch
    from transformers import AutoConfig, Gemma3ForCausalLM, LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM
    auto()
    from .nemotron import NemotronHForCausalLM
    config = AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    # Chosen before entering the meta device: importing model code inside it fails on some installations.
    architecture = dict(llama=LlamaForCausalLM,qwen2=Qwen2ForCausalLM,qwen3=Qwen3ForCausalLM,mistral=MistralForCausalLM,
                        gemma3_text=Gemma3ForCausalLM,nemotron_h=NemotronHForCausalLM)[config.model_type]
    with torch.device('meta'):
        model = architecture(config)
    wanted = {k:tuple(v.shape) for k,v in model.state_dict().items()}
    found = {k:v for k,v in tensors(path).items() if not k.endswith('rotary_emb.inv_freq')}
    if config.tie_word_embeddings and 'lm_head.weight' not in found:
        wanted.pop('lm_head.weight',None)
    if {k:s for k,(_,s) in found.items()}!=wanted:
        raise ValueError('The weights do not match config.json. Merge adapters into the base model first')
    if not {d for d,_ in found.values()}<={'F16','BF16','F32'}:
        raise ValueError('Only 16-bit and 32-bit floating-point weights are supported')


def examine(path):
    """Checks that need no weights. Returns the tokenizer and whether conversations work."""
    config = configuration(path)
    if (path/'tokenizer_config.json').is_file() and json.loads((path/'tokenizer_config.json').read_text()).get('auto_map'):
        raise ValueError('Models with custom code are not supported')
    use_tokenizer_json(path)
    tok = tokenizer(path)
    if not tok.is_fast or tok.eos_token_id is None:
        raise ValueError('The tokenizer needs tokenizer.json and an end token')
    if not fits(tok,config['vocab_size']):
        raise ValueError('The tokenizer has more tokens than the model')
    return tok,supports_chat(path,tok)


def import_folder(source):
    """Copy, check and register. The ID holds the family, whether chat works, and a hash of every file."""
    from .models import fingerprint
    source = Path(source)
    files = {}
    several = regular(source,SINGLE) is None and regular(source,INDEX) is not None
    weights = shards(source) if several else [SINGLE]
    for name in REQUIRED+OPTIONAL+((INDEX,) if several else ())+tuple(weights):
        path = regular(source,name)
        if path is None and name not in OPTIONAL:
            raise ValueError(f'Missing file: {name}')
        if path is not None:
            if path.stat().st_size>(WEIGHTS if name in weights else TEXT_FILE):
                raise ValueError(f'{name} is too large')
            files[name] = path
    if sum(files[n].stat().st_size for n in weights)>WEIGHTS:
        raise ValueError(f'The weights are too large. The limit is {WEIGHTS/1e9:.0f} GB')
    models = store.ROOT/'models'
    models.mkdir(parents=True,exist_ok=True)
    size = sum(p.stat().st_size for p in files.values())
    if shutil.disk_usage(store.ROOT).free<size+1_000_000_000:
        raise ValueError(f'Not enough disk space. Importing needs {(size+1_000_000_000)/1e9:.1f} GB free')
    with tempfile.TemporaryDirectory(dir=store.ROOT) as tmp:
        path = Path(tmp)/'model'
        path.mkdir()
        # Small files first, so an unsuitable folder is refused before its weights are copied.
        for name,file in sorted(files.items(),key=lambda x:x[1].stat().st_size):
            if name not in weights:
                shutil.copyfile(file,path/name)
                (path/name).chmod(stat.S_IRUSR|stat.S_IWUSR)
        tok,talks = examine(path)
        for name in weights:
            shutil.copyfile(files[name],path/name)
        check_weights(path)
        key = family(path)+('-chat-' if talks else '-')+digest(json.dumps(fingerprint(path)).encode())
        if not (models/key).exists():
            path.rename(models/key)
    remember(key,name=display_name(source),bos='' if talks else leading_bos(tok))
    return key


def verify(model):
    """The folder of an imported model after checking that no file changed."""
    from .models import fingerprint
    path = folder(model)
    if not path.is_dir():
        raise ValueError('This model is not on this computer. Import it first')
    if digest(json.dumps(fingerprint(path)).encode())!=model[-64:] or family(path)!=model.split('-')[0]:
        raise ValueError('Model snapshot changed')
    return path


def token_texts(model, rows, objective):
    """Prompts as the worker will tokenize them."""
    if chat(model):
        return [chat_text(folder(model),r.prompt,r.history) for r in rows]
    start = info().get(model,{}).get('bos','')
    return [start+r.prompt+('' if objective=='grpo' else '\n') for r in rows]
