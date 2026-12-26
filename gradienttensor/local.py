"""Import Llama-style, Qwen, Mistral and Gemma 3 models from a folder on this computer.

The studio reads configuration, tensor headers and the chat template without a training backend. Only
import_folder() needs torch and transformers. Nothing here runs code from the model folder.
"""
import json
import os
import shutil
import stat
import struct
import tempfile
from functools import lru_cache
from pathlib import Path

from . import store
from .core import chat, digest, imported

# model_type in config.json -> family in the model ID
FAMILIES = {'llama':'llama','qwen2':'qwen2','qwen3':'qwen3','mistral':'mistral','gemma3_text':'gemma3'}
# Gemma's tokenizer has this token although its text models have no input for it.
IMAGE = '<image_soft_token>'
REQUIRED = ('config.json','model.safetensors','tokenizer.json')
OPTIONAL = ('generation_config.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','LICENSE')
WEIGHTS = 5_000_000_000
TEXT_FILE = 40_000_000
# Llama 3 templates insert today's date unless one is given, which would make runs differ from day to day.
DATE = '26 Jul 2024'
# id -> dict(name, bos). Outside the model folders, because their hashes identify the contents only.
INFO = 'model-info.json'


def folder(model):
    return store.ROOT/'models'/model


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
        if not 2<=size<=50_000_000:
            raise ValueError('model.safetensors is damaged')
        try:
            data = json.loads(stream.read(size))
            return {k:(v['dtype'],tuple(v['shape'])) for k,v in data.items() if k!='__metadata__'}
        except (ValueError,KeyError,TypeError,AttributeError) as exc:
            raise ValueError('model.safetensors is damaged') from exc


def configuration(path):
    """Checked config.json. Limits keep a wrong or hostile file from allocating huge tensors."""
    c = json.loads((path/'config.json').read_text())
    if c.get('model_type') not in FAMILIES:
        raise ValueError(f'Unsupported model type: {str(c.get("model_type"))[:40]}. Use a GPT-2, Llama-style, Qwen2, Qwen3 or Mistral model, or a text-only Gemma 3 model (270M or 1B)')
    if c.get('auto_map') or c.get('quantization_config'):
        raise ValueError('Models with custom code or quantized weights are not supported')
    for key,limit in (('num_hidden_layers',80),('hidden_size',8192),('intermediate_size',65536),
                      ('num_attention_heads',128),('vocab_size',400_000),('max_position_embeddings',20_000_000)):
        if type(c.get(key)) is not int or not 1<=c[key]<=limit:
            raise ValueError(f'Unsupported {key} in config.json')
    return c


@lru_cache(maxsize=8)
def shape(path):
    """Sizes for the memory estimate."""
    path = Path(path)
    c = configuration(path)
    heads = c['num_attention_heads']
    head = c.get('head_dim') or c['hidden_size']//heads
    tensors = header(path/'model.safetensors')
    if c.get('tie_word_embeddings'):  # Some files store the shared output layer a second time.
        tensors.pop('lm_head.weight',None)
    def count(s):
        n = 1
        for d in s:
            n *= d
        return n
    return dict(params=sum(count(s) for _,s in tensors.values()),layers=c['num_hidden_layers'],width=c['hidden_size'],
                vocab=c['vocab_size'],mlp=c['intermediate_size'],q=heads*head,kv=(c.get('num_key_value_heads') or heads)*head,
                embeddings=2 if 'lm_head.weight' in tensors else 1)


def describe(model):
    """shape() of an imported model, or None if it is not on this computer."""
    path = folder(model)
    return shape(str(path)) if imported(model) and path.is_dir() else None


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
    fixed = dict(enable_thinking=False) if configuration(Path(path))['model_type']=='qwen3' else {}
    return env.from_string(template(Path(path))),dict(special_tokens(Path(path)),**fixed)


def chat_text(path, text, history=()):
    """models.render() for an imported chat model without its tokenizer, for counting tokens in the studio."""
    compiled,tokens = _compiled(str(path))
    return compiled.render(messages=conversation(family(path),text,history),add_generation_prompt=True,date_string=DATE,tools=None,documents=None,**tokens)


def family(path):
    """Read directly: configuration() refuses the 4-bit base that QLoRA runs save."""
    return FAMILIES[json.loads((Path(path)/'config.json').read_text())['model_type']]


def conversation(kind, text, history=()):
    """Messages for a chat template, whose last one is the question."""
    messages = [dict(role=t.role,content=t.content) for t in history]+[dict(role='user',content=text)]
    if kind=='mistral' and messages[0]['role']=='system':
        # Some Mistral formats refuse a system message and others move it to the last question, which would
        # change the text before every earlier reply. Its place in a single question is the same as here.
        first = messages.pop(0)
        messages[0]['content'] = first['content']+'\n\n'+messages[0]['content']
    return messages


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
    if imported(model) and chat(model) and prompt:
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
    config = AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    # Chosen before entering the meta device: importing model code inside it fails on some installations.
    architecture = dict(llama=LlamaForCausalLM,qwen2=Qwen2ForCausalLM,qwen3=Qwen3ForCausalLM,mistral=MistralForCausalLM,
                        gemma3_text=Gemma3ForCausalLM)[config.model_type]
    with torch.device('meta'):
        model = architecture(config)
    wanted = {k:tuple(v.shape) for k,v in model.state_dict().items()}
    found = {k:v for k,v in header(path/'model.safetensors').items() if not k.endswith('rotary_emb.inv_freq')}
    if config.tie_word_embeddings and 'lm_head.weight' not in found:
        wanted.pop('lm_head.weight',None)
    if {k:s for k,(_,s) in found.items()}!=wanted:
        raise ValueError('The weights do not match config.json. Merge adapters into the base model first')
    if not {d for d,_ in found.values()}<={'F16','BF16','F32'}:
        raise ValueError('Only 16-bit and 32-bit floating-point weights are supported')


def import_folder(source):
    """Copy, check and register. The ID holds the family, whether chat works, and a hash of every file."""
    from .models import fingerprint
    source = Path(source)
    files = {}
    for name in REQUIRED+OPTIONAL:
        path = regular(source,name)
        if path is None and name=='model.safetensors' and (source/'model.safetensors.index.json').exists():
            raise ValueError('Weights split into several files are not supported')
        if path is None and name in REQUIRED:
            raise ValueError(f'Missing file: {name}')
        if path is not None:
            if path.stat().st_size>(WEIGHTS if name=='model.safetensors' else TEXT_FILE):
                raise ValueError(f'{name} is too large')
            files[name] = path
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
            if name!='model.safetensors':
                shutil.copyfile(file,path/name)
                (path/name).chmod(stat.S_IRUSR|stat.S_IWUSR)
        config = configuration(path)
        if (path/'tokenizer_config.json').is_file() and json.loads((path/'tokenizer_config.json').read_text()).get('auto_map'):
            raise ValueError('Models with custom code are not supported')
        use_tokenizer_json(path)
        tok = tokenizer(path)
        if not tok.is_fast or tok.eos_token_id is None:
            raise ValueError('The tokenizer needs tokenizer.json and an end token')
        if not fits(tok,config['vocab_size']):
            raise ValueError('The tokenizer has more tokens than the model')
        talks = supports_chat(path,tok)
        shutil.copyfile(files['model.safetensors'],path/'model.safetensors')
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
