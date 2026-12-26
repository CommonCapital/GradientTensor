import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import local
from .core import QWEN, QWEN3, QWENS, chat, digest, family, hosted, outside, thinks
from .store import ROOT


def fingerprint(path):
    def sha256(p):
        with p.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    return {p.name: sha256(p) for p in sorted(path.iterdir()) if p.is_file()}


QWEN_REPO = 'Qwen/Qwen2.5-0.5B-Instruct'
QWEN_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
PINS = {'distilgpt2':('distilbert/distilgpt2','2290a62682d06624634c1f46a6ad5be0f47f38aa'),
        'smollm2':('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2'),
        QWEN:(QWEN_REPO,QWEN_REVISION),
        QWEN3:('Qwen/Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca')}
# What the pinned chat template puts around one user message. The studio counts tokens with it because it
# may run without transformers; training always applies the template itself.
QWEN_CHAT = ('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n'
             '<|im_start|>user\n','<|im_end|>\n<|im_start|>assistant\n')


# With thinking turned off, Qwen3's template puts an empty block before the answer, but not before earlier replies.
NO_THINKING = '<think>\n\n</think>\n\n'


def qwen_text(text, history=(), model=QWEN):
    """render() for the built-in Qwen models without their tokenizer, for counting tokens in the studio."""
    before,after=QWEN_CHAT
    if thinks(model):  # Qwen3 has no default system message.
        return ''.join(f'<|im_start|>{t.role}\n{t.content}<|im_end|>\n' for t in history)+'<|im_start|>user\n'+text+after+NO_THINKING
    if not history:
        return before+text+after
    if history[0].role=='system':
        out=''
    else:
        out=before.removesuffix('<|im_start|>user\n')
    return out+''.join(f'<|im_start|>{t.role}\n{t.content}<|im_end|>\n' for t in history)+'<|im_start|>user\n'+text+after


SPECIAL=('bos_token','eos_token','unk_token','pad_token')
# GPT-2 has no segment embeddings: token_type_ids are looked up in the word embedding table and added
# to every position. The generic tokenizer class returns them by default, GPT2TokenizerFast does not.
GPT2_INPUTS=['input_ids','attention_mask']


def special_tokens(path):
    """Special tokens declared by a saved tokenizer.

    transformers<5 writes special_tokens_map.json; 5.x keeps them in tokenizer_config.json. All declared
    tokens are restored, not only EOS: dropping BOS made trainers rewrite the model's generation config,
    so a run resumed from a saved base diverged from the original.
    """
    for name in ('special_tokens_map.json','tokenizer_config.json'):
        if (path/name).is_file():
            data=json.loads((path/name).read_text())
            found={k:(v if isinstance(v,str) else v['content']) for k,v in data.items()
                   if k in SPECIAL and v and (isinstance(v,str) or isinstance(v,dict) and v.get('content'))}
            if found.get('eos_token'):
                return found
    raise ValueError('Tokenizer files define no EOS token')


def load(path):
    from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),model_input_names=GPT2_INPUTS,
                                  **special_tokens(path))
    model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
    if len(tok) > model.config.vocab_size:
        raise ValueError('Tokenizer exceeds embedding size')
    return model, tok


def register(source):
    """Import a model folder and return its ID. The architecture decides which checks apply."""
    config = local.regular(source,'config.json')
    if config is None or config.stat().st_size>1_000_000:
        raise ValueError('Choose a folder with config.json, tokenizer.json and model.safetensors')
    if json.loads(config.read_text()).get('model_type')!='gpt2':
        return local.import_folder(source)
    return register_gpt2(source)


def register_gpt2(source):
    folder = ROOT/'models'
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        optional = ('special_tokens_map.json','tokenizer_config.json')
        for name in ('config.json','model.safetensors','tokenizer.json')+optional:
            src = Path(source)/name
            if name in optional and not src.exists():
                continue
            if not src.is_file() or src.is_symlink() or src.stat().st_size > 600_000_000:
                raise ValueError(f'Missing, linked or oversized file: {name}')
            shutil.copyfile(src,path/name)
        if json.loads((path/'config.json').read_text())['model_type'] != 'gpt2':
            raise ValueError('Expected a GPT-2 model')
        load(path)
        key = digest(json.dumps(fingerprint(path)).encode())
        if not (folder/key).exists():
            path.rename(folder/key)
        return key


def demo():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE(vocab={s:i for i,s in enumerate(['<end>']+alphabet)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer,eos_token='<end>',model_input_names=GPT2_INPUTS)
    config = GPT2Config(vocab_size=len(tok), n_positions=128, n_layer=2, n_head=4,
                        n_embd=64, eos_token_id=0, bos_token_id=0, pad_token_id=0)
    return GPT2LMHeadModel(config), tok


def pretrained(folder):
    from huggingface_hub import snapshot_download
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    repo,revision = PINS['distilgpt2']
    path = snapshot_download(repo,revision=revision,allow_patterns=[
        'config.json','model.safetensors','tokenizer.json','vocab.json','merges.txt'])
    (folder/'source.json').write_text(json.dumps(dict(repo=repo,revision=revision)))
    return (GPT2LMHeadModel.from_pretrained(path,local_files_only=True,use_safetensors=True),
            GPT2TokenizerFast.from_pretrained(path,local_files_only=True))


def smollm(folder, quantized, reload=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training

    repo,revision = PINS['smollm2']
    path = folder/'base' if reload else repo
    source = dict(local_files_only=True) if reload else dict(revision=revision)
    options = {}
    if quantized:
        if not torch.cuda.is_available():
            raise ValueError('QLoRA requires CUDA. Select a Kaggle GPU accelerator.')
        options['device_map'] = {'':0}
        if not reload:
            options['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(path,**source,**options,
        use_safetensors=True,trust_remote_code=False,dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(path,**source,trust_remote_code=False)
    if quantized:
        if not getattr(base,'is_loaded_in_4bit',False):
            raise RuntimeError('Expected a 4-bit model')
        base = prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    if not reload:
        (folder/'source.json').write_text(json.dumps(dict(repo=repo,revision=revision)))
    return base,tok


QWEN_FILES = ['config.json','generation_config.json','model.safetensors','tokenizer.json',
              'tokenizer_config.json','vocab.json','merges.txt','LICENSE']


def qwen_snapshot(model=QWEN):
    from huggingface_hub import snapshot_download
    repo,revision=PINS[model]
    return Path(snapshot_download(repo,revision=revision,token=False,allow_patterns=QWEN_FILES))


def qwen(folder, quantized, reload=False, name=QWEN):
    """Pinned Qwen2.5-0.5B-Instruct or Qwen3-0.6B."""
    repo,revision=PINS[name]
    locate=qwen_snapshot if name==QWEN else lambda:qwen_snapshot(name)
    model,tok=decoder(folder,quantized,reload,locate,QWEN_FILES,dict(repo=repo,revision=revision))
    if not tok.chat_template:
        raise ValueError('Missing chat template')
    # Exported adapters name the public base, not a folder on this machine.
    model.name_or_path=model.config._name_or_path=repo
    return model,tok


def local_decoder(folder, model, quantized, reload=False):
    """A model the user brought. Its name replaces the local path in exported adapters."""
    known=local.info().get(model,{})
    source=dict(name=known.get('name','Imported model'),family=family(model),chat=chat(model))
    if hosted(model):
        from . import published
        repo,revision=published.parts(model)
        source=dict(source,name=repo,repo=repo,revision=revision,license=known.get('license','unspecified'))
        return decoder(folder,quantized,reload,lambda:published.assemble(model),local.REQUIRED+local.OPTIONAL,source)
    return decoder(folder,quantized,reload,lambda:local.verify(model),local.REQUIRED+local.OPTIONAL,source)


def is_large(folder):
    """Whether a run's model was too large for a second copy in memory. Recorded, because the original may be gone."""
    file=folder/'source.json'
    return file.is_file() and bool(json.loads(file.read_text()).get('large'))


def place(source, target):
    """Imported and published weights never change, so runs share one copy on disk where possible."""
    try:
        os.link(source,target)
    except OSError:
        shutil.copyfile(source,target)


def compute(name):
    """Precision of 4-bit layers while they compute. Activations of Gemma 3, and the squares in
    hybrid Nemotron models, can exceed the FP16 range."""
    return 'float32' if family(name) in ('gemma3','nemotronh') else 'float16'


def decoder(folder, quantized, reload, locate, files, source):
    """Load a model for training from the folder locate() returns, or from a run directory.

    LoRA runs keep the original files unchanged in <run>/base (BF16, half the size of an FP32 copy)
    and always load from there, so fresh, resumed and reloaded models take the same path.
    QLoRA runs store the quantized base instead, as for SmolLM2.
    """
    import torch
    from transformers import BitsAndBytesConfig, GenerationConfig
    AutoModelForCausalLM=local.auto()

    base=folder/'base'
    path=base
    options={}
    if quantized:
        if not torch.cuda.is_available():
            raise ValueError('QLoRA requires CUDA. Select a Kaggle GPU accelerator.')
        options['device_map']={'':0}
    if not reload:
        path=Path(locate())
        if local.large(path):
            source=dict(source,large=True)
        (folder/'source.json').write_text(json.dumps(source))
        if quantized:
            options['quantization_config']=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=getattr(torch,compute(local.family(path))),bnb_4bit_use_double_quant=True)
        else:
            base.mkdir()
            for name in dict.fromkeys([*files,*local.weight_files(path),local.INDEX]):
                if (path/name).is_file():
                    place((path/name).resolve(),base/name)
            path=base
    large=is_large(folder)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,**options,
        use_safetensors=True,trust_remote_code=False,dtype=torch.float16 if quantized and large else torch.float32)
    tok=local.tokenizer(path)
    if not local.fits(tok,model.config.vocab_size) or tok.eos_token_id is None:
        raise ValueError('Incompatible tokenizer')
    # The published defaults (repetition penalty 1.1, top-k 20, temperature 0.7) would silently apply to
    # greedy evaluation and GRPO rollouts. Callers set every decoding option themselves.
    model.generation_config=GenerationConfig(bos_token_id=model.config.bos_token_id,
        eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id)
    if quantized:
        from peft import prepare_model_for_kbit_training
        if not getattr(model,'is_loaded_in_4bit',False):
            raise RuntimeError('Expected a 4-bit model')
        if large:
            from .speed import slim
            model=slim(model)
        else:
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    return model,tok


def saved(folder, model, quantized=False):
    """Load the frozen base stored inside a run directory."""
    if model in QWENS:
        return qwen(folder,quantized,reload=True,name=model)
    if model=='smollm2':
        return smollm(folder,quantized,reload=True)
    if outside(model):
        return local_decoder(folder,model,quantized,reload=True)
    return load(folder/'base')


def render(tok, model, objective, text, history=(), final=True):
    """Exact text the model sees before its answer. Training, evaluation and the playground share it.

    final=False gives the text before a reply that is not the last one, which can differ (see NO_THINKING).
    """
    if family(model)=='gemma3' and any(local.IMAGE in t for t in [text]+[h.content for h in history]):
        raise ValueError(f'Remove {local.IMAGE} from the text. This model reads text only')
    if chat(model):
        messages=local.conversation(family(model),text,history,tok.chat_template)
        options=dict(date_string=local.DATE) if outside(model) else {}
        if thinks(model) and (final or family(model)=='nemotronh'):
            options['enable_thinking']=False
        shown=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**options)
        return shown if final else local.earlier(tok.chat_template,shown)
    if history:
        raise ValueError('Conversations need a chat model')
    if outside(model):
        text=local.leading_bos(tok)+text
    return text if objective=='grpo' else text+'\n'


def hub_model(folder, pin):
    from huggingface_hub import snapshot_download
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from .hub import resolve

    repo,sha=pin[3:].split('@')
    offline=os.getenv('HF_HUB_OFFLINE')=='1'
    info=dict(repo=repo,revision=sha) if offline else resolve(repo,sha)
    path=Path(snapshot_download(repo,revision=sha,token=False,local_files_only=offline,
        allow_patterns=['config.json','tokenizer.json','model.safetensors']))
    config=GPT2Config.from_pretrained(path,local_files_only=True)
    raw=json.loads((path/'config.json').read_text())
    if (raw.get('model_type')!='gpt2' or raw.get('auto_map') or raw.get('quantization_config')
        or not 1<=config.n_layer<=12 or not 1<=config.n_embd<=768
        or not 1<=config.n_head<=16 or not 1<=config.n_positions<=2048
        or not 1<=config.vocab_size<=65536 or (config.n_inner or 0)>4096):
        raise ValueError('Unsupported GPT-2 architecture or size')
    tok=PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),model_input_names=GPT2_INPUTS)
    eos=tok.convert_ids_to_tokens(config.eos_token_id) if isinstance(config.eos_token_id,int) else None
    if not eos or len(tok)>config.vocab_size:
        raise ValueError('Incompatible tokenizer or missing EOS')
    tok.eos_token=eos
    model,details=GPT2LMHeadModel.from_pretrained(path,config=config,local_files_only=True,
        use_safetensors=True,output_loading_info=True)
    if details['missing_keys'] or details['unexpected_keys']:
        raise ValueError('Snapshot weights do not match GPT2LMHeadModel')
    (folder/'source.json').write_text(json.dumps(info))
    return model,tok
