"""Public Hub metadata only. Model files are fetched by the training worker and published.py."""
import json
import re
from urllib.parse import urlencode
from urllib.request import urlopen

REPO = r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}'
PIN = rf'hf:{REPO}@[0-9a-f]{{40}}'


# Tags of model types this project can train, and of files it cannot use.
TYPES = {'gpt2','llama','qwen2','qwen3','mistral','gemma3_text','nemotron_h'}
PACKED = {'gguf','gptq','awq','bitsandbytes','4-bit','8-bit','compressed-tensors','mlx','exl2','onnx'}


def metadata(path):
    with urlopen('https://huggingface.co/api/models'+path, timeout=15) as response:
        raw=response.read(4_000_001)
    if len(raw)>4_000_000:
        raise ValueError('Hub metadata is too large. Narrow the search.')
    return json.loads(raw)


def search(query):
    query=query.strip()
    if not 2<=len(query)<=100:
        raise ValueError('Enter 2–100 characters')
    items=metadata('?'+urlencode(dict(search=query,filter='text-generation',sort='downloads',limit=20,full='true')))
    results=[]
    for item in items:
        repo=item.get('id','')
        if not re.fullmatch(REPO,repo) or item.get('private') or item.get('gated'):
            continue
        names={x['rfilename'] for x in item.get('siblings',[])}
        tags=item.get('tags',[])
        results.append(dict(repo=repo,downloads=item.get('downloads',0),
            license=next((t[8:] for t in tags if t.startswith('license:')),'unspecified'),
            reason=('Quantized or converted files' if PACKED&set(tags) else 'Unsupported model type' if not TYPES&set(tags)
                    else '' if {'config.json','tokenizer.json'}<=names and any(n.startswith('model') and n.endswith('.safetensors') for n in names)
                    else 'Missing required files')))
        results[-1]['candidate']=not results[-1]['reason']
    return results


def lookup(repo, revision=None):
    """An immutable public revision with its file sizes."""
    if not re.fullmatch(REPO,repo) or (revision and not re.fullmatch('[0-9a-f]{40}',revision)):
        raise ValueError('Use a public owner/model ID')
    info=metadata('/'+repo+('/revision/'+revision if revision else '')+'?blobs=true')
    sha=info.get('sha','')
    if info.get('gated'):
        raise ValueError('The owner asks for approval before downloads. Kaggle runs have no Hugging Face account, so choose a model without that step')
    if info.get('private') or not re.fullmatch('[a-f0-9]{40}',sha):
        raise ValueError('A public immutable revision is required')
    if revision and sha!=revision:
        raise ValueError('Revision mismatch')
    tags=info.get('tags',[])
    return dict(repo=repo,revision=sha,tags=tags,files={f['rfilename']:f.get('size') for f in info.get('siblings',[])},
        license=next((t[8:] for t in tags if t.startswith('license:')),'unspecified'))


def resolve(repo, revision=None):
    """What is known before anything is downloaded. `model` is empty until published.add() has checked other types than GPT-2."""
    info=lookup(repo,revision)
    files=info.pop('files')
    tags=info.pop('tags')
    if 'gpt2' not in tags:
        if not TYPES&set(tags):
            raise ValueError('Unsupported model type. Use a GPT-2, Llama-style, Qwen2, Qwen3, Mistral, hybrid Nemotron or text-only Gemma 3 model')
        weights=[n for n in files if re.fullmatch(r'model-[0-9]{5}-of-[0-9]{5}\.safetensors',n)]
        if 'model.safetensors' in files:
            weights=['model.safetensors']
        if not weights:
            raise ValueError('The repository has no safetensors weights')
        return dict(info,model=None,size=sum(files[n] or 0 for n in weights))
    required={'config.json':1_000_000,'tokenizer.json':20_000_000,'model.safetensors':600_000_000}
    for name,limit in required.items():
        if not 0<(files.get(name) or 0)<=limit:
            raise ValueError(f'Missing or oversized {name} (limit {limit:,} bytes)')
    return dict(info,model=f'hf:{info["repo"]}@{info["revision"]}',size=sum(files[k] for k in required))
