"""Public Hub metadata only. Model files are fetched by the training worker."""
import json
import re
from urllib.parse import urlencode
from urllib.request import urlopen

REPO = r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}'
PIN = rf'hf:{REPO}@[0-9a-f]{{40}}'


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
    items=metadata('?'+urlencode(dict(search=query,filter='gpt2',limit=12,full='true')))
    results=[]
    for item in items:
        repo=item.get('id','')
        if not re.fullmatch(REPO,repo) or item.get('private') or item.get('gated'):
            continue
        names={x['rfilename'] for x in item.get('siblings',[])}
        tags=item.get('tags',[])
        results.append(dict(repo=repo,downloads=item.get('downloads',0),
            license=next((t[8:] for t in tags if t.startswith('license:')),'unspecified'),
            candidate={'model.safetensors','config.json','tokenizer.json'}<=names))
    return results


def resolve(repo, revision=None):
    if not re.fullmatch(REPO,repo) or (revision and not re.fullmatch('[0-9a-f]{40}',revision)):
        raise ValueError('Use a public owner/model ID')
    info=metadata('/'+repo+('/revision/'+revision if revision else '')+'?blobs=true')
    sha=info.get('sha','')
    if info.get('private') or info.get('gated') or not re.fullmatch('[a-f0-9]{40}',sha):
        raise ValueError('A public immutable revision is required')
    if revision and sha!=revision:
        raise ValueError('Revision mismatch')
    if 'gpt2' not in info.get('tags',[]):
        raise ValueError('Only GPT-2 family snapshots are supported here')
    files={f['rfilename']:f.get('size') for f in info.get('siblings',[])}
    required={'config.json':1_000_000,'tokenizer.json':20_000_000,'model.safetensors':600_000_000}
    for name,limit in required.items():
        if not 0<(files.get(name) or 0)<=limit:
            raise ValueError(f'Missing or oversized {name} (limit {limit:,} bytes)')
    return dict(model=f'hf:{repo}@{sha}',repo=repo,revision=sha,
        license=next((t[8:] for t in info['tags'] if t.startswith('license:')),'unspecified'),
        size=sum(files[k] for k in required))
