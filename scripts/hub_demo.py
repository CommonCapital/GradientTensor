"""Build a private worker test that resolves a public Hub revision on Kaggle."""
from pathlib import Path
import json
import package

folder=Path('.lab/hub')
folder.mkdir(exist_ok=True,parents=True)
nb=json.loads(Path('kaggle/GradientTensor.ipynb').read_text())
for cell in nb['cells']:
    cell['source']=[("""from gradienttensor.hub import search, resolve
hits = search('distilgpt2')
print(hits)
pin = resolve('distilbert/distilgpt2')
print(pin)
spec=Spec.model_validate({**sentiment().model_dump(),'steps':3,'model':pin['model']})
""" if line.startswith('spec = ') else line) for line in cell['source']]
(folder/'GradientTensor.ipynb').write_text(json.dumps(nb))
meta=json.loads(Path('kaggle/kernel-metadata.json').read_text())
meta.update(id='nursan07/gradienttensor-hub',title='GradientTensor Hub',enable_gpu=False)
(folder/'kernel-metadata.json').write_text(json.dumps(meta))
