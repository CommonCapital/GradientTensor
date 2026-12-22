"""Generate the private Kaggle smoke notebook from the studio source bundle."""
import json
from pathlib import Path
import package

folder=Path('.lab/grpo')
folder.mkdir(exist_ok=True,parents=True)
notebook=json.loads(Path('kaggle/GradientTensor.ipynb').read_text())
notebook['cells'][0]['source']=['# GradientTensor · GRPO counting smoke test']
for cell in notebook['cells']:
    cell['source']=[s.replace('else sentiment()','else counting()') for s in cell['source']]
(folder/'GradientTensor.ipynb').write_text(json.dumps(notebook))
metadata=json.loads(Path('kaggle/kernel-metadata.json').read_text())
metadata.update(id='nursan07/gradienttensor-grpo',title='GradientTensor GRPO',enable_gpu=True)
(folder/'kernel-metadata.json').write_text(json.dumps(metadata))
