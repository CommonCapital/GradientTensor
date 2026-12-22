"""Package the QLoRA GPU fixture without loading weights locally."""
import json
from pathlib import Path
import package

folder=Path('.lab/quant')
folder.mkdir(exist_ok=True,parents=True)
notebook=json.loads(Path('kaggle/GradientTensor.ipynb').read_text())
notebook['cells'][0]['source']=['# GradientTensor · SmolLM2 QLoRA verification']
for cell in notebook['cells']:
    cell['source']=[line.replace('else sentiment()',"""else Spec.model_validate({
    **sentiment().model_dump(),'model':'smollm2','method':'qlora','steps':40})""")
                    if line.startswith('spec = ') else line for line in cell['source']]
(folder/'GradientTensor.ipynb').write_text(json.dumps(notebook))
metadata=json.loads(Path('kaggle/kernel-metadata.json').read_text())
metadata.update(id='nursan07/gradienttensor-qlora',title='GradientTensor QLoRA',enable_gpu=True)
(folder/'kernel-metadata.json').write_text(json.dumps(metadata))
