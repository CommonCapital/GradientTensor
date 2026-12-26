import base64
import json
from pathlib import Path

folder = Path('.lab/studio-ci')
folder.mkdir(parents=True,exist_ok=True)
paths = list(Path('apps/web').glob('*')) + list(Path('gradienttensor').glob('*.py')) + list(Path('tests').glob('*.py')) + [Path('kaggle/GradientTensor.ipynb'),Path('scripts/browser_check.py'),Path('docs/results.json'),Path('docs/qlora-results.json')]
files = {str(p): p.read_text() for p in paths if p.is_file() and p.suffix in {'.py','.ts','.tsx','.html','.json','.css','.ipynb'}}
images = {str(p): base64.b64encode(p.read_bytes()).decode() for p in Path('apps/web/shots').glob('*.webp')}
code = """from pathlib import Path
import base64,subprocess,sys,os
os.environ.update(USE_TF='0',OMP_NUM_THREADS='2')
files = """ + repr(files) + """
images = """ + repr(images) + """
for name,source in files.items():
    path = Path(name)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(source)
for name,data in images.items():
    path = Path(name)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_bytes(base64.b64decode(data))
subprocess.run([sys.executable,'-m','pip','install','-q','nodejs-wheel>=22','fastapi>=0.115','pydantic>=2.9,<3','httpx<0.29','pytest','playwright','uvicorn','transformers==4.57.6','peft==0.18.1'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q','tests'],check=True)
subprocess.run(['npm','ci','--no-audit','--no-fund'],cwd='apps/web',check=True)
subprocess.run(['npm','run','build'],cwd='apps/web',check=True)
import shutil
shutil.make_archive('studio','zip','apps/web/dist')
shutil.rmtree('apps/web/node_modules')
subprocess.run(['npm','install','--no-audit','--no-fund','@sparticuz/chromium'],check=True)
try:
    subprocess.run([sys.executable,'scripts/browser_check.py'],check=True)
finally:
    shutil.rmtree('node_modules')
"""
(folder/'check.py').write_text(code)
(folder/'kernel-metadata.json').write_text(json.dumps(dict(id='nursan07/gradienttensor-studio-checks',
    title='GradientTensor Studio Checks',code_file='check.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=False,enable_internet=True)))
