"""Bundle only tracked-by-design source files. No credentials or run data."""
import json
from pathlib import Path

cells = []


def cell(source, kind='code'):
    item = dict(cell_type=kind, metadata={},source=source.splitlines(True))
    if kind=='code':
        item.update(outputs=[],execution_count=None)
    cells.append(item)


cell("""# GradientTensor · SFT smoke test
Run in a private Kaggle notebook with Internet enabled for dependency installation.
The default job trains DistilGPT2 on synthetic sentiment labels.
The final archive contains the job dataset, base, adapter, checkpoints and results.""",'markdown')
cell('%pip install -q "transformers==4.57.6" "peft==0.18.1" "trl==0.24.0" "bitsandbytes==0.49.2" "fastapi>=0.115" "pydantic>=2.9,<3" "httpx<0.29" pytest')
files = {str(p):p.read_text() for d in ('gradienttensor','tests') for p in sorted(Path(d).glob('*.py'))}
cell("""from pathlib import Path
import os, sys, subprocess, json, shutil
os.chdir('/kaggle/working')
os.environ['GT_HOME']='/kaggle/working/lab'
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['OMP_NUM_THREADS']='2'
os.environ['USE_TF']='0'
files = """ + repr(files) + """
for name, source in files.items():
    path = Path(name)
    path.parent.mkdir(exist_ok=True)
    path.write_text(source)
""")
cell("subprocess.run([sys.executable,'-m','pytest','-q','tests'],check=True)")
cell("""from gradienttensor.core import sentiment, Spec, counting, BUILTIN
from gradienttensor.cli import submit
# Optional: replace None with the path to your own job.json on Kaggle.
job_file = None
spec = Spec.model_validate_json(Path(job_file).read_text()) if job_file else sentiment()
os.environ.setdefault('HF_HOME','/tmp/huggingface')  # Weights stay off the output disk.
if not spec.model.startswith('hf:') and spec.model not in BUILTIN:
    from gradienttensor.models import register
    model_directory = None  # Set to your attached model directory.
    if not model_directory or register(model_directory) != spec.model:
        raise ValueError('Attach the matching model folder and set model_directory')
job = submit(spec)
worker = subprocess.run([sys.executable,'-m','gradienttensor.train',job])
folder = Path(os.environ['GT_HOME'])/'runs'/job
failed = worker.returncode!=0
if failed:
    # Finish the notebook normally: Kaggle only attaches outputs of successful notebook versions,
    # and a recovery notebook needs this run's sealed checkpoints as an attached input.
    Path('failure.json').write_text(json.dumps(dict(job=job,returncode=worker.returncode)))
    print('Training worker failed with exit code',worker.returncode,'- sealed checkpoints remain in the output for recovery.')
else:
    report = json.loads((folder/'report.json').read_text())
    print(json.dumps(report, indent=2))
""")
cell("""from gradienttensor.store import connect
import matplotlib.pyplot as plt
events = [json.loads(row[0]) for row in connect().execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))]
(folder/'events.json').write_text(json.dumps(events))
if not failed:
    if report.get('objective')=='grpo':
        groups = [e for e in events if 'flat' in e]
        print('Flat groups', sum(e['flat'] for e in groups), 'of',len(groups))
        plt.plot([e['reward'] for e in groups])
        plt.ylabel('Mean reward per group')
    else:
        plt.plot([e['loss'] for e in events if 'loss' in e])
        plt.ylabel('Training loss')
    plt.xlabel('Update index')
    plt.show()
    # Kaggle's output disk holds 20 GB, so a large base is saved once, in lab/, and left out of the archive.
    large = sum(p.stat().st_size for p in (folder/'base').iterdir())>2_000_000_000
    archived = Path(shutil.copytree(folder,'/tmp/gradienttensor-run',ignore=shutil.ignore_patterns('base'))) if large else folder
    shutil.make_archive('gradienttensor-run','zip',archived)
    Path('results.json').write_text(json.dumps(dict(report=report,events=events)))
""")
Path('kaggle/GradientTensor.ipynb').write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=4,
    metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))),indent=1))
