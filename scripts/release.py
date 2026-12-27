"""Build the wheel for a release: dist/gradienttensor-<version>-py3-none-any.whl

It contains the built studio and the Kaggle notebook, which an ordinary build leaves out. Only committed files
are used. Needs git, Node and an environment with pip and setuptools.
"""
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*command, where=ROOT):
    return subprocess.run(command,cwd=where,check=True,stdout=subprocess.PIPE).stdout


def main():
    if run('git','status','--porcelain'):
        sys.exit('Commit your changes first: a release contains only committed files.')
    version = tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['version']
    if f'## {version}\n' not in (ROOT/'CHANGELOG.md').read_text():
        sys.exit(f'CHANGELOG.md has no section "## {version}".')
    out = ROOT/'dist'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary)/'source'
        tarfile.open(fileobj=io.BytesIO(run('git','archive','--format=tar','HEAD'))).extractall(source,filter='data')
        notebook = source/'kaggle'/'GradientTensor.ipynb'
        committed = notebook.read_bytes()
        run(sys.executable,'scripts/package.py',where=source)
        if notebook.read_bytes()!=committed:
            sys.exit('The Kaggle notebook is out of date. Run python3 scripts/package.py and commit it.')
        web = source/'apps'/'web'
        run('npm','ci','--no-audit','--no-fund',where=web)
        run('npm','run','build',where=web)
        bundled = source/'gradienttensor'/'bundled'
        shutil.copytree(web/'dist',bundled/'studio')
        shutil.copyfile(notebook,bundled/'GradientTensor.ipynb')
        run(sys.executable,'-m','pip','wheel','.','--no-deps','--no-build-isolation','-w',str(out),where=source)
        wheel = out/f'gradienttensor-{version}-py3-none-any.whl'
        found = set(zipfile.ZipFile(wheel).namelist())
        expected = {p.relative_to(source).as_posix() for p in (source/'gradienttensor').rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts}
        if expected-found:
            sys.exit(f'Missing from the wheel: {sorted(expected-found)}')
    print(wheel.relative_to(ROOT),f'{wheel.stat().st_size/1e6:.1f} MB')


if __name__=='__main__':
    main()
