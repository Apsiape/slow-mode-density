"""Fresh pdfLaTeX build of main.tex; fails on warnings, unresolved references and box defects."""
from pathlib import Path
import argparse, re, shutil, subprocess, sys, tempfile

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build-dir', default=None, help='new or empty build directory; default: a new temporary directory')
args = parser.parse_args()
build = Path(args.build_dir).resolve() if args.build_dir else Path(tempfile.mkdtemp(prefix='slow-mode-density-build-')).resolve()
if build == here:
    parser.error('the build directory must differ from the source directory')
if build.exists() and any(build.iterdir()):
    parser.error('the build directory must be new or empty')
build.mkdir(parents=True, exist_ok=True)

tex = ['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error',
       '-output-directory=' + str(build), 'main.tex']
for run in range(1, 4):
    result = subprocess.run(tex, cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace')
    (build / ('pdflatex-%d.stdout' % run)).write_text(result.stdout, encoding='utf-8')
    if result.returncode:
        print(result.stdout[-6000:])
        sys.exit(result.returncode)

log = (build / 'main.log').read_text(encoding='utf-8', errors='replace')
issues = [line for line in log.splitlines()
          if re.search(r'Warning:|Overfull|Underfull|undefined references|undefined citations', line)]
if issues:
    print('BUILD ISSUES:')
    print('\n'.join(issues))
    sys.exit(2)
shutil.copy2(build / 'main.pdf', here / 'main.pdf')
print('Clean build: no warnings, no undefined references, no overfull or underfull boxes.')
