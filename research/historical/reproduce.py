"""Run the validation offline using the frozen private snapshots. See README.md."""
import os, subprocess, sys, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:
    os.environ[name]='1'
os.environ['PYTHONPATH']=os.pathsep.join([str(root/'model'),str(root/'src')])
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
def run(*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=root,check=True)
def verify():
    for line in Path('inputs.sha256').read_text().splitlines():
        expected,path=line.split(None,1)
        actual=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError('Input file mismatch '+path)
    print('Input checksums verified',flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true',help='Rebuild all numerical results in place')
    p.add_argument('--reference',action='store_true',help='Also run the direct statsmodels screen on all 5,293 main comparisons')
    p.add_argument('--revision',action='store_true',help='Rebuild the follow-up study only')
    args=p.parse_args()
    verify()
    run('src/baseline.py')
    run('-m','pytest','-q','model/tests','src/test_validation.py','src/test_revision.py')
    if args.full:
        for script in ('run','analysis','extra','robust','audit','precision','factors','paths'):
            run('src/'+script+'.py')
    if args.full or args.revision:
        choice=Path('improvement/choice.json')
        original_bytes=choice.read_bytes()
        run('src/revision.py')
        # Before any evaluation require the originally selected rule.
        import json
        regenerated=json.loads(choice.read_text())
        choice.write_bytes(original_bytes)
        if regenerated['winner']!='neutral':
            raise RuntimeError('Development selection changed. Check inputs and package versions.')
        for a,b in zip(regenerated['scores'],json.loads(original_bytes)['scores'],strict=True):
            if a['rule']!=b['rule'] or a['eligible']!=b['eligible'] or abs((a['score'] or 0)-(b['score'] or 0))>1e-9:
                raise RuntimeError('Development ranking differs from the frozen choice.')
        for script in ('evaluate','execution_cost','midcheck','export','comparison'):
            run('src/'+script+'.py')
    if args.reference:run('src/reference.py')
    run('src/reconcile.py')
    print('Verified.')
