"""Top-level offline verification driver for Replication.zip (run without -O)."""
from pathlib import Path
import subprocess,sys,hashlib
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Leave assertions enabled')
def run(*cmd):
    subprocess.run([sys.executable,'-I','-B','-X','utf8',*map(str,cmd)],check=True,cwd=root)
if __name__=='__main__':
    if (root/'SHA256SUMS.txt').exists():
        for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,p=line.split('  ',1)
            assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
        print('Input hashes verified',flush=True)
    run('-S','verify.py')
    if len(sys.argv)==2 and sys.argv[1]=='--stdlib':
        run('-S','evidence/run_all.py','--standard-only')
    elif len(sys.argv)==2:
        out=Path(sys.argv[1]).resolve()
        if out.exists():raise FileExistsError(out)
        run('evidence/run_all.py','--out',out)
        run('region_figure.py',out/'paper/figures/region.pdf')
        run('grid_figure.py',out/'paper/figures/grid.pdf')
        run('exposure_figure.py',out/'paper/figures/exposure.pdf')
    else:raise SystemExit('Supply a fresh output directory or --stdlib')
    print('REPLAY COMPLETE',flush=True)
