"""Verify the release, then replay only offline commands. Run without -O."""
import argparse,hashlib,subprocess,sys
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions required.')
here=Path(__file__).resolve().parent

def manifest():
    text=(here/'SHA256SUMS.txt').read_text('utf8')
    records={}
    for line in text.splitlines():
        key,name=line.split('  ',1)
        path=(here/name).resolve()
        if name in records or not path.is_relative_to(here) or hashlib.sha256(path.read_bytes()).hexdigest()!=key:
            raise ValueError('Manifest check failed: '+name)
        records[name]=key
    print('Verified',len(records),'release files.',flush=True)

def run(args,bare=True):
    print('\n>>>',*args,flush=True)
    subprocess.run([sys.executable,'-I','-B','-X','utf8']+(['-S'] if bare else [])+args,cwd=here,check=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--standard-only',action='store_true',help='Only standard-library verification')
    a.add_argument('--out',type=Path,help='New directory for rebuilt tables, vector figures, CSVs and JSON')
    args=a.parse_args()
    if args.out and (args.out.exists() or args.standard_only):
        a.error('Choose a new path and omit --standard-only for a rebuild.')
    manifest()
    run(['log/run_checks.py'])
    for cmd in ['offsets/check.py','offsets/derive.py --outputs','offsets/derive.py --require Q-Amazon-s5 431',
                'offsets/all_optima.py','offsets/selftest.py','identification/verify.py',
                'identification/audit.py price identification/observed/rows.json 431',
                'identification/audit.py price identification/observed/top4.json 431',
                'identification/check_price.py','identification/mass.py --check-source',
                'identification/selftest.py']:
        run(cmd.split())
    if not args.standard_only:
        for cmd in ['identification/check_array.py','selftest.py','replay.py']:
            run([cmd],False)
        if args.out:
            out=args.out.resolve()
            out.mkdir(parents=True,exist_ok=False)
            run(['log/provenance.py',str(out/'log')])
            run(['replay.py','--out',str(out/'derived')],False)
            run(['offsets/all_optima.py','--out',str(out/'offsets')])
            run(['identification/verify.py','--out',str(out/'selection')])
            run(['exhibits.py',str(out/'paper')],False)
    print('\nOFFLINE CHECKS PASSED ('+('standard library only' if args.standard_only else 'including arrays')+')',flush=True)
