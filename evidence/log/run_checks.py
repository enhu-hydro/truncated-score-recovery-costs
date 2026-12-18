"""Replay the finite certificates in isolated interpreters, then cross-check provenance."""
import sys, subprocess
from pathlib import Path
if not __debug__:
    raise RuntimeError("Start without -O.")
root=Path(__file__).resolve().parent

# Put only this directory on top of the isolated interpreter's library search path.
# Guard against input mix-ups by refusing JSON outside each job's explicit input list.
runner=r"""
import sys,os,runpy
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
allowed={Path(x).resolve() for x in sys.argv[1].split('|') if x}
sys.argv=sys.argv[2:]
def guard(event,args):
    if event.startswith("socket."):
        raise RuntimeError("offline replay")
    if event=="open":
        name,mode,flags=args
        if isinstance(name,(str,bytes)):
            f=Path(os.fsdecode(name))
            if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                raise RuntimeError("read only",name)
            if f.suffix.lower() in ('.json','.csv','.npz','.npy','.jsonl','.zip','.tex','.md','.html','.pdf') and f.resolve() not in allowed:
                raise RuntimeError("undeclared data input",name)
sys.addaudithook(guard)
runpy.run_path(sys.argv[0],run_name='__main__')
"""
def check(script,allowed,*args):
    print('\n---',script,*[Path(a).name for a in args],'| data:',', '.join(Path(a).name for a in allowed) or "none",flush=True)
    done=subprocess.run([sys.executable,"-I","-S","-B","-X","utf8","-c",runner,'|'.join(allowed),script,*args],cwd=root,check=True,capture_output=True,encoding="utf8")
    print(done.stdout.rstrip(),flush=True)
    if done.stderr:
        print(done.stderr,flush=True)
if __name__=="__main__":
    print("Python",sys.version.split()[0],"- finite checks")
    try:
        plain=["ordinary.json"]
        ref=plain+["nine.json"]
        full=ref+["thirty.json"]
        check("gaps.py",[])
        check("distinct.py",[])
        check("check_normalized.py",[])
        check("check_arrangement.py",["construction.json"])
        check("verify.py",plain,"plain")
        check("derive.py",plain,"ordinary.json","431")
        check("access.py",plain,"ordinary.json","431")
        check("matching.py",plain,"--table")
        check("check_integer.py",plain)
        check("verify.py",ref,"reference")
        check("verify.py",full,"actual")
        ex=sorted(f.relative_to(root).as_posix() for f in (root/'examples').glob('*.json'))
        assert len(ex)==5
        for name in ex:
            check("derive.py",plain+[name],"ordinary.json","431",name)
            check("matching.py",plain+[name],name)
        check("access.py",full,"ordinary.json","431","nine.json","thirty.json","--budget","100")
        check("check_access.py",full+[x for x in ex if x.split("/")[-1] in ("actual_22.json","actual_38.json","constructed_39.json")])
        check("examples.py",full+ex)
        check("check_derivation.py",full+ex)
        check("provenance.py",full+["../offsets/records.csv","../identification/observed/top4.json"])
        print("\nALL REQUESTED CHECKS PASSED")
    except subprocess.CalledProcessError as ex:
        print(ex.stdout or "",ex.stderr or "",file=sys.stderr)
        raise SystemExit(ex.returncode)
