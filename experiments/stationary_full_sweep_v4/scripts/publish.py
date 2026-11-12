"""Publish only this study's reviewed small artifacts, without force or history edits."""
from pathlib import Path
import subprocess,os,re,json
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def publish(message):
 dirs=[EXP,ROOT/'results/tables/stationary_full_sweep_v4',ROOT/'results/figures/stationary_full_sweep_v4']
 paths=[p for d in dirs if d.exists() for p in d.rglob('*') if p.is_file() and p.suffix in ['.py','.md','.json','.csv','.png','.pdf','.txt']]
 forbidden=re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
 for p in paths:
  if p.stat().st_size>5_000_000 or forbidden.search(p.read_bytes()):raise RuntimeError('Artifact review required: '+str(p.relative_to(ROOT)))
 env=os.environ.copy();env['GIT_TERMINAL_PROMPT']='0';env['GCM_INTERACTIVE']='never'
 base=['git','--git-dir='+str(ROOT/'.git'),'--work-tree='+str(ROOT)]
 def git(*args):return subprocess.check_output(base+list(args),cwd=ROOT,env=env,stderr=subprocess.STDOUT,timeout=120).decode('utf8','replace').strip()
 assert git('branch','--show-current')=='main'
 assert git('remote','get-url','origin')=='https://github.com/dskkim/LICL-asymptotic-theory-numerical-test.git'
 # Never include someone else's existing staged changes.
 staged=git('diff','--cached','--name-only')
 allowed={p.relative_to(ROOT).as_posix() for p in paths}
 assert all(x in allowed for x in staged.splitlines()),'Unrelated staged files; manual review needed'
 if paths:git('add','--',*[str(p.relative_to(ROOT)) for p in paths])
 if git('diff','--cached','--name-only'):git('commit','-m',message)
 head=git('rev-parse','HEAD');git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert head==remote
 return dict(commit=head,branch='main',push_succeeded=True)
