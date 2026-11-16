"""Combine historical 56 and new 32 models without changing historical outputs."""
import report as r
import subprocess, sys
r.CFG=dict(r.CFG,ns=[405,450,495,630,855,900,945,990,1080,1215,1350],target_B=2,target_R=4)
r.TAB=r.ROOT/'results/tables/stationary_full_tau_extension'
r.FIG=r.ROOT/'results/figures/stationary_full_tau_extension'
if __name__=='__main__':
 r.report()
 subprocess.run([sys.executable,'-B',str(r.EXP/'scripts/precision_audit.py'),'--output-dir',str(r.TAB)],cwd=r.ROOT,check=True)
