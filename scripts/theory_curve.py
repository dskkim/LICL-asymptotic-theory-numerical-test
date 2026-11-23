"""Compute an explicitly requested theory reference, without launching training."""
import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from licl.theory.search import curve,local_peaks
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--lambda-theory',type=float,default=3e-5);p.add_argument('--gamma',type=float,default=.01);p.add_argument('--sigma',type=float,default=.3);p.add_argument('--kappa',type=float,default=.5);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();rows=curve(np.linspace(.2,1.5,1301),a.lambda_theory,a.gamma,a.kappa,a.sigma);a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(local_peaks(rows))
if __name__=='__main__':main()
