"""Deterministic reference-curve evaluation. Does not train or tune full models."""
import numpy as np
from .asymptotic import theory

def curve(taus,lam,gamma,kappa,sigma):
    return [dict(tau=float(t),**theory(float(t),lam,gamma,kappa,sigma)) for t in taus]

def local_peaks(rows,field='idg_E1'):
    return [dict(tau=rows[i]['tau'],height=rows[i][field]) for i in range(1,len(rows)-1) if rows[i][field]>rows[i-1][field] and rows[i][field]>rows[i+1][field]]

def scan(taus,lambdas,gammas,kappa=.5,sigma=.3):
    for gamma in gammas:
        for lam in lambdas:
            rows=curve(taus,lam,gamma,kappa,sigma)
            yield dict(lam=lam,gamma=gamma,peaks=local_peaks(rows),curve=rows)
