import numpy as np

def compress(tokens):
    # Actual generated tokens; no asymptotic statistic approximation.
    z=np.concatenate([tokens.astype(np.float64),np.ones((*tokens.shape[:-1],1))],axis=-1)
    return (z.transpose(0,2,1)@z/z.shape[1]).astype(np.float32),z[:,-1].astype(np.float32)
