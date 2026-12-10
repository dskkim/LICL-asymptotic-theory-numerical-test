import numpy as np
from licl.model.bias_free import full_grad
from licl.runtime.storage import save_json, save_npz

def initialize_q_first(opt, x, folder, z, config_hash):
    """Solve the conditional Q ridge problem at the reduced initial condition."""
    checkpoint = folder / "baseline/latest.npz"
    Q,K,v = [a.copy() for a in opt.evaluate(x)[2:5]]
    v[:-1] = 0
    save_npz(folder/"initial_factors.npz", Q=Q,K=K,value=v,train_hash=z["hash"],config_hash=config_hash)
    D = (opt.c * opt.q[:,:,None] * ((opt.G @ v) @ K)[:,None,:]).reshape(len(opt.y),-1)
    gram = D.T @ D
    gram.flat[::gram.shape[0]+1] += len(opt.y)*opt.lam/2
    solved = np.linalg.solve(gram,D.T @ opt.y).reshape(Q.shape)
    args = (K,v,opt.G,opt.q,opt.y,opt.c,opt.lam)
    initial,_ = full_grad(Q,*args)
    obj,grad = full_grad(solved,*args)
    assert obj <= initial and np.linalg.norm(grad[:Q.size]) < 1e-10
    save_json(folder/"q_first.json",dict(initial=initial,objective=obj,q_gradient=float(np.linalg.norm(grad[:Q.size])),vx_gradient=float(np.linalg.norm(grad[-len(v):-1]))))
    save_npz(checkpoint,x=np.r_[solved.ravel(),K.ravel()],train_hash=z["hash"],config_hash=config_hash)
