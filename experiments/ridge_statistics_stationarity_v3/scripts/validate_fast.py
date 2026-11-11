from variable_projection import *
def main():
 rows=[]
 for variant in ['full','both','no_bias','value_x_zero']:
  t=FullTask(630,0,0,variant);v,_=init_full();c=Conditional(t);cc=Conditional(t,fast=True);x=v[c.free];a,g,p,_=c.evaluate(x);b,h,q,_=cc.evaluate(x);ge=float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-12));pe=float(np.sqrt(np.mean((pred(p,t.G,t.q)-pred(q,t.G,t.q))**2)));oe=abs(a-b)/a;assert ge<1e-5 and pe<1e-7 and oe<1e-10,(variant,ge,pe,oe);rows.append(dict(variant=variant,gradient_relative=ge,prediction_RMS=pe,objective_relative=oe,backend=cc.backend))
 save_json(NEW/'fast_validation.json',dict(passed=True,checks=rows,polishing='always SVD when free gradient relative <=0.05'))
 print(rows)
if __name__=='__main__':main()
