from prototypes import *
from scipy.optimize import minimize

def basis(x,state,kind):
 z=(features(x,state['geometry'])-state['mean'])/state['scale'];columns=[np.ones((len(z),1)),np.clip(z,-8,8)]
 if kind=='kernel':
  for centers,var in zip(state['centers'],state['variance']):
   distance=np.sum((z[:,None,:]-centers[None,:,:])**2/var,axis=2)/z.shape[1];columns.append(np.exp(-distance*.5))
 return np.concatenate(columns,axis=1)

def softmax(z):z=z-z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
def fit_residual(phi,p,y,ridge,mix):
 logits=np.log(np.clip(p,1e-8,1));target=(1-mix)*p+mix*np.eye(6)[y];weights=np.ones(len(y))/len(y)
 def objective(w):
  w=w.reshape(phi.shape[1],6);pred=softmax(logits+phi@w);loss=-np.sum(weights[:,None]*target*np.log(np.maximum(pred,1e-12)))+.5*ridge*np.sum(w*w);gradient=phi.T@((pred-target)*weights[:,None])+ridge*w;return float(loss),gradient.ravel()
 r=minimize(objective,np.zeros(phi.shape[1]*6),jac=True,method='L-BFGS-B',options=dict(maxiter=120,ftol=1e-10,gtol=1e-7))
 return r.x.reshape(phi.shape[1],6),dict(success=bool(r.success),iterations=int(r.nit),message=str(r.message))

