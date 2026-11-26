"""Fixed-startpoint regularization for real inherited-backbone continuation.

L2-SP: Li, Grandvalet & Davoine, ICML 2018, PMLR 80:2825-2834.
This experiment adds alpha/2 * ||theta - parent_theta||^2 to the matched
objective; existing source regularizers stay unchanged. No validation fit.
"""
import hashlib
import math
import numpy as np
CORE=('w1','b1','w2','b2')
def _digest(reference):
 h=hashlib.sha256()
 for k in CORE:
  a=np.asarray(reference[k],dtype='<f8');h.update(k.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def initialize(model,strength,parent_sha256):
 if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<strength<=1:raise ValueError('Invalid L2-SP strength')
 if not isinstance(parent_sha256,str) or len(parent_sha256)!=64:raise ValueError('Missing parent digest')
 if model.meta.get('l2sp'):raise ValueError('Do not silently replace an inherited L2-SP anchor')
 reference={k:model.params[k].tolist() for k in CORE}
 model.meta['l2sp']=dict(version=1,strength=strength,parent_sha256=parent_sha256,reference=reference,reference_sha256=_digest(reference),scope='inherited_backbone_fixed_startpoint')
def add_gradient(model,gradients):
 state=model.meta.get('l2sp')
 if not state:return 0.
 if state.get('version')!=1:raise ValueError('Invalid L2-SP version')
 strength=state.get('strength');reference=state.get('reference')
 if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<strength<=1:raise ValueError('Invalid L2-SP strength')
 if not isinstance(reference,dict) or set(reference)!=set(CORE) or _digest(reference)!=state.get('reference_sha256'):raise ValueError('L2-SP anchor digest mismatch')
 penalty=0.
 for k in CORE:
  ref=np.asarray(reference[k],dtype=float)
  if ref.shape!=model.params[k].shape or not np.isfinite(ref).all() or k not in gradients:raise ValueError('L2-SP backbone shape or gradient mismatch')
  delta=model.params[k]-ref;penalty+=.5*strength*float(np.square(delta).sum());gradients[k]+=strength*delta
 return penalty
def distance(model):
 state=model.meta.get('l2sp')
 if not state:return None
 return math.sqrt(sum(float(np.square(model.params[k]-np.asarray(state['reference'][k])).sum()) for k in CORE))
def pair_lookup(groups):
 _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
 order=np.argsort(inverse,kind='stable');offset=np.r_[0,np.cumsum(counts)[:-1]]
 return inverse,counts,order,offset
def draw_pairs(lookup,indices,rng):
 inverse,counts,order,offset=lookup;labels=inverse[indices]
 return order[offset[labels]+rng.integers(counts[labels])]
