"""Condition-gated numeric sensor residuals fitted only on source training inputs."""
import numpy as np

def raw_basis(x,state):
    if x.ndim!=2 or x.shape[1]!=51:raise ValueError('condition residual requires 51 normalized features')
    conditions=x[:,45:51]*np.asarray(state['condition_scale'])+np.asarray(state['condition_mean'])
    label=conditions.argmax(1);sensors=np.clip(x[:,24:45],-8,8)
    local=np.concatenate([np.ones((len(x),1)),sensors]+([np.minimum(sensors*sensors,16.)] if state['order']==2 else []),axis=1)
    return (np.eye(6)[label,:,None]*local[:,None,:]).reshape(len(x),-1)

def fit_state(x,mean,scale,order):
    state={'order':order,'condition_mean':mean[45:51].tolist(),'condition_scale':scale[45:51].tolist(),
           'fit_rows':len(x),'rule':'source_only_condition_sensor_polynomial_v1'}
    phi=raw_basis(x,state);sd=phi.std(0);sd[sd<1e-8]=1.
    state.update(mean=np.zeros(phi.shape[1]).tolist(),scale=sd.tolist());validate_state(state);return state

def basis(x,state):return np.clip((raw_basis(x,state)-np.asarray(state['mean']))/np.asarray(state['scale']),-20,20)

def validate_state(state):
    if state['order'] not in (1,2) or state['rule']!='source_only_condition_sensor_polynomial_v1' or type(state['fit_rows']) is not int or state['fit_rows']<=0:raise ValueError('invalid condition residual')
    width=6*(1+21*state['order'])
    for key,size in [('condition_mean',6),('condition_scale',6),('mean',width),('scale',width)]:
        a=np.asarray(state[key])
        if a.shape!=(size,) or not np.isfinite(a).all() or ('scale' in key and np.any(a<=0)):raise ValueError('invalid residual statistics')
