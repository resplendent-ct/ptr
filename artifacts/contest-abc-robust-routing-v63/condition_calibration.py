"""C-only source-stage affine calibration with fixed operating-condition geometry.

Training signatures fit the map; validation retains the existing promotion gate.
Every inference decision uses only its own numeric input and frozen source state.
"""
import copy
import numpy as np
from numeric_runtime import array


def labels(x, geometry):
    from harness_c_v6.features import distances
    z=(x[:,geometry['setting_indices']]-array(geometry['setting_mean']))/array(geometry['setting_scale'])
    return distances(z,array(geometry['centers'])).argmin(1)


def add_signature(model, training, diagnosis, history):
    from harness_c_v6.features import fit_conditions
    if len(model.meta.get('raw_paths',model.meta['paths']))!=24:return
    reference=next((r.get('diagnosis',{}).get('projection_signature',{}).get('training',{}).get('condition_calibration')
                    for r in history if r.get('diagnosis',{}).get('projection_signature',{}).get('training',{}).get('condition_calibration')),None)
    geometry=reference['geometry'] if reference else fit_conditions(training['x'],model.meta.get('raw_paths',model.meta['paths']))
    group=labels(training['x'],geometry)
    if any(np.sum(group==k)<256 for k in range(6)):return
    from adaptive_policy import _signature
    current=dict(geometry=geometry,groups=[_signature(dict(x=training['x'][group==k],y=training['y'][group==k]),include_covariance=False) for k in range(6)])
    # Do not mutate a signature reused directly from an older history entry.
    diagnosis['projection_signature']=copy.deepcopy(diagnosis['projection_signature'])
    diagnosis['projection_signature']['training']['condition_calibration']=current


def fit(reference, current):
    a=reference.get('condition_calibration');b=current.get('condition_calibration')
    if not a or not b or a['geometry']!=b['geometry']:return None
    scale=np.asarray(reference['scale']);gains=[];offsets=[];si=a['geometry']['setting_indices']
    for old,new in zip(a['groups'],b['groups']):
        if new['rows']<256:return None
        ya=np.asarray(old['target_quantiles']);yb=np.asarray(new['target_quantiles'])
        if np.max(abs(ya-yb))/max(float(ya[-1]-ya[0]),1.)>.05:return None
        ma=np.asarray(old['mean']);mb=np.asarray(new['mean']);sa=np.asarray(old['scale']);sb=np.asarray(new['scale'])
        if np.quantile(abs((np.asarray(old['quantiles'])-ma)/sa-(np.asarray(new['quantiles'])-mb)/sb),.95)>.1:return None
        gain=sa/sb;offset=ma-gain*mb;gain[si]=1.;offset[si]=0.
        if np.max(abs(np.log(gain)))>.7 or np.max(abs(offset)/scale)>1.5:return None
        gains.append(gain);offsets.append(offset)
    gain=np.asarray(gains);offset=np.asarray(offsets)
    effect=max(float(np.max(abs(np.log(gain)))),float(np.max(abs(offset)/scale)))
    if effect<=.05:return None
    return dict(geometry=copy.deepcopy(a['geometry']),gain=gain.tolist(),offset=offset.tolist())


def offer(key,model,plans,diagnosis,history):
    if key!='C' or 'sensor_recalibration' in plans or 'clean_polish' not in plans:return plans
    # A repeated global calibration can be absent because it is already active.
    # Test explainability without the active map, preserving that legacy path.
    from stage_recovery import offer as legacy_offer
    bare=copy.copy(model);bare.meta=dict(model.meta);bare.meta.pop('input_alignment',None)
    if 'sensor_recalibration' in legacy_offer(key,bare,plans,diagnosis,history):return plans
    reference=next((r.get('diagnosis',{}).get('projection_signature',{}).get('training') for r in history
                    if r.get('diagnosis',{}).get('projection_signature',{}).get('training',{}).get('condition_calibration')),None)
    if reference is None:return plans
    conditional=fit(reference,diagnosis['projection_signature']['training'])
    if conditional is None:return plans
    d=len(reference['mean']);state=dict(gain=np.ones(d).tolist(),offset=np.zeros(d).tolist(),conditional=conditional,
        reference=copy.deepcopy(reference),precision=np.linalg.inv(np.asarray(reference['covariance'])+.001*np.eye(d)).tolist())
    from stage_recovery import same_alignment
    old=model.meta.get('input_alignment')
    if old and any(same_alignment(state,e) for e in [old]+old.get('memories',[])):return plans
    plan=copy.deepcopy(plans['clean_polish'])
    plan.update(learning_rate=1e-9,residual_learning_rate=1e-9,max_epochs=2,min_epochs=2,patience=2,fixed_endpoint=False,_input_alignment=state)
    return {'sensor_recalibration':plan,**plans}


def apply_entry(x,entry):
    state=entry.get('conditional')
    if state is None:return x*array(entry['gain'])+array(entry['offset'])
    group=labels(x,state['geometry'])
    return x*array(state['gain'])[group]+array(state['offset'])[group]


def validate(entry,d,task):
    state=entry.get('conditional')
    if state is None:return
    if task!='regression' or d!=24 or not isinstance(state,dict) or set(state)!={'geometry','gain','offset'}:raise ValueError('Invalid conditional calibration')
    from harness_c_v6.features import validate_state
    validate_state(state['geometry'])
    for name in ('gain','offset'):
        values=np.asarray(state[name],dtype=float)
        if values.shape!=(6,d) or not np.isfinite(values).all():raise ValueError('Invalid conditional calibration shape')
    g=np.asarray(state['gain']);o=np.asarray(state['offset']);si=state['geometry']['setting_indices']
    if np.any(g<=0) or np.any(abs(np.log(g))>.700001) or np.any(g[:,si]!=1) or np.any(o[:,si]!=0):raise ValueError('Invalid conditional calibration mapping')
    if not np.array_equal(entry['gain'],np.ones(d)) or not np.array_equal(entry['offset'],np.zeros(d)):raise ValueError('Ambiguous conditional calibration')
