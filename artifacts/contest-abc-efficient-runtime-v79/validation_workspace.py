"""Execution-local B/C validation transforms; never attached to a serving model.

Inputs, normalization and fitted fixed heads stay unchanged within _execute_base.
Backbone, residual, energy and refined-risk coefficients remain live. Mixture
ramps are read afresh. Rebuild this workspace for every execution/projection.
"""
import hashlib
from collections import OrderedDict
import numpy as np


class NativeB:
    def __init__(self, model, x, plan):
        self.x=x
        self.normalized=model.normalized(x)
        self.fixed={}
        if model.meta.get('residual_branch'):
            from residual_branch import features
            self.fixed['residual']=features(x,model.meta['residual_branch'])
        if model.meta.get('source_quantile_trees'):
            from source_quantile_trees import predict_values
            self.fixed['quantile']=predict_values(self.normalized,model.meta['source_quantile_trees'],model.params['quantile_values'])
        if model.meta.get('source_spectral_mix'):
            from source_spectral_mix import heads
            self.fixed['spectral']=heads(model,x,self.normalized)
        if model.meta.get('source_life_risk') and not plan.get('risk_kernel_refinement'):
            from source_life_risk import heads
            self.fixed['risk']=heads(model,x)
        if model.meta.get('source_risk_envelope'):
            from source_risk_envelope import probabilities
            self.fixed['envelope']=probabilities(model,x)

    def predict(self, model):
        _,logits=model.forward(self.normalized)
        if model.meta.get('residual_branch'):
            from residual_branch import output_and_derivative
            logits+=output_and_derivative(self.fixed['residual']@model.params['residual_w'],model.meta['residual_branch'])[0]
        value=np.maximum(0,logits[:,0]*model.meta['target_scale']+model.meta['target_mean'])
        state=model.meta.get('source_quantile_trees')
        if state and state['strength']:
            from source_quantile_trees import mixture
            value=mixture(value,self.fixed['quantile'],state['strength'],state.get('gate'))[0]
        state=model.meta.get('source_spectral_mix')
        if state and state['steps']:
            from source_spectral_mix import mixture
            value=mixture(value,*self.fixed['spectral'],state)[0]
        state=model.meta.get('source_energy_correction')
        if state and state['steps']:
            from source_energy_correction import direct,mixture
            value=mixture(value,direct(model,self.x),state)[0]
        state=model.meta.get('source_life_risk')
        if state and state['steps']:
            from source_life_risk import heads,mixture
            current=self.fixed['risk'] if 'risk' in self.fixed else heads(model,self.x)
            value=mixture(value,*current,state)[0]
        state=model.meta.get('source_risk_envelope')
        if state and state['steps']:
            from source_risk_envelope import mixture
            value=mixture(value,self.fixed['envelope'],state)[0]
        if model.meta.get('source_rmse_kernel'):
            from source_rmse_kernel import combine
            value=combine(model,self.x,value)
        if model.meta.get('source_score_expert'):
            from source_score_expert import combine
            value=combine(model,self.x,value)
        return value


class NativeC:
    """Fixed support mask and compensation heads, with live backbone/ramps."""
    def __init__(self,model,x,plan):
        self.x=x;self.fixed={}
        self.analysis=None
        if model.meta.get('source_baseline_recovery'):
            from source_baseline_recovery import analyze
            self.analysis=analyze(model,x)
            self.fixed['analysis']=self.analysis
        if model.meta.get('source_support_guard'):
            from source_support_guard import outside,prepare_reference
            self.outside=(self.analysis[3]|self.analysis[4]) if self.analysis is not None else outside(model,x,pending=True)
            self.fixed['reference']=prepare_reference(model,x[self.outside]) if self.outside.any() else np.empty(0)
        else:self.outside=np.zeros(len(x),dtype=bool)
        self.fixed['outside']=self.outside
        raw=x[~self.outside];self.normalized=model.normalized(raw) if len(raw) else np.empty((0,len(model.mean)))
        if len(raw) and model.meta.get('source_robust_native'):
            from source_robust_native import forecast
            self.fixed['robust_native']=forecast(model,raw)
        if len(raw) and model.meta.get('source_compensation'):
            from source_compensation import outputs
            self.fixed['compensation']=outputs(model,raw,self.normalized)

    def predict(self,model):
        if model.meta.get('source_baseline_recovery'):
            from source_baseline_recovery import strength
            if strength(model)==0:return model._predict_native(self.x)
        result=np.empty(len(self.x))
        if self.outside.any():
            from source_support_guard import apply_reference
            result[self.outside]=apply_reference(model,self.fixed['reference'])
        if np.any(~self.outside):
            _,logits=model.forward(self.normalized)
            value=np.maximum(0,logits[:,0]*model.meta['target_scale']+model.meta['target_mean'])
            if model.meta.get('source_robust_native'):
                from source_robust_native import mixture
                value=mixture(model,value,self.fixed['robust_native'])
            state=model.meta.get('source_compensation')
            if state and state['strength']:
                from source_compensation import mixture
                value=mixture(value,*self.fixed['compensation'],state['strength'],state['cap'])[0]
            result[~self.outside]=value
        if model.meta.get('c_rmse_consistency'):
            from c_rmse_consistency import combine
            result=combine(model,self.x,result,analysis=self.analysis)
        if model.meta.get('source_score_expert'):
            from source_score_expert import combine
            result=combine(model,self.x,result,analysis=self.analysis)
        if model.meta.get('c_sensor_repair'):
            from c_sensor_repair import combine
            result=combine(model,self.x,result,analysis=self.analysis)
        if model.meta.get('c_baseline_floor'):
            from c_rmse_consistency import baseline_floor
            result=baseline_floor(model,self.x,result,analysis=self.analysis)
        return result


def supported(key,model):
    return key=='B' and not model.meta.get('source_polynomial') or key=='C' and not (model.meta.get('source_health') or model.meta.get('source_anonymous_health'))


def prepare(key,model,x,plan):
    if model.meta.get('input_alignment') or not supported(key,model):
        return None
    return (NativeB if key=='B' else NativeC)(model,x,plan)


class NativeStore:
    """Bounded per-execution contexts for calibration's numeric input subsets.

Only used during local public validation. It is neither saved nor attached to
the model, and the serving path never supplies this callback. Source objects
are retained with each key to prevent identity reuse after cache eviction.
"""
    def __init__(self,plan,key='B'):
        self.key=key;self.plan=plan;self.cache=OrderedDict();self.bytes=0;self.limit=(64 if key=='C' else 32)*1024*1024

    def predict(self,model,x):
        if not supported(self.key,model):return model._predict_native(x)
        # All arrays identify a specific model view. Mutable backbone/energy
        # arrays still share identity across epochs and are read afresh.
        sources=(model.mean,model.scale,*model.params.values())
        key=(tuple(id(a) for a in sources),x.shape,hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest())
        if key in self.cache:
            self.cache.move_to_end(key);workspace=self.cache[key][1]
        else:
            workspace=(NativeB if self.key=='B' else NativeC)(model,x,self.plan)
            values=[workspace.x,workspace.normalized]
            for a in workspace.fixed.values():values.extend(a if isinstance(a,tuple) else (a,))
            size=sum(a.nbytes for a in values)+sum(a.nbytes for a in sources)
            if size<=self.limit:
                while self.cache and (self.bytes+size>self.limit or len(self.cache)>=16):
                    _,(_,_,old_size)=self.cache.popitem(last=False);self.bytes-=old_size
                self.cache[key]=(sources,workspace,size);self.bytes+=size
        return workspace.predict(model)
