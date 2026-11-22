"""Test the new representation directly from a genuine early official-parent descendant."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,copy,math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training/A_accuracy_v20_20261121'))
from experiment import app,gas_pair,gas_experts,guard,margin,fusion,data,score,save,sha
OUT=ROOT/'output/platform_margin_v21_20261121'
PARENT=ROOT/'output/continuation_a_v12_20261120/final-rounds/A/round-3/candidate/checkpoint.npz'

def run():
    dest=OUT/'early-parent-probe.json'
    if dest.exists():raise FileExistsError(dest)
    parent=app.backend('A').load(PARENT);source=data('source',parent);records=[]
    save(OUT/'early-parent-protocol.json',dict(parent_sha256=sha(PARENT),learning_rates=[2e-5,1e-4],epochs=64,anchor=1.,source_only_fit=True,old_and_new_are_development=True))
    for lr in [2e-5,1e-4]:
        m=copy.deepcopy(parent);before=m.predict(source['x']);gas_experts.initialize(m,source['x'],source['y'],dict(alpha=1.,ramp_epochs=8));guard.initialize(m,source['x'],source['y'],dict(cutoff_factor=.8,width=0.,shape_strength=.2,odds_weight=4.,evidence_cap=math.log(3.),ramp_epochs=8));margin.initialize(m,source['x'],source['y'],dict(weights=[.25,.5,.25],cutoff_factor=.8,width=0.,ramp_epochs=8))
        np=__import__('numpy');np.testing.assert_array_equal(before,m.predict(source['x']))
        m.meta['learning_rate']=lr;m.meta['gas_pair']['preserve_strength']=True;ex=fusion.expert_evidence(m,source['x'],source['y']);teacher=gas_pair.softmax(parent.forward(parent.normalized(source['x']))[1]);support=guard.source_support(m,source['x']);trace=[]
        for epoch in range(1,65):
            snap=app.epoch_snapshot(m,parent);loss,parts=fusion.fit_epoch(m,source['x'],source['y'],ex,training_seed=42,teacher=teacher,anchor=1.,guard_support=support);trace.append(dict(epoch=epoch,loss=loss,update=app.require_epoch_update(m,snap)))
        p=OUT/f'early-lr{lr}.npz';m.save(p);scores={s:score(data(s,m)['y'],m.predict(data(s,m)['x'])) for s in ['old','new']};records.append(dict(lr=lr,checkpoint=dict(path=str(p.relative_to(ROOT)),sha256=sha(p)),metrics=scores,trace=trace));print(lr,{s:{k:v[k] for k in ['macro_f1','accuracy']} for s,v in scores.items()},flush=True)
    save(dest,dict(probes=records))
if __name__=='__main__':run()
