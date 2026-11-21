"""Check actual fusion parity and deterministic save/resume continuation."""
from train import *
import tempfile
import gas_experts
def main():
    report={}
    for key in ('A','C'):
        m=app.backend(key).load(ROOT/PARENTS[key]);d=app.rows_data(rows(key,'train'),m)
        if key=='A':
            x=d['x'][:64];_,logits=m.forward(m.normalized(x));pair=gas_pair.scores(gas_pair.shape(x),m)
            experts={k:gas_experts.features(x,s)@m.params[k] for k,s in m.meta['gas_experts'].items()}
            p=fusion.fused_loss(logits,d['y'][:64],m.meta,pair,experts)[2]
            np.testing.assert_allclose(p,m.predict(x),rtol=0,atol=1e-14)
            loo=fusion.expert_evidence(m,d['x'],d['y']);teacher=gas_pair.softmax(m.forward(m.normalized(d['x']))[1])
            def step(model):return fusion.fit_epoch(model,d['x'],d['y'],loo,training_seed=42,teacher=teacher,anchor=1.)
        else:
            worker=importlib.import_module(app.PACKAGES[key]+'.worker');teacher=m.forward(m.normalized(d['x']))[1][:,0]
            plan=dict(read(OUT/'protocol.json')['c_plan'],vectorized_pairs=True,training_seed=42,source_anchor_weight=10.,learning_rate=.00001)
            def step(model):return worker.fit_epoch(model,d,plan,teacher)
        step(m)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
            p=Path(temp)/'resume.npz';m.save(p);restored=app.backend(key).load(p)
            step(m);step(restored)
            for name in ('params','first','second'):
                for k,value in getattr(m,name).items():np.testing.assert_array_equal(value,getattr(restored,name)[k])
            assert m.meta==restored.meta
            np.testing.assert_array_equal(m.predict(d['x'][:64]),restored.predict(d['x'][:64]))
        report[key]=dict(save_resume_next_epoch_bit_identical=True,all_parameters_and_moments_checked=True)
    report['A']['fusion_forward_matches_deployed_predict']=True
    write(OUT/'continuation-verification.json',dict(passed=True,results=report,source_only=True));print(json.dumps(report))
if __name__=='__main__':main()
