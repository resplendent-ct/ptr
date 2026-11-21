"""Bounded source-only drift-continuation experiment; never reads later batches.

Synthetic transformations probe sensitivity, not unseen-domain generalization.
The AugMix paper motivates augmentation/consistency, but this is a custom gas
feature adaptation, not an implementation or reproduction of AugMix.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import copy, hashlib, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/A_drift_v18_20261121'
PKG = ROOT / 'artifacts/contest-abc-fusion-v17'
PARENT = ROOT / 'output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz'
PACK = ROOT / 'cpu-a-guide-20261110-v1'
sys.path[:0] = [str(PKG), str(PKG/'official-sdk')]
import contest_submission as app
import fusion_training as fusion
import gas_pair, gas_experts


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    app.write_json(p, value)


def rows(split):
    if split not in ('train', 'validation'): raise ValueError('Only authorized public splits')
    return [json.loads(line) for line in (PACK/'public'/f'{split}.jsonl').read_text().splitlines() if line.strip()]


def runtime():
    return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py'))
            if not p.name.startswith('test_') and '__pycache__' not in p.parts}


def augment(x, seed, gain, kinetics):
    """Bounded, shared per-sensor perturbation within one synthetic domain.

    A gain scales resistance differences and dynamic terms, leaving each
    normalized resistance feature intact. Kinetics scales rising/decaying
    descriptors separately. These are hypotheses, not reconstructed raw traces.
    """
    if x.ndim != 2 or x.shape[1] != 128: raise ValueError('Expected 128 raw features')
    if not 0 <= gain <= .5 or not 0 <= kinetics <= .5: raise ValueError('Invalid severity')
    rng = np.random.default_rng(seed)
    factors = np.ones((1,16,8),dtype=np.float64)
    g = np.exp(gain*np.clip(rng.normal(size=(1,16,1)),-2,2))
    factors[:,:,0:1] *= g
    factors[:,:,2:] *= g
    response = np.exp(kinetics*np.clip(rng.normal(size=(1,16,2)),-2,2))
    factors[:,:,2:5] *= response[:,:,0:1]
    factors[:,:,5:8] *= response[:,:,1:2]
    result = (x.reshape(-1,16,8)*factors).reshape(-1,128)
    if not np.isfinite(result).all(): raise ValueError('Nonfinite augmented source')
    return result


def backbone_objective(model, x, y, pair, expert, teacher, anchor):
    z = model.normalized(x)
    h, logits = model.forward(z)
    loss, delta, _ = fusion.fused_loss(logits,y,model.meta,pair,expert)
    p = gas_pair.softmax(logits)
    kl = anchor*float(np.sum(teacher*(np.log(np.maximum(teacher,1e-300))-np.log(np.maximum(p,1e-300)))))/len(x)
    delta += anchor*(p-teacher)/len(x)
    hd = (delta@model.params['w2'].T)*(1-h*h)
    gradient = dict(w1=z.T@hd,b1=hd.sum(0),w2=h.T@delta,b2=delta.sum(0))
    return loss+kl, gradient


def fit_epoch(model, source, teacher, clean_experts, job):
    x, y = source['x'], source['y']
    epoch = model.meta['epochs']
    rng = np.random.default_rng(np.random.SeedSequence([job['seed'],epoch,18]))
    aug = augment(x, np.random.SeedSequence([job['seed'],epoch,181]), job['gain'],job['kinetics'])
    if job['arm'] == 'clean-control':
        return fusion.fit_epoch(model,x,y,clean_experts,training_seed=job['seed'],teacher=teacher,anchor=1.)
    # Clean label-deleted evidence is retained. Augmented evidence uses source-
    # fitted heads; these are training views, never held-out validation rows.
    clean_pair = gas_pair.scores(gas_pair.shape(x), model, exclude_matches=True)
    aug_pair = gas_pair.scores(gas_pair.shape(aug), model, exclude_matches=True)
    evidence = np.concatenate([clean_pair,aug_pair])
    expert = {k:np.concatenate([clean_experts[k],gas_experts.features(aug,s)@model.params[k]])
              for k,s in model.meta['gas_experts'].items()}
    mix = np.concatenate([x,aug]); target = np.tile(y,2); fixed_teacher = np.tile(teacher,(2,1))
    order = rng.permutation(len(mix)); total = 0.
    for start in range(0,len(mix),model.meta['batch_size']):
        ids = order[start:start+model.meta['batch_size']]
        loss, gradient = backbone_objective(model,mix[ids],target[ids],evidence[ids],
            {k:v[ids] for k,v in expert.items()},fixed_teacher[ids],1.)
        norm = math.sqrt(sum(float(np.square(g).sum()) for g in gradient.values()))
        if not math.isfinite(loss) or not math.isfinite(norm): raise ValueError('Nonfinite objective')
        model.meta['steps'] += 1; step = model.meta['steps']
        for key, value in gradient.items():
            value = value*min(1.,5/max(norm,1e-12))
            model.first[key] = .9*model.first[key]+.1*value
            model.second[key] = .999*model.second[key]+.001*value*value
            model.params[key] -= model.meta['learning_rate']*(model.first[key]/(1-.9**step))/(np.sqrt(model.second[key]/(1-.999**step))+1e-8)
        total += loss*len(ids)
    head_loss = 0.
    if job['arm'] == 'drift-joint':
        head_loss = gas_pair.fit_epoch(model,mix,target)+gas_experts.fit_epoch(model,mix,target)
    model.meta['epochs'] += 1
    model.validate()
    return total/len(mix)+head_loss, dict(source_objective=total/len(mix),head_loss=head_loss)


def freeze():
    dest = OUT/'protocol.json'
    if dest.exists(): raise FileExistsError(dest)
    jobs = []
    for seed in (42,43,44):
        for arm,lr,gain,kinetics in [('clean-control',2e-5,0.,0.),('drift-backbone',1e-4,.15,.10),('drift-joint',2e-5,.15,.10)]:
            jobs.append(dict(id=f'{arm}-seed{seed}',arm=arm,seed=seed,lr=lr,gain=gain,kinetics=kinetics,epochs=64))
    envs = [dict(name=f'{kind}-{seed}',seed=seed,gain=gain,kinetics=kinetics)
            for kind,gain,kinetics in [('gain',.25,0.),('kinetics',0.,.2),('mixed',.2,.15)] for seed in (901,902,903)]
    save(dest,dict(created_at=datetime.now(timezone.utc).isoformat(),parent=dict(path=str(PARENT.relative_to(ROOT)),sha256=sha(PARENT)),
        driver_sha256=sha(Path(__file__)),runtime=runtime(),train_sha256=sha(PACK/'public/train.jsonl'),validation_sha256=sha(PACK/'public/validation.jsonl'),
        jobs=jobs,stress_environments=envs,reference_paper='https://arxiv.org/abs/1912.02781',
        method='Custom sensor-descriptor perturbations with clean-parent KL, inherited backbone Adam, optional source-only head continuation. Inspired by consistency/augmentation, not an AugMix reproduction.',
        gate='Seed42 and >=2/3 seeds: clean Macro-F1/Accuracy both >= parent, synthetic mean Macro-F1 improves >=0.002, no individual synthetic Macro-F1 drops >0.002. Three-seed means satisfy the same conditions. Fixed seed42 only; rank eligible arms by mean stress Macro-F1 then smaller learning rate then arm name.',
        limitation='Synthetic perturbations on reused Batch 2 are development sensitivity tests, not new independent validation. Source-fitted parent has seen all Batch 1: no claim of source cross-validation.',
        batch3_to_10_used=False,new_validation=False,hidden_evaluation=False,paid_calls=0,platform_submitted=False))


def train():
    protocol = read(OUT/'protocol.json')
    assert runtime()==protocol['runtime'] and sha(Path(__file__))==protocol['driver_sha256']
    assert sha(PARENT)==protocol['parent']['sha256'] and sha(PACK/'public/train.jsonl')==protocol['train_sha256']
    base = app.backend('A').load(PARENT)
    d = app.rows_data(rows('train'),base)
    teacher = gas_pair.softmax(base.forward(base.normalized(d['x']))[1])
    clean_experts = fusion.expert_evidence(base,d['x'],d['y'])
    for job in protocol['jobs']:
        folder = OUT/'jobs'/job['id']
        if (folder/'result.json').exists(): continue
        if folder.exists(): raise RuntimeError('Incomplete run requires inspection: '+str(folder))
        folder.mkdir(parents=True)
        model = copy.deepcopy(base); trace = []; start = time.monotonic()
        for epoch in range(1,job['epochs']+1):
            model.meta['learning_rate'] = job['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/(job['epochs']-1))))
            before = app.epoch_snapshot(model,base)
            loss,components = fit_epoch(model,d,teacher,clean_experts,job)
            update = app.require_epoch_update(model,before)
            trace.append(dict(epoch=epoch,loss=loss,components=components,steps=model.meta['steps'],update=update))
        model.save(folder/'checkpoint.npz')
        loaded = app.backend('A').load(folder/'checkpoint.npz')
        np.testing.assert_array_equal(model.predict(d['x'][:32]),loaded.predict(d['x'][:32]))
        save(folder/'result.json',dict(**job,seconds=time.monotonic()-start,trace=trace,source_rows=len(d['x']),
            checkpoint=dict(path=str((folder/'checkpoint.npz').relative_to(ROOT)),sha256=sha(folder/'checkpoint.npz')),
            initial_steps=base.meta['steps'],final_steps=model.meta['steps'],parent_sha256=sha(PARENT),validation_used_for_gradients=False))
        print('TRAINED',job['id'],round(time.monotonic()-start,2),flush=True)


def measure(model, data, envs):
    result = dict(clean=app.measure('A',model,data),synthetic={})
    for env in envs:
        shifted = dict(data,x=augment(data['x'],env['seed'],env['gain'],env['kinetics']))
        result['synthetic'][env['name']] = app.measure('A',model,shifted)
    result['synthetic_mean'] = {k:float(np.mean([v[k] for v in result['synthetic'].values()])) for k in result['clean']}
    return result


def gate(candidate, parent):
    return (all(candidate['clean'][k]>=parent['clean'][k]-1e-12 for k in ('macro_f1','accuracy'))
        and candidate['synthetic_mean']['macro_f1']>=parent['synthetic_mean']['macro_f1']+.002
        and all(candidate['synthetic'][k]['macro_f1']>=parent['synthetic'][k]['macro_f1']-.002 for k in parent['synthetic']))


def evaluate():
    dest = OUT/'evaluation.json'
    if dest.exists(): raise FileExistsError(dest)
    protocol = read(OUT/'protocol.json')
    assert runtime()==protocol['runtime'] and sha(PACK/'public/validation.jsonl')==protocol['validation_sha256']
    catalog = [read(OUT/'jobs'/j['id']/'result.json') for j in protocol['jobs']]
    save(OUT/'frozen-endpoints.json',{r['id']:r['checkpoint'] for r in catalog})
    base = app.backend('A').load(PARENT); d = app.rows_data(rows('validation'),base)
    parent = measure(base,d,protocol['stress_environments']); candidates = []; groups = {}
    for record in catalog:
        cp = ROOT/record['checkpoint']['path']; assert sha(cp)==record['checkpoint']['sha256']
        model = app.backend('A').load(cp); metrics = measure(model,d,protocol['stress_environments'])
        item = dict(id=record['id'],arm=record['arm'],seed=record['seed'],checkpoint=record['checkpoint'],metrics=metrics,passes=gate(metrics,parent))
        candidates.append(item); groups.setdefault(record['arm'],[]).append(item)
    arm_results = {}
    for arm, items in groups.items():
        mean = dict(clean={},synthetic={},synthetic_mean={})
        for key in parent['clean']:
            mean['clean'][key] = float(np.mean([i['metrics']['clean'][key] for i in items]))
            mean['synthetic_mean'][key] = float(np.mean([i['metrics']['synthetic_mean'][key] for i in items]))
        for env in parent['synthetic']:
            mean['synthetic'][env] = {k:float(np.mean([i['metrics']['synthetic'][env][k] for i in items])) for k in parent['clean']}
        seed42 = next(i for i in items if i['seed']==42)
        arm_results[arm] = dict(mean=mean,passed_seeds=sum(i['passes'] for i in items),eligible=seed42['passes'] and sum(i['passes'] for i in items)>=2 and gate(mean,parent))
    eligible = [k for k,v in arm_results.items() if v['eligible']]
    eligible.sort(key=lambda k:(-arm_results[k]['mean']['synthetic_mean']['macro_f1'],next(j['lr'] for j in protocol['jobs'] if j['arm']==k),k))
    selected = next((i for i in candidates if eligible and i['arm']==eligible[0] and i['seed']==42),None)
    report = dict(parent=parent,candidates=candidates,arms=arm_results,selected=selected,
        deployed_parent_replaced=False,new_validation=False,hidden_improvement_confirmed=False,qwen_calls=0,platform_submitted=False)
    save(dest,report)
    print(json.dumps(dict(parent=parent,arms=arm_results,selected=selected['id'] if selected else None),ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    {'freeze':freeze,'train':train,'evaluate':evaluate}[sys.argv[1]]()
