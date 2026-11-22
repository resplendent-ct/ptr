"""Confirm the compact prototype branch through genuine inherited epochs."""
from health_prototypes import *


def main():
    folder=OUT/'C-anonymous-conservative';folder.mkdir(exist_ok=True);cp=parent('C');m=app.backend('C').load(cp);tr,_,_=dataset('C','train',m);va,_,_=dataset('C','validation',m);base=regression('C',m,va)
    p=app.plans_for('C',m,tr)['clean_polish'];p.update(max_epochs=8,patience=8,fixed_endpoint=True,noise=0.,dropout=0.,saturation_weight=0.,source_anonymous_health=dict(seed=42,maximum=.25,positive=.1))
    configs=[dict(id=f'lr{lr}',plan=dict(p,learning_rate=lr)) for lr in [1e-9]]
    save(folder/'protocol.json',dict(configs=configs,parent_sha256=sha(cp),baseline=base,fit='Source-only numerical/RUL-bin prototypes with compressed centers. No physical membership used. Original parameters, optimizer and all inherited branches remain. First migration prediction delta must be zero.',selection='Fixed8 epochs and original RMSE,MAE,NASA nonregression guard. Confirm42/43/44.'))
    def run(cfg,seed):
        dest=folder/(cfg['id']+f'-seed{seed}')
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        plan=copy.deepcopy(cfg['plan']);plan['training_seed']=seed;plan['source_anonymous_health']['seed']=seed;selected,r=stage('C',cp,tr,va,plan,dest);trained=app.backend('C').load(selected);v=regression('C',trained,va)
        row=dict(id=cfg['id'],seed=seed,training=r,metrics=v,passed=bool(r['best_epoch']),selected_checkpoint=str(selected.relative_to(ROOT)),sha256=sha(selected));save(dest/'summary.json',row);print(cfg['id'],seed,v['overall'],flush=True);return row
    screen=[run(cfg,42) for cfg in configs];eligible=[r for r in screen if r['passed']];best=min(eligible,key=lambda r:r['metrics']['overall']['rmse']) if eligible else None;confirmation=[]
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(baseline=base,screen=screen,confirmation=confirmation,accepted=accepted,selected_checkpoint=best['selected_checkpoint'] if accepted else str(cp.relative_to(ROOT)),hidden_verified=False))

if __name__=='__main__':main()
