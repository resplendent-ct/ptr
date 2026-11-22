"""Confirm source spectral experts while preserving the prior tree mixture."""
from health_prototypes import *


def main():
    folder=OUT/'B-spectral-continuation';folder.mkdir(exist_ok=True);cp=parent('B');m=app.backend('B').load(cp);tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);base=regression('B',m,va)
    p=app.plans_for('B',m,tr)['quantile_continue'];p.update(max_epochs=8,patience=8,fixed_endpoint=True,noise=0.,dropout=0.,source_spectral_mix=dict(seed=42))
    configs=[dict(id=f'lr{lr}',plan=dict(p,learning_rate=lr,residual_learning_rate=lr)) for lr in [1e-8,2e-6]]
    save(folder/'protocol.json',dict(configs=configs,parent_sha256=sha(cp),baseline=base,fit='Source numeric inputs only. Old quantile mixture fixed at its inherited strength; inherited network and Adam continue through the new differentiable mixture. Zero-effect migration.',selection='Fixed8 endpoint; original pooled and short-life guards; independent kernel and optimization seeds42/43/44.'))
    def run(cfg,seed):
        dest=folder/(cfg['id']+f'-seed{seed}')
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        plan=copy.deepcopy(cfg['plan']);plan['training_seed']=seed;plan['source_spectral_mix']['seed']=seed;cp2,r=stage('B',cp,tr,va,plan,dest);trained=app.backend('B').load(cp2);measured=regression('B',trained,va);row=dict(id=cfg['id'],seed=seed,training=r,metrics=measured,passed=bool(r['best_epoch']),selected_checkpoint=str(cp2.relative_to(ROOT)),parameter_count=trained.meta['parameter_count'],sha256=sha(cp2));save(dest/'summary.json',row);print(cfg['id'],seed,measured['overall'],flush=True);return row
    screen=[run(c,42) for c in configs];good=[r for r in screen if r['passed']];best=min(good,key=lambda r:r['metrics']['overall']['mae']) if good else None;confirmation=[]
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation);save(folder/'comparison.json',dict(baseline=base,screen=screen,confirmation=confirmation,accepted=accepted,selected_checkpoint=best['selected_checkpoint'] if accepted else str(cp.relative_to(ROOT)),hidden_verified=False))


if __name__=='__main__':main()
