"""Verify the anonymous source gas bank through inherited training epochs."""
from a_data import *


def main():
    folder=OUT/'A-bank-continuation';folder.mkdir(exist_ok=True);_,d=arrays();cp=ROOT/read(ROOT/'output/compensation_v25_20261122/A-joint-continuation/comparison.json')['selected_checkpoint'];m=app.backend('A').load(cp);base={s:metrics(v['y'],m.predict(v['x'])) for s,v in d.items() if s!='train'}
    p=app.plans_for('A',m,d['train'])['conditional_drift'];p.update(source_gas_pairs={},max_epochs=8,patience=8,fixed_endpoint=True,margin_step_size=.001);p['source_gas_pairs']={'enabled':True}
    configs=[dict(id=f'lr{lr}',plan=dict(p,learning_rate=lr)) for lr in [1e-8,2e-6]]
    save(folder/'protocol.json',dict(configs=configs,parent_sha256=sha(cp),baseline=base,fit='Current numerical source projection only; PCA domain folds, five fixed pair recipes. Original network and optimizer inherited and updated. Bank independently source-fitted then ramped over8 epochs.',selection='Fixed8 endpoint, original validation accuracy/F1 guard. Seeds42/43/44. Batch10 is repeatedly used development; hidden target unverified.'))
    def run(cfg,seed):
        dest=folder/(cfg['id']+f'-seed{seed}')
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        selected,r=stage('A',cp,d['train'],d['validation'],dict(cfg['plan'],training_seed=seed),dest);trained=app.backend('A').load(selected);scores={s:metrics(v['y'],trained.predict(v['x'])) for s,v in d.items() if s!='train'};row=dict(id=cfg['id'],seed=seed,training=r,scores=scores,passed=bool(r['best_epoch']),selected_checkpoint=str(selected.relative_to(ROOT)),parameter_count=trained.meta['parameter_count'],sha256=sha(selected));save(dest/'summary.json',row);print(cfg['id'],seed,scores['batch10'],flush=True);return row
    screen=[run(c,42) for c in configs];good=[r for r in screen if r['passed']];best=max(good,key=lambda r:r['scores']['batch10']['accuracy']) if good else None;confirmation=[]
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] and r['scores']['batch10']['accuracy']>=.9 for r in confirmation);save(folder/'comparison.json',dict(baseline=base,screen=screen,confirmation=confirmation,accepted=accepted,selected_checkpoint=best['selected_checkpoint'] if accepted else str(cp.relative_to(ROOT)),hidden_verified=False))


if __name__=='__main__':main()
