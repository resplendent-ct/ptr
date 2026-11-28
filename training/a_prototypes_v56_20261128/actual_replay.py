"""Predeclared new content splits; these published batches are not hidden data."""
from common import *
import common
seed=int(sys.argv[1]);label=sys.argv[2];OUT=OUT/f'frozen-{seed}-{label}';OUT.mkdir()
def split_seed(d):
 q=d['x'].astype('<f8').copy();q[q==0]=0.
 bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q])
 return [subset(d,m) for m in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
common.split=split_seed
m,tr,va,splits=dataset();splits[10]=split_seed(batch(10));rows=[];cp=PARENT
routes={3:'conditional_drift',4:'margin_C50_damped',5:'margin_C100_damped',6:'fusion_lr2e-06',7:'source_pairs_joint_early',8:'hold_clean',9:'anchored_recovery',10:'hold_clean'}
for b in range(3,11):
 train=combine([tr]+[splits[k][0] for k in range(3,b+1)]);validation=combine([va]+[splits[k][1] for k in range(3,b+1)])
 parent=app.backend('A').load(cp);plans=app.plans_for('A',parent,train)
 preferred=routes[b];route='margin_source_recovery' if 'margin_source_recovery' in plans else preferred if preferred in plans else next(iter(plans))
 folder=OUT/f'batch-{b}';folder.mkdir()
 tick=time.process_time();r=app.execute('A',parent,train,validation,plans[route],folder,600)
 if r['best_epoch']:cp=folder/'checkpoint.npz'
 m=app.backend('A').load(cp)
 row=dict(batch=b,route=route,checkpoint=str(cp.relative_to(ROOT)),train_rows=len(train['y']),validation_rows=len(validation['y']),validation=metrics(m,validation),current=metrics(m,splits[b][2]),historical={str(k):metrics(m,splits[k][2]) for k in range(3,b+1)},training={k:v for k,v in r.items() if k!='trace'},cpu=time.process_time()-tick)
 rows.append(row);(OUT/'report.json').write_text(json.dumps(rows,indent=2));print(seed,label,b,route,row['current'],'epoch',r['best_epoch'],flush=True)
