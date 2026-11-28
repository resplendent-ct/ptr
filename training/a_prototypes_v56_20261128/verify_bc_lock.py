from common import *
import inspect
label=sys.argv[1]
parents={'B':ROOT/'output/resource_recovery_v45_20261127/sdk-resource-recovery-v45-grid-B-timing2/2/candidate/checkpoint.npz'}
cp=json.loads((ROOT/'output/bc_consistency_v55_20261128/sdk-conditional-recovery-v55-C-linuxfinal/report.json').read_text())['rounds'][-1]['checkpoint'];parents['C']=ROOT/cp.removeprefix('/workspace/');result={}
for key,cp in parents.items():
 model=app.backend(key).load(cp);assert Path(inspect.getfile(app.backend(key))).is_relative_to(SRC)
 pack='cpu-b-rul-20261110-v1' if key=='B' else 'cpu-c-guide-20261110-v1'
 datasets={s:app.rows_data([json.loads(l) for l in (ROOT/pack/'public'/f'{s}.jsonl').read_text().splitlines()],model) for s in ('train','validation')}
 x=datasets['validation']['x'];p=model.predict(x);ix=np.r_[np.arange(len(x)-1,-1,-1),np.arange(min(12,len(x)))];np.testing.assert_allclose(model.predict(x[ix]),p[ix],rtol=1e-12,atol=1e-12)
 result[key]=dict(checkpoint=str(cp.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256(p.astype('<f8').tobytes()).hexdigest(),shape=list(p.shape),plans=app.plans_for(key,model,datasets['train']),query_order_passed=True)
(OUT/f'bc-parity-{label}.json').write_text(json.dumps(result,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)))
