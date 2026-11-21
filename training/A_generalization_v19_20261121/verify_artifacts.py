"""Verify both selected checkpoints through the actual SDK in an isolated CPU container."""
import argparse,types,shutil
from experiment import *
import test_prediction_contract as contract

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--docker',default='/Users/a1234/.docker/bin/docker');parser.add_argument('--image',required=True);args=parser.parse_args()
    dest=OUT/'contract-verification.json'
    if dest.exists():raise FileExistsError(dest)
    report=read(OUT/'evaluation.json');checks={};rows=[json.loads(s) for s in FILES['new'].read_text().splitlines() if s.strip()]
    # Fixed class/batch-spaced samples exercise the corrected branch without labels in requests.
    samples=[rows[i] for i in np.linspace(0,len(rows)-1,32,dtype=int)]
    for role,arm in [('strict',report['selected_strict']),('tradeoff',report['selected_tradeoff'])]:
        entry=next(r for r in report['candidates'] if r['arm']==arm and r['seed']==42);cp=ROOT/entry['checkpoint']['path'];m=app.backend('A').load(cp)
        folder=OUT/'verified-artifacts'/role;folder.mkdir(parents=True,exist_ok=True);candidate=folder/'candidate';desc=app.package_candidate('A',cp,candidate)
        assert 'gas_support_guard.py' in desc['code_paths'];assert len(desc['code_paths'])+len(desc['checkpoint_paths'])<=64
        selected_rows=app.rows_data(samples,m);direct=m.predict(selected_rows['x']);one=np.concatenate([m.predict(x[None]) for x in selected_rows['x']]);np.testing.assert_allclose(direct,one,rtol=0,atol=1e-12)
        routes={}
        for case in ['nested','outside']:
            mounts,path=contract.layout(folder/case,cp,case,artifact=candidate)
            routes[case]=contract.stream(contract.command(args,mounts,path,'A',desc,candidate), 'A',samples,m)
        bad_mounts,bad_path=contract.layout(folder/'missing',cp,'missing',artifact=candidate)
        invalid=contract.failure(contract.command(args,bad_mounts,bad_path,'A',desc,candidate),samples[0],m.meta['task'])
        checks[role]=dict(checkpoint=entry['checkpoint'],artifact=str(candidate.relative_to(ROOT)),descriptor=desc,layouts=routes,invalid_selected_path=invalid,batch_vs_single_max_delta=float(np.max(abs(direct-one))))
        print('VERIFIED',role,flush=True)
    import subprocess
    image_id=json.loads(subprocess.check_output([args.docker,'image','inspect',args.image],text=True))[0]['Id']
    save(dest,dict(passed=True,candidates=checks,image_id=image_id,network='none',read_only=True,cpu=2,memory_gib=4,paid_calls=0,platform_submissions=0))
if __name__=='__main__':main()
