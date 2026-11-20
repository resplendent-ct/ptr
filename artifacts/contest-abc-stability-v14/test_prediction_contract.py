"""Real SDK CLI regression checks for selected-checkpoint and streaming contracts.

Docker runs the final image read-only, without network or training mounts. Outside
root cases deliberately do not mount anything at /model. Baseline expectations
come from the original official model implementations, not the new IO adapter.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'official-sdk')]
import numpy as np
import contest_submission as app

PACKAGES = {'A':'cpu-a-guide-20261110-v1', 'B':'cpu-b-rul-20261110-v1',
            'C':'cpu-c-guide-20261110-v1'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def spaced(data, count):
    return [data[i] for i in np.linspace(0, len(data)-1, min(count, len(data)), dtype=int)]


def mount(source, target):
    return ['--mount', f'type=bind,source={source},target={target},readonly']


def layout(folder, checkpoint, case, artifact=None):
    folder.mkdir(parents=True)
    if artifact is not None:
        artifact_root = folder/'selected' if case in ('outside','symlink') else folder
        for source in artifact.rglob('*'):
            if source.is_file() and source.relative_to(artifact).as_posix() != 'checkpoint.npz':
                dest = artifact_root/source.relative_to(artifact)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,dest)
    if case in ('outside', 'symlink'):
        (folder/'selected').mkdir(exist_ok=True)
        shutil.copy2(checkpoint, folder/'selected/weights.npz')
        mounts = mount(folder/'selected', '/selected/artifact')
        if case == 'outside':
            return mounts, '/selected/artifact/weights.npz'
        (folder/'model').mkdir()
        (folder/'model/link.npz').symlink_to('/selected/artifact/weights.npz')
        return mounts+mount(folder/'model', '/model'), '/model/link.npz'
    if case in ('nested', 'relative'):
        (folder/'artifact/weights').mkdir(parents=True)
        shutil.copy2(checkpoint, folder/'artifact/weights/selected.npz')
        path = 'artifact/weights/selected.npz'
        return mount(folder, '/model'), path if case == 'relative' else '/model/'+path
    shutil.copy2(checkpoint, folder/'checkpoint.npz')
    selected = {'root':'/model/checkpoint.npz', 'unset':None, 'missing':'/model/missing.npz',
                'directory':'/model', 'blank':'', 'corrupt':'/model/corrupt.npz'}[case]
    if case == 'corrupt':
        (folder/'corrupt.npz').write_bytes(b'not a model')
    return mount(folder, '/model'), selected


def command(args, mounts, selected, key, descriptor=None, app_folder=None, image=None, context=True):
    task = 'classification' if key == 'A' else 'regression'
    descriptor = descriptor or dict(checkpoint_paths=['checkpoint.npz'], code_paths=[],
                                   predict_argv=['python3','/app/harness.py','predict'])
    # Keep the context declaration consistent with the mounted artifact. The
    # same file may live at a nested checkpoint_paths[0] in a valid artifact.
    if selected and selected not in ('/model','/model/missing.npz','/model/corrupt.npz'):
        relative = selected.removeprefix('/model/').removeprefix('/selected/artifact/')
        descriptor = dict(descriptor,checkpoint_paths=[relative])
    cmd = [args.docker, 'run', '--rm', '--platform', 'linux/amd64', '--network','none',
           '--read-only', '--cpus','2', '--memory','4g', '--tmpfs','/tmp', '-i', '--workdir','/tmp']
    cmd += mounts
    if app_folder is not None:
        cmd += mount(app_folder, '/app')
    cmd += ['-e','PYTHONPATH=', '-e','CONTEST_SUBMISSION=contest_submission',
            '-e','CONTEST_DATASET_KEY='+key, '-e','CONTEST_TASK='+task]
    if selected is not None:
        cmd += ['-e','CONTEST_ARTIFACT_PATH='+selected]
    if context:
        ctx = dict(protocol='contest.predict-context.v1', dataset_key=key, task=task,
                   artifact=descriptor, artifact_id='contract-'+key)
        cmd += ['-e','CONTEST_PREDICTION_CONTEXT='+json.dumps(ctx)]
    return cmd+['--entrypoint', descriptor['predict_argv'][0], image or args.image]+descriptor['predict_argv'][1:]


def stream(cmd, key, samples, model):
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1)
    delta = 0.
    try:
        with selectors.DefaultSelector() as ready:
            ready.register(proc.stdout, selectors.EVENT_READ)
            for row in samples:
                proc.stdin.write(json.dumps(dict(task=model.meta['task'], inputs=row['inputs']))+'\n')
                proc.stdin.flush()
                assert ready.select(60), 'No output before the next sample'
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError(proc.stderr.read())
                response = json.loads(line)
                assert set(response) == {'outputs'}
                _, values = app.flatten(row['inputs'])
                expected = model.predict(np.asarray([values], dtype=np.float64))[0]
                if key == 'A':
                    actual = response['outputs']
                    assert [v['label'] for v in actual] == model.meta['classes']
                    pairs = zip([v['score'] for v in actual], expected)
                    assert sum(v['score']==max(x['score'] for x in actual) for v in actual)==1
                else:
                    assert set(response['outputs']) == {'value'}
                    pairs = [(response['outputs']['value'], expected)]
                for actual, expected in pairs:
                    assert math.isfinite(actual) and actual >= 0
                    assert math.isclose(actual, float(expected), rel_tol=1e-10, abs_tol=1e-10)
                    delta = max(delta, abs(actual-float(expected)))
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0, proc.stderr.read()
        assert proc.stdout.read() == ''
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait()
        for handle in (proc.stdin, proc.stdout, proc.stderr):
            handle.close()
    return dict(passed=True, rows=len(samples), flushed_before_next_request=True, max_delta=delta)


def failure(cmd, row, task, expected=None):
    proc = subprocess.run(cmd, input=json.dumps(dict(task=task,inputs=row['inputs']))+'\n',
                          text=True, capture_output=True, timeout=60)
    assert proc.returncode != 0 and not proc.stdout, (proc.returncode, proc.stdout, proc.stderr)
    if expected:
        assert expected in proc.stderr, proc.stderr
    return dict(passed=True, returncode=proc.returncode, no_prediction_emitted=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--docker', default='docker')
    parser.add_argument('--image', default='ptr-harness:stability-abc-v14-sdk104')
    args = parser.parse_args()
    args.data_root = args.data_root.resolve(); args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    report = dict(image=args.image, baseline={}, routes={}, old_code_controls={}, failures={},
                  resources=dict(network='none',root_read_only=True,cpu=2,memory_gib=4),
                  paid_calls=0, platform_trials=0)
    for key, package in PACKAGES.items():
        source = args.data_root/package; checkpoint = source/'checkpoint.npz'
        digest = sha(checkpoint)
        spec = importlib.util.spec_from_file_location('official_'+key, source/'baselines/model.py')
        official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
        base = official.Model.load(checkpoint)
        validation = rows(source/'public/validation.jsonl')
        samples = spaced(validation,12)
        report['baseline'][key] = {}
        for case in ('root','nested','outside','symlink','relative','unset'):
            mounts, selected = layout(args.output/key/case, checkpoint, case)
            cmd = command(args,mounts,selected,key)
            # Every public validation row exercises the exact frozen baseline
            # via the standard host layout; other layouts use ordered repeats.
            check_rows = validation if case == 'root' else samples+list(reversed(samples[:3]))
            report['baseline'][key][case] = stream(cmd,key,check_rows,base)
            if case in ('root','outside'):
                old = command(args,mounts,selected,key,image='ptr-harness:updateguard-abc-v7-sdk104')
                control = stream(old,key,samples[:2],base) if case == 'root' else failure(
                    old,samples[0],base.meta['task'],'Prediction checkpoint outside selected artifact')
                report['old_code_controls'][key+'-'+case] = control
        report['failures'][key] = {}
        for case in ('missing','directory','blank','corrupt'):
            mounts, selected = layout(args.output/key/case,checkpoint,case)
            report['failures'][key][case] = failure(command(args,mounts,selected,key),samples[0],base.meta['task'])
        training = app.rows_data(spaced(rows(source/'public/train.jsonl'),256),app.backend(key).load(checkpoint))
        valdata = app.rows_data(spaced(validation,128),app.backend(key).load(checkpoint))
        for family, plan in app.plans_for(key,app.backend(key).load(checkpoint),training).items():
            name = key+'-'+family; work = args.output/'routes'/name; work.mkdir(parents=True)
            model = app.backend(key).load(checkpoint)
            result = app.execute(key,model,training,valdata,dict(plan,max_epochs=2),work,600)
            assert result['epochs']==2 and result['migration_max_delta']<=1e-12
            assert all(x['update']['inherited_parameter_tensors_changed'] for x in result['trace'])
            trained = work/'trained.npz'; model.save(trained)
            candidate = work/'candidate'; desc = app.package_candidate(key,trained,candidate)
            declared = desc['checkpoint_paths']+desc['code_paths']
            assert sorted(declared)==sorted(str(p.relative_to(candidate)) for p in candidate.rglob('*') if p.is_file())
            assert len(declared)<=64 and not any((candidate/p).exists() for k,p in app.PACKAGES.items() if k!=key)
            report['routes'][name] = dict(declared_files=len(declared),epochs=result['epochs'],layouts={})
            # Hide the complete image's /app; only files declared by the
            # candidate remain. No data, /previous, /state, or /workspace mount.
            for case in ('nested','outside'):
                mounts, selected = layout(work/case,trained,case,artifact=candidate)
                root = work/case/'selected' if case=='outside' else work/case
                expected_checkpoint = 'weights.npz' if case=='outside' else 'artifact/weights/selected.npz'
                actual_files = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
                assert actual_files == sorted(desc['code_paths']+[expected_checkpoint])
                report['routes'][name]['layouts'][case] = stream(
                    command(args,mounts,selected,key,desc,candidate),key,samples,model)
            print(json.dumps(dict(route=name,isolated_candidate_prediction='passed')),flush=True)
        assert sha(checkpoint)==digest
    report['passed'] = True
    report['image_id'] = json.loads(subprocess.check_output([args.docker,'image','inspect',args.image],text=True))[0]['Id']
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,baseline_layouts=18,candidate_layouts=sum(len(r['layouts']) for r in report['routes'].values()),invalid_paths=12,
                          old_controls=6,normal_routes=len(report['routes']))),flush=True)


if __name__ == '__main__':
    main()
