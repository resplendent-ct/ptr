"""Immutable Linux CLI regression: manifest-selected parent files and failures."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import test_cli_support as d


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def parent_layout(folder, checkpoint, variant):
    folder.mkdir(parents=True)
    raw=checkpoint.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    target='checkpoint.npz' if variant=='standard' else 'weights/renamed-parent.npz'
    files={target:raw};names=[target];code=[];expected=digest
    if variant in ('multi','reversed','code_only','no_match','tampered','missing','unsafe','symlink'):
        # A valid but different model at the old hardcoded name must never win.
        model=d.app.backend(CURRENT_KEY).load(checkpoint)
        model.params['b2']=model.params['b2']+.25
        decoy=folder/'decoy-model.npz';model.save(decoy)
        files['checkpoint.npz']=decoy.read_bytes();decoy.unlink()
        names=['checkpoint.npz',target]
    if variant=='identical':
        files['copies/identical.npz']=raw;names=[target,'copies/identical.npz']
    for name,content in files.items():
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    manifest=[dict(path=n,sha256=hashlib.sha256(v).hexdigest()) for n,v in files.items()]
    if variant=='prefixed':
        expected='sha256:'+expected
        for entry in manifest:entry['sha256']='sha256:'+entry['sha256']
    if variant=='reversed':manifest.reverse()
    if variant=='code_only':
        names=['checkpoint.npz'];code=[target]
    if variant=='no_match':
        names=['checkpoint.npz'];manifest=[v for v in manifest if v['path']=='checkpoint.npz']
        # The true bytes remain present but are intentionally undeclared.
    if variant=='tampered':(folder/target).write_bytes(b'corrupted selected file')
    if variant=='missing':(folder/target).unlink()
    if variant=='duplicate_entry':manifest.append(copy.deepcopy(manifest[0]))
    if variant=='duplicate_path':names.append(target)
    if variant=='missing_entry':manifest=[]
    if variant=='invalid_digest':expected='invalid-sha256'
    if variant=='unsafe':
        names=[n if n!=target else '../undeclared.npz' for n in names]
        for entry in manifest:
            if entry['path']==target:entry['path']='../undeclared.npz'
    if variant=='symlink':
        original=folder/target;original.unlink();original.symlink_to('../checkpoint.npz')
    if variant=='identical_first_missing':
        second=folder/'copies/second.npz';second.parent.mkdir();second.write_bytes(raw)
        names.append('copies/second.npz');manifest.append(dict(path='copies/second.npz',sha256=digest))
        (folder/target).unlink()
    return dict(checkpoint_paths=names,code_paths=code,predict_argv=['python3','/app/harness.py','predict']),manifest,expected,target


def frame_for(key, official, data, desc, manifest, expected):
    frame=d.start_frame(key,1,official,dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],
        predict_argv=['python3','/app/harness.py','predict']),data)
    frame['parent_checkpoint_sha256']=expected
    frame['parent_artifact']['artifact']=desc
    frame['parent_artifact']['files']=manifest
    return frame


def selection_probe(frame, parent):
    script='''import json
from contest_harness import Round
from contest_submission import parent_checkpoint
r=Round.start()
p,h=parent_checkpoint(r)
print(json.dumps(dict(path=str(p),sha256=h)))
'''
    cmd=d.BASE+['-i']+d.mounts(parent,'/previous')+['--entrypoint','python3',d.IMAGE,'-c',script]
    proc=subprocess.run(cmd,input=json.dumps(frame)+'\n',text=True,capture_output=True,timeout=45)
    assert proc.returncode==0,proc.stderr
    return json.loads(proc.stdout)


def main():
    global CURRENT_KEY
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True);d.OUT=out
    report=dict(image=d.IMAGE,actual_original_sdk_cli=True,normal={},probes={},failures={},
                legacy_controls={},new_paid_calls=0,new_platform_trials=0)
    expected_errors={'tampered':'PARENT_DIGEST_MISMATCH','missing':'PATH_UNSAFE',
        'no_match':'PARENT_CHECKPOINT_NOT_DECLARED','code_only':'PARENT_CHECKPOINT_NOT_DECLARED',
        'duplicate_entry':'PARENT_CHECKPOINT_INVALID','duplicate_path':'PARENT_CHECKPOINT_INVALID',
        'missing_entry':'PARENT_CHECKPOINT_INVALID','invalid_digest':'PARENT_CHECKPOINT_INVALID',
        'unsafe':'PARENT_PATH_UNSAFE','symlink':'PATH_UNSAFE','identical_first_missing':'PATH_UNSAFE'}
    for key,package in d.PACKAGES.items():
        CURRENT_KEY=key
        root=out/key;root.mkdir();data=root/'data';data.mkdir()
        official=d.ROOT/package;checkpoint=official/'checkpoint.npz';original_digest=d.sha(checkpoint)
        model=d.app.backend(key).load(checkpoint)
        for split,count in [('train',512),('validation',256)]:
            sample=d.spaced(d.rows(key,split),count)
            (data/(split+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in sample))
        validation=d.app.rows_data(sample,model)
        controls={};report['normal'][key]={}
        for variant in ['standard','nested','multi']:
            folder=root/variant;parent=folder/'parent';desc,manifest,expected,target=parent_layout(parent,checkpoint,variant)
            frame=frame_for(key,official,data,desc,manifest,expected)
            run=folder/'run';run.mkdir()
            wire=d.run_cli(frame,run,[],'clean_polish',validation,parent,data)
            record=wire.record['configuration']['record']
            assert record['parent_sha256']==original_digest
            trace=json.loads((wire.state/(key+'-round-1.json')).read_text())
            assert trace['epochs']>0 and all(t['update']['inherited_parameter_tensors_changed'] for t in trace['trace'])
            comparable=copy.deepcopy(trace);comparable.pop('seconds')
            selected_sha=d.sha(wire.candidate/'checkpoint.npz') if wire.candidate else original_digest
            controls[variant]=(comparable,selected_sha)
            if variant!='standard':assert controls[variant]==controls['standard'],(key,variant)
            assert d.sha(parent/target)==original_digest
            report['normal'][key][variant]=dict(passed=True,epochs=trace['epochs'],
                inherited_parent_sha256=original_digest,selected_checkpoint_sha256=selected_sha,
                same_numeric_trace_as_standard=True,model_calls=wire.calls)
            if variant=='standard':
                # The continuation update trajectory is unchanged; A/B/C may select
                # a better feasible epoch after fixing the secondary ratchet.
                old_image=d.IMAGE;d.IMAGE='ptr-harness:parentfix-abc-v9-sdk104'
                oldrun=folder/'v9-control';oldrun.mkdir()
                try:old=d.run_cli(frame,oldrun,[],'clean_polish',validation,parent,data)
                finally:d.IMAGE=old_image
                previous=json.loads((old.state/(key+'-round-1.json')).read_text());previous.pop('seconds')
                previous_sha=d.sha(old.candidate/'checkpoint.npz') if old.candidate else original_digest
                for field in ('parent','trace','epochs','migration_max_delta','optimizer_preserved'):
                    assert previous[field]==comparable[field],(key,field)
                if key=='A':assert comparable['selected']['macro_f1']>=previous['selected']['macro_f1']
                else:
                    assert comparable['selected']['rmse']<=previous['selected']['rmse']
                    assert comparable['selected']['mae']<=comparable['parent']['mae']+1e-9
                report['legacy_controls'][key]=dict(passed=True,training_trace_identical=True,parent_primary_nonregressing=True,selected_checkpoint_sha256_identical=previous_sha==selected_sha)
            print(json.dumps(dict(dataset=key,variant=variant,training='passed')),flush=True)
        report['probes'][key]={}
        for variant in ['prefixed','identical','reversed']:
            parent=root/(variant+'-probe');desc,manifest,expected,target=parent_layout(parent,checkpoint,variant)
            probe=selection_probe(frame_for(key,official,data,desc,manifest,expected),parent)
            assert probe['sha256']==original_digest and probe['path']=='/previous/'+target
            report['probes'][key][variant]=dict(passed=True,selected_path=probe['path'])
        report['failures'][key]={}
        for variant,error in expected_errors.items():
            folder=root/('reject-'+variant);parent=folder/'parent';desc,manifest,expected,target=parent_layout(parent,checkpoint,variant)
            frame=frame_for(key,official,data,desc,manifest,expected);run=folder/'run';run.mkdir()
            wire=d.run_cli(frame,run,[],'clean_polish',validation,parent,data,expected_failure=error)
            assert wire.calls==0 and not wire.uploads and wire.record is None
            report['failures'][key][variant]=dict(passed=True,error=error,model_calls=0,no_upload_or_finish=True)
        assert d.sha(checkpoint)==original_digest
        write(out/'progress.json',report)
    report['passed']=True
    report['image_id']=json.loads(subprocess.check_output([d.DOCKER,'image','inspect',d.IMAGE],text=True))[0]['Id']
    write(out/'verification.json',report)
    print(json.dumps(dict(passed=True,actual_training_cases=9,old_image_controls=3,
                          additional_selection_cases=9,rejected_invalid_parent_cases=33)),flush=True)


if __name__=='__main__':main()
