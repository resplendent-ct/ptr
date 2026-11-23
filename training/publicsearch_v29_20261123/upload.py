"""Upload measured epoch values with the historical exact A/B/C directories."""
import argparse, importlib, json, sys
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def prepare(workspace,folder):
    r=read(folder/'result.json');key=folder.parent.name
    sys.path.insert(0,str(workspace))
    module=importlib.import_module('scripts.swanlab'+('' if key=='A' else '_'+key.lower())+'_metric_contract')
    if key=='A':
        ref=read(workspace/'runs/harness/a-protection-v23/trial-11/tracking/round-0001/swanlab-payload.json')
        keys=ref['directory']['scalar'];url=ref['config']['historical_reference']
    else:
        refdir=workspace/'runs/harness'/('b-routed-v17' if key=='B' else 'c-feedback-v2')/'inputs'
        keys=read(refdir/'reference-metric-keys.json');url=read(refdir/'reference-metadata.json')['url']
    before=r['initial'];after=r['after'];initial=before['progress/epoch'];records=[]
    best_epoch=r['best_epoch']
    def row(step,values,loss=None,eligible=False,new_best=False):
        v=dict(values)
        if key=='C':
            # Reference directory uses lower-case subset labels; values are unchanged.
            v={k.replace('/FD00','/fd00'):value for k,value in v.items()}
        if key=='A':
            v['selection/eligible']=int(eligible)
            if loss is not None:v['train/loss']=loss
        elif key=='C':
            v['progress/relative_epoch']=step;v['selection/new_best']=int(new_best)
        if key!='A' and loss is not None:v['train/loss_scaled_mse']=loss
        records.append(dict(step=step,values=v))
    row(0,before)
    for h in r['trace']:row(h['epoch'],h['logged_values'] or h['selection']['values'],h['loss'],h['eligible'],h['newly_selected'])
    last=records[-1]['values'];final={'result/selected_epoch':after['progress/epoch'],'result/training_seconds':r['wall_seconds']}
    if key=='A':
        a=after['validation/macro_f1'];b=before['validation/macro_f1']
        final.update({'result/macro_f1_before':b,'result/macro_f1_after':a,'result/macro_f1_delta':a-b,
                      'result/improved_on_public_validation':int(a>b+1e-6),'result/optimizer_steps_added':last['progress/optimizer_steps']-before['progress/optimizer_steps'],
                      'result/selected_optimizer_steps':after['progress/optimizer_steps'],'result/last_epoch_macro_f1':last['validation/macro_f1']})
        for tag,m in [('before',before),('after',after)]:
            final['result/train_direct_accuracy_'+tag]=m['train_direct/accuracy']
            final['result/train_loo_accuracy_'+tag]=m['train/accuracy']
        for k in ('precision','recall','f1'):final['result/acetaldehyde_'+k]=after['validation_class/Acetaldehyde/'+k]
    elif key=='B':
        final.update({'result/executed_epoch':last['progress/epoch'],'result/last_validation_rmse_minutes':last['validation/rmse_minutes'],
                      'result/selected_optimizer_steps':after['progress/optimizer_steps']})
        for split in ('train','validation'):
            for k in ('mae','rmse'):
                a=after[f'{split}/{k}_minutes'];b=before[f'{split}/{k}_minutes']
                for tag,v in [('after',a),('before',b),('reduction',b-a)]:final[f'result/{split}_{k}_{tag}_minutes']=v
    else:
        best=min(r['trace'],key=lambda h:h['metrics']['rmse'])
        final.update({'result/best_new_relative_epoch':best['epoch'],'result/best_new_validation_rmse_cycles':best['metrics']['rmse'],
                      'result/last_validation_rmse_cycles':last['validation/rmse_cycles'],'result/selected_relative_epoch':best_epoch})
        for split in ('train','validation'):
            for k in ('mae','rmse'):final[f'result/{split}_{k}_cycles']=after[f'{split}/{k}_cycles']
    records.append(dict(step=r['epochs']+1,values=final))
    config=dict(profile=key+'-Harness',dataset_profile=key,strategy=r['name'],training_seed=r['seed'],plan=r['identity']['plan'],
                parent_sha256=r['identity']['parent_sha256'],selected_sha256=r['selected_sha256'],historical_reference=url,
                source='GitHub main 00b1c46 with v28; Mac chat deliberately not read',
                role='configuration_rebuild' if r['name'].startswith('bootstrap') else 'bounded_public_harness_search_or_confirmation',
                protocol=read(folder.parents[1]/('phase2-protocol.json' if r['name'].startswith('schedule-') else 'protocol.json')),
                epochs=r['epochs'],selected_relative_epoch=best_epoch,optimizer_preserved=r['optimizer_preserved'],
                migration_max_delta=r['migration_max_delta'],reload_and_order_verified=r['reload_and_order_verified'],
                model_calls_in_this_trial=0,batch_qwen_status=read(folder.parents[1]/'qwen-status.json'),
                platform_submission=False,hidden_test_verified=False,registry_promoted=False,
                selected_public_metrics=r['selected'],validation_group_diagnostics=r['selected_view']['by_group'],
                robustness_diagnostics=r['selected_view'].get('robustness'),
                robustness_reference=r['selected_view'].get('robustness_reference'),
                source_view_proof=r.get('source_view_proof') or {},
                synthetic_stress_is_not_hidden=True,
                metric_note='Exact historical names; A train LOO excludes gas_pair exact retrieval references only, not full expert refits. Legacy convex adapter absent (fusion_mix=0).',
                selection_series_policy='eligible records every epoch passing all parent/group/start gates; new_best records actual provisional checkpoint selections',
                training_seconds_policy='local full trial including initialization, all epoch diagnostics and export checks; excludes upload',
                cpu_threads_per_process=1)
    if key=='C' and (folder.parent/'resource-allocation.json').exists():
        config['resource_allocation']=read(folder.parent/'resource-allocation.json')
    payload=module.exact_payload(dict(config=config,records=records,evidence={key+'_reference_keys':keys,'passed':True,'selected_metrics':r['selected']}))
    return module,payload

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--online',action='store_true');a=p.parse_args()
    module,payload=prepare(a.workspace.resolve(),a.folder.resolve())
    target=a.folder/'tracking';target.mkdir(exist_ok=True)
    (target/'prepared.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    if a.online:
        import swanlab
        ref=payload['config']['historical_reference'].replace('https://swanlab.cn/@','').replace('/runs/','/').removesuffix('/chart')
        assert sorted(k.key for k in swanlab.Api().run(ref).series())==payload['directory']['scalar']
        # SwanLab serializes a top-level null config value as {}. Canonicalize
        # only this known optional field; retain the old payload and run ID.
        old_path=target/'swanlab-payload.json';receipt_path=target/'swanlab-submission.json'
        if old_path.exists() and receipt_path.exists():
            old=read(old_path)
            if old['config'].get('source_view_proof') is None and payload['config']['source_view_proof']=={}:
                import copy
                normalized=copy.deepcopy(old);normalized['config']['source_view_proof']={}
                if normalized!=payload:raise ValueError('Unexpected change during null canonicalization')
                receipt=read(receipt_path);assert receipt['status']=='UPLOADED'
                assert receipt['payload_sha256']==module.digest(old_path)
                module.write_json(target/'pre-null-canonicalization.json',old)
                old_digest=receipt['payload_sha256'];module.write_json(old_path,payload)
                receipt['payload_sha256']=module.digest(old_path)
                receipt['config_null_canonicalization']=dict(field='source_view_proof',before_sha256=old_digest,
                    only_null_to_empty_object=True,cloud_run_recreated=False,metric_values_changed=False)
                module.write_json(receipt_path,receipt)
        receipt=module.submit_payload(target,payload,swanlab,payload['config']['profile']+'-v29-'+a.folder.name)
        print('VERIFIED',receipt['url'],receipt['verified_metric_count'],flush=True)
    else:print('PREPARED',a.folder.name,len(payload['directory']['scalar']))

if __name__=='__main__':main()
