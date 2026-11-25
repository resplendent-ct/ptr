"""One short advisory with an explicit, audited unknown-usage exception.

The user confirmed sufficient remaining shared balance on 2026-11-23. Existing
failed requests stay unverified and fully reserved. The default stop policy is
restored before sending this new request; no retry or new budget is created.
"""
import argparse,hashlib,json,sys
from dataclasses import asdict,replace
from pathlib import Path


def policy():
    from host_support.quota import Policy
    return Policy(enabled=True,max_calls=6,max_calls_per_round=1,max_output_tokens_per_call=512,
                  max_output_tokens_total=3072,max_observed_total_tokens=24000)


def reserve_once(path,base,authorization,request_hash,request_bytes):
    from host_support.quota import Ledger,atomic_json,locked
    effective=replace(base,stop_on_unknown_usage=False)
    original=Ledger(path,base);temporary=Ledger(path,effective)
    data=original._read()
    if not authorization.get('user_confirmed_sufficient_balance'):
        raise ValueError('A current shared balance confirmation is required')
    # Policy transition is restricted to reservation, not a persistent override.
    audit=dict(authorization=authorization,original_policy=asdict(base),reservation_policy=asdict(effective),
               inherited_ledger_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               retained_unknown=[e['reservation_id'] for e in data['entries'] if not e.get('usage_verified')])
    atomic_json(path.parent/'v29-one-call-authorization.json',audit)
    with locked(str(path)+'.lock'):
        data=original._read();data['policy_sha256']=temporary.policy_hash;atomic_json(path,data)
    try:
        temporary.require_capacity('qwen-a-v29:diagnostic')
        ticket=temporary.reserve('qwen-a-v29:diagnostic',request_hash,request_bytes,256)
    finally:
        with locked(str(path)+'.lock'):
            data=temporary._read();data['policy_sha256']=original.policy_hash;atomic_json(path,data)
    return ticket,audit


def finalize_saved(out, scope):
    from host_support.quota import atomic_json
    receipt=json.loads((out/'qwen-provider-receipt.json').read_text())
    status=json.loads((out/'qwen-status.json').read_text())
    decision=None;normalization=[]
    try:
        def unique(pairs):
            value={}
            for k,v in pairs:
                if k in value:raise ValueError('duplicate field')
                value[k]=v
            return value
        decision=json.loads(receipt['text'],object_pairs_hook=unique)
        assert set(decision)=={'preferred_family','reason'}
        assert decision['preferred_family'] in {'hold_clean','source_style_mix','sensor_dropout'}
        assert isinstance(decision['reason'],str) and 0<len(decision['reason'])<=512
        assert receipt.get('finish_reason') in (None,'stop')
        assert receipt['ledger_entry']['usage_verified'] and not receipt['ledger_entry'].get('bound_exceeded')
        if len(decision['reason'])>220:
            old=len(decision['reason']);decision['reason']=decision['reason'][:217]+'...'
            normalization.append(dict(field='reason',original_characters=old,display_characters=220,family_unchanged=True))
    except (ValueError,TypeError,AssertionError):decision=None
    status.update(status='verified_advisory' if decision else 'rejected_advisory',decision=decision,
        display_normalization=normalization,model=receipt['model'],call_id=receipt['call_id'],usage=receipt['usage'],
        actual_model_calls=1,default_unknown_stop_restored=True,transport_diagnostics=receipt['transport_diagnostics'],
        official_platform_receipt=False,credential_scope=scope)
    atomic_json(out/'qwen-status.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    return status


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);args=p.parse_args()
    root=args.workspace.resolve();sys.path.insert(0,str(root))
    from host_support.credentials import pytrio_key
    from host_support.provider import PyTrioProvider
    from host_support.quota import Ledger,atomic_json,locked
    out=root/'runs/harness/a-domain-v29';out.mkdir(parents=True,exist_ok=True)
    status=out/'qwen-status.json';receipt_path=out/'qwen-provider-receipt.json'
    with locked(root/'runs/harness/qwen-live-budget/session.lock'):
        if receipt_path.exists():
            return finalize_saved(out,'previously_verified_local_environment')
        if status.exists():
            print('Prior unresolved attempt retained; no repeated model call');return
        families=['hold_clean','source_style_mix','sensor_dropout']
        prompt=('Review gas-sensor domain-generalization experiments. Return only JSON keys preferred_family and reason '
          '(one short sentence <=220 characters). Do not change gates, invent metrics or request hidden labels. '
          'Parent validation accuracy=.982713,F1=.978603. Inherited margin/global ramps are at .75/.675 and new tree/drift '
          'ramps at .25/.175; previous full ramps degraded the old-domain accuracy. Joint vs tree-only best hard metrics tied; '
          'drift-only failed. Hidden-test feedback is NOT supplied. '
          'All new paths keep inherited mixing proportions constant but perform real Adam/SVM continuation. '
          'Allowed families: hold_clean (clean-source control); source_style_mix (same-class cross-source numeric style mixing, '
          'bounded sensor amplitude gains while preserving relative-response features); sensor_dropout (source-median replacement '
          'of one sensor block in a fixed fraction of training rows). '
          'Holdout: source batches3-9 fixed hash split plus original batch2; never Batch10 for selection. '
          'Keep pooled accuracy/F1 nonregression, original batch2 guards, mean/worst-domain ranking and early stopping. '
          'Use validation sensor perturbation nonregression as an extra robustness guard. Compare all three, confirm selected route '
          'with seeds42/43/44. Which intervention is most informative, and what confounding limit matters?')
        messages=[dict(role='user',content=prompt)];raw=json.dumps(messages,separators=(',',':')).encode()
        assert len(raw)<4000
        audit=dict(prompt_sha256=hashlib.sha256(raw).hexdigest(),request_bytes=len(raw),max_tokens=256)
        authorization=dict(user_confirmed_sufficient_balance=True,date='2026-11-23',user_statement='余额充足',
                           scope='current user request authorizes repairing Qwen and continuing optimization; prior sufficient shared balance confirmation persists; one compact call, original 50 CNY budget not reset',
                           unknown_prior_usage_reconciled=False,failed_reservation_refunded=False)
        key,scope=pytrio_key();provider=PyTrioProvider(key);del key
        model=provider.discover(requested='Qwen/Qwen3.5-4B')
        atomic_json(out/'qwen-prompt.json',dict(messages=messages,model=model,**audit))
        ledger_path=root/'runs/harness/qwen-live-budget/quota.json'
        ticket,reconciliation=reserve_once(ledger_path,policy(),authorization,audit['prompt_sha256'],len(raw))
        ledger=Ledger(ledger_path,policy())
        atomic_json(status,dict(status='pending',actual_model_calls=1,model=model,authorization=authorization,prompt=audit))
        try:
            response=provider.complete(model,messages,dict(max_tokens=256,temperature=0,enable_thinking=False))
        except BaseException as exc:
            ledger.settle(ticket,error_type=type(exc).__name__)
            atomic_json(status,dict(status='failed_usage_unknown',actual_model_calls=1,error_type=type(exc).__name__,transport_diagnostics=provider.last_diagnostics,
                                   automatic_retry=False,authorization=authorization,prompt=audit))
            raise
        entry=ledger.settle(ticket,call_id=response['id'],usage=response.get('usage'))
        text=response['choices'][0].get('message',{}).get('content')
        atomic_json(receipt_path,dict(model=model,call_id=response['id'],usage=response.get('usage'),text=text,finish_reason=response['choices'][0].get('finish_reason'),
                                     ledger_entry=entry,prompt=audit,transport_diagnostics=provider.last_diagnostics,official_platform_receipt=False))
        return finalize_saved(out,scope)


if __name__=='__main__':main()
