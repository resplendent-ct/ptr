"""Durable pre-call reservations. This ledger is NOT the platform balance.

Calls/output reservations are hard local caps. Total tokens are observed from
host usage; SDK docs do not expose the host's added prompt token count in advance.
Money caps therefore require an explicitly supplied trusted prompt bound and
prices. Unknown/malformed usage stops further calls by default, without refunds.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid

class QuotaError(RuntimeError):pass

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.quota-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

@contextmanager
def locked(path):
    """OS releases the lock on process death; pending reservations remain spent."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0,2)
        if not f.tell():f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

@dataclass(frozen=True)
class Policy:
    enabled:bool=False
    max_calls:int=10
    max_calls_per_round:int=1
    max_output_tokens_per_call:int=512
    max_output_tokens_total:int=5120
    max_observed_total_tokens:int=64000
    max_request_bytes:int=8192
    max_cost:float|None=None
    input_cost_per_million:float|None=None
    output_cost_per_million:float|None=None
    currency:str|None=None
    trusted_prompt_tokens_per_call:int|None=None
    stop_on_unknown_usage:bool=True

    def __post_init__(self):
        for name in ('max_calls','max_calls_per_round','max_output_tokens_per_call','max_output_tokens_total','max_observed_total_tokens','max_request_bytes'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:raise ValueError('invalid '+name)
        if type(self.enabled) is not bool or type(self.stop_on_unknown_usage) is not bool:raise ValueError('invalid flag')
        for name in ('max_cost','input_cost_per_million','output_cost_per_million'):
            v=getattr(self,name)
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<0):raise ValueError('invalid '+name)
        bound=self.trusted_prompt_tokens_per_call
        if bound is not None and (type(bound) is not int or bound<=0):raise ValueError('invalid prompt bound')
        if self.max_cost is not None and (bound is None or self.input_cost_per_million is None or self.output_cost_per_million is None or not self.currency):
            raise ValueError('money cap needs trusted total prompt bound, both rates and currency; SDK does not provide these')

    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text(encoding='utf-8')))

class Ledger:
    def __init__(self,path,policy):
        self.path=Path(path);self.policy=policy
        self.policy_hash=hashlib.sha256(json.dumps(asdict(policy),sort_keys=True).encode()).hexdigest()

    def _read(self):
        data=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'version':1,'policy_sha256':self.policy_hash,'entries':[]}
        if data['policy_sha256']!=self.policy_hash:raise QuotaError('budget policy changed; reconcile the existing ledger explicitly')
        return data

    def _cost(self,inputs,outputs):
        p=self.policy
        if p.input_cost_per_million is None or p.output_cost_per_million is None:return None
        return str((Decimal(inputs)*Decimal(str(p.input_cost_per_million))+Decimal(outputs)*Decimal(str(p.output_cost_per_million)))/Decimal(1000000))

    def require_capacity(self,round_key,calls=1):
        """Preflight required calls before spending CPU time."""
        p=self.policy
        if not p.enabled:raise QuotaError('Qwen disabled')
        with locked(str(self.path)+'.lock'):
            entries=self._read()['entries']
            if any(e['status']=='pending' or (p.stop_on_unknown_usage and not e.get('usage_verified')) or e.get('bound_exceeded') for e in entries):raise QuotaError('prior request requires reconciliation')
            if len(entries)+calls>p.max_calls or sum(e['round_key']==round_key for e in entries)+calls>p.max_calls_per_round:raise QuotaError('insufficient calls for this round')
            if sum(e['charged_output_tokens'] for e in entries)+calls*p.max_output_tokens_per_call>p.max_output_tokens_total:raise QuotaError('insufficient output budget')
            if sum(e.get('total_tokens',0) for e in entries)>=p.max_observed_total_tokens:raise QuotaError('observed token threshold')
            if p.max_cost is not None:
                pending=Decimal(self._cost(p.trusted_prompt_tokens_per_call,p.max_output_tokens_per_call))*calls
                if sum(Decimal(e['charged_cost']) for e in entries)+pending>Decimal(str(p.max_cost)):raise QuotaError('insufficient cost budget')

    def reserve(self,round_key,request_hash,request_bytes,output_tokens):
        p=self.policy
        if not p.enabled:raise QuotaError('Qwen disabled: no request sent')
        if type(output_tokens) is not int or not 1<=output_tokens<=p.max_output_tokens_per_call:raise QuotaError('output cap')
        if type(request_bytes) is not int or not 0<request_bytes<=p.max_request_bytes:raise QuotaError('request bytes cap')
        with locked(str(self.path)+'.lock'):
            data=self._read();entries=data['entries']
            if any(e['status']=='pending' for e in entries):raise QuotaError('unsettled request; do not repeat a possibly charged call')
            if p.stop_on_unknown_usage and any(not e.get('usage_verified') for e in entries):raise QuotaError('unknown prior usage; host reconciliation required')
            if any(e.get('bound_exceeded') for e in entries):raise QuotaError('host usage exceeded configured bound')
            if len(entries)>=p.max_calls or sum(e['round_key']==round_key for e in entries)>=p.max_calls_per_round:raise QuotaError('request count cap')
            if sum(e['charged_output_tokens'] for e in entries)+output_tokens>p.max_output_tokens_total:raise QuotaError('output token budget exhausted')
            observed=sum(e.get('total_tokens',0) for e in entries)
            if observed>=p.max_observed_total_tokens:raise QuotaError('observed token stop threshold reached')
            cost=self._cost(p.trusted_prompt_tokens_per_call or 0,output_tokens) if p.trusted_prompt_tokens_per_call else None
            if p.max_cost is not None and sum(Decimal(e['charged_cost']) for e in entries)+Decimal(cost)>Decimal(str(p.max_cost)):raise QuotaError('cost budget exhausted')
            item={'reservation_id':uuid.uuid4().hex,'round_key':round_key,'request_sha256':request_hash,'request_bytes':request_bytes,
                  'reserved_output_tokens':output_tokens,'charged_output_tokens':output_tokens,'status':'pending','usage_verified':False,
                  'charged_cost':cost,'created_at':time.time()}
            entries.append(item);atomic_json(self.path,data);return item['reservation_id']

    def settle(self,reservation_id,*,call_id=None,usage=None,error_type=None):
        with locked(str(self.path)+'.lock'):
            data=self._read();entry=next(e for e in data['entries'] if e['reservation_id']==reservation_id)
            if entry['status']!='pending':raise QuotaError('already settled')
            entry.update(status='failed' if error_type else 'completed',call_id=call_id,error_type=error_type)
            valid=isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in ('prompt_tokens','completion_tokens'))
            if valid:
                inp,out=usage['prompt_tokens'],usage['completion_tokens'];total=usage.get('total_tokens',inp+out)
                valid=type(total) is int and total==inp+out
            if valid:
                entry.update(usage_verified=True,prompt_tokens=inp,completion_tokens=out,total_tokens=total,charged_output_tokens=out)
                cost=self._cost(inp,out)
                if cost is not None:entry['charged_cost']=cost
                entry['bound_exceeded']=out>entry['reserved_output_tokens'] or bool(self.policy.trusted_prompt_tokens_per_call and inp>self.policy.trusted_prompt_tokens_per_call)
            # Failure/unknown usage retains the entire reservation and is never free.
            atomic_json(self.path,data);return entry

    def snapshot(self):
        with locked(str(self.path)+'.lock'):
            data=self._read();entries=data['entries']
            return {'scope':'this persisted ledger, not platform balance','calls':len(entries),
                    'verified_calls':sum(bool(e.get('usage_verified')) for e in entries),
                    'charged_output_tokens':sum(e['charged_output_tokens'] for e in entries),
                    'observed_total_tokens':sum(e.get('total_tokens',0) for e in entries),
                    'charged_cost':str(sum(Decimal(e['charged_cost']) for e in entries)) if entries and all(e.get('charged_cost') is not None for e in entries) else None,
                    'currency':self.policy.currency,'entries':entries}
