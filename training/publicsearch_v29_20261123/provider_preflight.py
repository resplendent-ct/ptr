"""Read-only transport checks. Never sends a generation or training request."""
import argparse,json,sys,time,urllib.request
from pathlib import Path
from host_support.credentials import pytrio_key
from host_support.provider import PyTrioProvider,NoRedirect,BASE


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
    out=a.workspace/'runs/harness/a-domain-v29';out.mkdir(parents=True,exist_ok=True)
    key,scope=pytrio_key();assert key
    diagnostics={'credential_configured':True,'credential_scope':scope,'generation_calls':0,'checks':[]}
    start=time.monotonic();old={'transport':'urllib','path':'/api/openai/v1/models'}
    try:
        req=urllib.request.Request(BASE+'/api/openai/v1/models',headers={'Authorization':'Bearer '+key,'X-API-Key':key})
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=30) as r:
            old.update(status=r.status,content_type=r.headers.get('content-type'),content_encoding=r.headers.get('content-encoding'))
            raw=r.read(2*1024*1024+1);old['bytes']=len(raw);value=json.loads(raw);old['json_dict']=isinstance(value,dict)
    except Exception as exc:
        old.update(error_type=type(exc).__name__,reason_type=type(getattr(exc,'reason',None)).__name__)
    old['seconds']=round(time.monotonic()-start,3);diagnostics['checks'].append(old)
    provider=PyTrioProvider(key);del key
    try:
        value=provider._request('/api/openai/v1/models')
        items=value.get('data',value.get('items',[]))
        names=[r.get('id',r.get('model_id')) for r in items if isinstance(r,dict)]
        diagnostics['available_qwen']=[n for n in names if isinstance(n,str) and 'qwen' in n.lower()]
        diagnostics['httpx_json_dict']=True
    except Exception as exc:diagnostics['httpx_error']=type(exc).__name__
    diagnostics['checks'].append(provider.last_diagnostics)
    (out/'provider-preflight.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(json.dumps(diagnostics,indent=2),flush=True)


if __name__=='__main__':main()
