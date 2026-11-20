"""Download a fixed device-stratified sample from a pinned public FEMTO mirror."""
from pathlib import Path
import concurrent.futures,hashlib,json,time
import numpy as np
import requests
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'data/external-validation-20261120';EVIDENCE=ROOT/'output/external_validation_20261120'
tree=json.loads((EVIDENCE/'FEMTO-mirror-tree.json').read_text());assert tree['truncated'] is False
groups={}
for item in tree['tree']:
 if '/acc_' in item['path'] and item['type']=='blob':groups.setdefault(item['path'].split('/')[1],[]).append(item)
selected=[];counts={}
for group,items in sorted(groups.items()):
 items.sort(key=lambda x:x['path']);numbers=[int(Path(i['path']).stem.split('_')[1]) for i in items]
 assert numbers==list(range(1,len(items)+1));counts[group]=len(items)
 for index in np.unique(np.linspace(0,len(items)-1,120).round().astype(int)):
  selected.append(dict(items[index],bearing=group,snapshot=int(index)+1,total_snapshots=len(items)))
manifest=dict(repository='Delta-R/phm-ieee-2012-data-challenge-dataset',commit=tree['sha'],source='FEMTO original Learning_set only',
 sample_rule='120 equally spaced snapshot indices per complete bearing, including endpoints; fixed before model evaluation',
 complete_sequence_counts=counts,files=selected)
(OUT/'FEMTO-sampling-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def blob(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def fetch(item):
 path=OUT/'raw/FEMTO'/item['path'];path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() and blob(path.read_bytes())==item['sha']:return
 url=f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['commit']}/{item['path']}"
 for attempt in range(4):
  try:
   r=requests.get(url,timeout=30);r.raise_for_status();data=r.content
   assert len(data)==item['size'] and blob(data)==item['sha'],'Mirror object integrity mismatch'
   path.write_bytes(data);return
  except Exception:
   if attempt==3:raise
   time.sleep(1+attempt)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for count,_ in enumerate(pool.map(fetch,selected),1):
  if count%60==0:print('verified',count,'of',len(selected),flush=True)
print('COMPLETE',counts,flush=True)
