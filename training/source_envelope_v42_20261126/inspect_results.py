import json
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'output/source_envelope_v42_20261126'
pairs=[]
for s in ('confirm1','confirm2'):
 for f in ('abrupt','gradual','recurring'):
  data=[]
  for v in ('average-recovery-v41','source-envelope-v42'):
   p=out/(v+'-B-'+s+'-'+f+'-final')/'report.json'
   if not p.exists():continue
   r=json.loads(p.read_text());a=[x['after']['mae'] for x in r['rounds']];data.append((len(a),sum(a)/len(a),max(a)))
  print(s,f,data,flush=True)
