"""Download public candidate data and metadata, never existing holdouts."""
from pathlib import Path
import concurrent.futures,hashlib,json,time,urllib.request
ROOT=Path(__file__).resolve().parents[2];DEST=ROOT/'data/additional-training-20261121'
SOURCES={
 'uci1081.zip':'https://archive.ics.uci.edu/static/public/1081/gas%2Bsensor%2Barray%2Blow-concentration.zip',
 'uci308.zip':'https://archive.ics.uci.edu/static/public/308/gas%2Bsensor%2Barray%2Bunder%2Bflow%2Bmodulation.zip',
 'zenodo13854443.rar':'https://zenodo.org/records/13854443/files/E-nose%20drift%20analysis%20dataset.rar?download=1',
}
def get(item):
 name,url=item;p=DEST/'raw'/name
 if not p.exists():
  req=urllib.request.Request(url,headers={'User-Agent':'Academic-dataset-inspection/1.0'})
  with urllib.request.urlopen(req,timeout=45) as r:data=r.read(150*1024*1024)
  assert len(data)<150*1024*1024;p.write_bytes(data)
 data=p.read_bytes();return dict(file=str(p.relative_to(ROOT)),url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),md5=hashlib.md5(data).hexdigest())
if __name__=='__main__':
 results=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for result in pool.map(get,SOURCES.items()):results.append(result);print(json.dumps(result),flush=True)
 (DEST/'download-manifest.json').write_text(json.dumps(results,indent=2)+'\n')
