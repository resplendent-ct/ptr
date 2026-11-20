"""External validation conversion only. Never trains, calibrates, or selects models."""
from pathlib import Path
import argparse,hashlib,io,json,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/external-validation-20261120'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def partition(group):
 # Fixed before model evaluation, preserving entire physical devices.
 if group.startswith('FEMTO-'):
  return 'validation' if group.endswith('_1') else 'audit'
 return 'validation' if int(hashlib.sha256(('ptr-external-v1|'+group).encode()).hexdigest(),16)%3==0 else 'audit'
def row_hash(x):return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
def emit(key,rows,source):
 folder=OUT/key;folder.mkdir(exist_ok=True)
 manifest=dict(task=key,source=source,fit_allowed=False,selection_allowed=False,
               grouping=('entire physical device; one bearing per operating condition per split' if key=='B' else 'entire physical device; sha256(ptr-external-v1|group) mod 3'),
               role='external diagnostic plus sealed final audit; original validation remains development set',splits={})
 for split in ('validation','audit'):
  data=[r for r in rows if partition(r['meta']['external_group'])==split]
  path=folder/(split+'.jsonl');path.write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in data))
  manifest['splits'][split]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),rows=len(data),
                               groups=sorted({r['meta']['external_group'] for r in data}),target_range=[min(r['answer'] for r in data),max(r['answer'] for r in data)])
 a=set(manifest['splits']['validation']['groups']);b=set(manifest['splits']['audit']['groups']);assert not a&b
 write(folder/'manifest.json',manifest);return manifest
def c_data():
 raw=OUT/'raw/PHM08-train.txt';x=np.loadtxt(raw);assert x.shape==(45918,26) and np.isfinite(x).all()
 assert len(np.unique(x[:,0]))==218 and np.array_equal(x[:,:2],x[:,:2].astype(int))
 # Compare numeric inputs against all locally available original CMAPSS sequences.
 fingerprints={row_hash(r[2:]) for r in x};overlap={}
 with zipfile.ZipFile(ROOT/'data/raw/cmapss/source.zip') as z:
  for name in z.namelist():
   if name.startswith(('train_FD','test_FD')) and name.endswith('.txt'):
    old=np.loadtxt(io.BytesIO(z.read(name)));overlap[name]=sum(row_hash(r[2:]) in fingerprints for r in old)
 assert len(overlap)==8 and not any(overlap.values()),'Source overlap requires quarantine'
 rows=[]
 for unit in map(int,np.unique(x[:,0])):
  values=x[x[:,0]==unit];cycles=values[:,1].astype(int)
  assert np.array_equal(cycles,np.arange(1,len(cycles)+1))
  group='PHM08-engine-'+str(unit)
  for r in values:
   cycle=int(r[1]);rows.append(dict(id=f'external-C-phm08-{unit}-{cycle}',
    inputs=dict(settings=r[2:5].tolist(),sensors=r[5:].tolist()),answer=int(cycles[-1]-cycle),
    meta=dict(source_dataset='NASA-PHM08',source_subset='PHM08',source_split='original_train_run_to_failure',unit=unit,cycle=cycle,window_size=1,external_group=group,
              label_method='last complete observed cycle minus current cycle; no clipping')))
 source=dict(title='NASA PHM08 full run-to-failure training trajectories',
  official_page='https://data.nasa.gov/dataset/phm-2008-challenge',
  download_mirror='https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/PHM08/train.txt',
  official_download_status='Direct NASA endpoint SSL connection failed; explicitly documented research mirror used',
  raw_sha256=sha(raw),input_features=24,label_unit='cycles',labels='derived from complete failure trajectories, not unavailable challenge test labels',
  exact_numeric_input_overlap=overlap,interpretation='Independent recorded trajectories, same simulator family; no hidden platform claim')
 result=emit('C',rows,source);print(json.dumps({s:{k:v for k,v in a.items() if k!='groups'} for s,a in result['splits'].items()},indent=2))
def vibration_features(values):
 """Same 17 physical statistics per channel; verified against official public rows."""
 if values.ndim!=2 or values.shape[1]!=2 or not np.isfinite(values).all():raise ValueError('Invalid two-channel window')
 out={};eps=1e-12;freq=np.fft.rfftfreq(len(values),1/25600.)
 for name,x in zip(('horizontal','vertical'),values.T):
  centered=x-x.mean();std=x.std();rms=np.sqrt(np.mean(x*x));absolute=np.mean(abs(x));peak=np.max(abs(x))
  power=(abs(np.fft.rfft(centered))/len(x))**2;pv=power.var()
  out[name]=dict(rms=float(rms),peak=float(peak),peak_to_peak=float(np.ptp(x)),mean_abs=float(absolute),
   kurtosis=float(np.mean(centered**4)/std**4) if std>eps else 0.,skewness=float(np.mean(centered**3)/std**3) if std>eps else 0.,
   crest_factor=float(peak/max(rms,eps)),shape_factor=float(rms/max(absolute,eps)),impulse_factor=float(peak/max(absolute,eps)),margin_factor=float(peak/max(np.mean(np.sqrt(abs(x)))**2,eps)),
   spectral_centroid=float((freq*power).sum()/power.sum()) if power.sum()>eps else 0.,spectral_rms=float(np.sqrt(power.mean())),
   spectral_kurtosis=float(np.mean((power-power.mean())**4)/pv**2) if pv>eps**2 else 0.,dominant_freq=float(freq[power.argmax()]),
   band1_energy_0_2k=float(power[(freq>=0)&(freq<2000)].sum()),band2_energy_2k_6k=float(power[(freq>=2000)&(freq<6000)].sum()),band3_energy_6k_12k=float(power[(freq>=6000)&(freq<=12800)].sum()))
 return dict(features=out)
def verify_b_formula():
 checks=[]
 path=ROOT/'cpu-b-rul-20261110-v1/public/train.jsonl'
 with path.open() as f:
  for index,line in enumerate(f):
   if index not in (0,122,123,7029):continue
   row=json.loads(line);src=ROOT/'data/raw/xjtu_sy/extracted'/row['meta']['source'];x=np.loadtxt(src,delimiter=',',skiprows=1)
   actual=vibration_features(x)['features'];maximum=0.
   for channel,stats in row['inputs']['features'].items():
    assert set(stats)==set(actual[channel])
    for key,target in stats.items():
     value=actual[channel][key];assert np.isclose(value,target,rtol=1e-10,atol=1e-10),(index,channel,key,value,target)
     maximum=max(maximum,abs(value-target))
   checks.append(dict(public_row=index,max_absolute_error=maximum))
 assert len(checks)==4
 write(OUT/'B-feature-formula-verification.json',checks);print(checks)
def b_data():
 sampling=json.loads((OUT/'FEMTO-sampling-manifest.json').read_text());assert len(sampling['files'])==720
 rows=[];clock={};seen=set();schema=None
 for item in sampling['files']:
  raw=OUT/'raw/FEMTO'/item['path'];data=raw.read_bytes()
  assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['sha']
  text=data.decode('ascii');values=np.loadtxt(io.StringIO(text),delimiter=';' if ';' in text.splitlines()[0] else ',')
  assert values.shape==(2560,6) and np.isfinite(values).all()
  bearing=item['bearing'];number=item['snapshot'];group='FEMTO-'+bearing
  # Column order is documented in original challenge Table 2 (page 7).
  inputs=vibration_features(values[:,4:6]);identity=json.dumps(inputs,sort_keys=True,separators=(',',':'));assert identity not in seen;seen.add(identity)
  stamp=float(values[0,0]*3600+values[0,1]*60+values[0,2]+values[0,3]/1e6);clock.setdefault(bearing,[]).append((number,stamp))
  rows.append(dict(id=f'external-B-femto-{bearing}-{number}',inputs=inputs,answer=(item['total_snapshots']-number)/6.,
   meta=dict(source_dataset='FEMTO-PRONOSTIA',bearing=group,snapshot=number,external_group=group,source=item['path'],
             label_method='remaining snapshots in complete Learning_set sequence times 10 seconds / 60; final observed snapshot is zero',
             sample_rate_hz=25600,window_samples=2560,snapshot_interval_seconds=10)))
 clock_checks={}
 for bearing,pairs in clock.items():
  pairs.sort();numbers=np.array([n for n,t in pairs]);times=np.array([t for n,t in pairs]);times=np.unwrap(times,period=86400)
  drift=(times-times[0])-(numbers-numbers[0])*10
  clock_checks[bearing]=dict(max_clock_grid_deviation_seconds=float(abs(drift).max()),first_snapshot=int(numbers[0]),last_snapshot=int(numbers[-1]))
  assert abs(drift).max()<2.,'Acquisition timestamps disagree with documented interval'
 # Compare resulting features directly with both official public splits.
 existing=set()
 for split in ('train','validation'):
  with (ROOT/'cpu-b-rul-20261110-v1/public'/(split+'.jsonl')).open() as f:
   for line in f:existing.add(json.dumps(json.loads(line)['inputs'],sort_keys=True,separators=(',',':')))
 assert not seen&existing
 source=dict(title='FEMTO / PRONOSTIA complete Learning_set, fixed 120 snapshots per bearing',
  official_page='https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/',
  publication='https://publiweb.femto-st.fr/tntnet/entries/1528/documents/author/data',
  mirror_repository=sampling['repository'],mirror_commit=sampling['commit'],sampling_manifest_sha256=sha(OUT/'FEMTO-sampling-manifest.json'),
  source_file_integrity='Every downloaded CSV matches its pinned Git blob SHA-1',
  labels='Derived from complete observed failure trajectory, not arbitrary healthy/fault labels',label_unit='minutes',input_features=34,
  exact_public_input_overlap=0,clock_checks=clock_checks,
  compatibility_limit='FEMTO uses 0.1-second windows versus XJTU 1.28-second windows; same 25.6 kHz and formulas, but spectral moments are window-length-sensitive. This is a cross-rig stress test, not identical-distribution validation.',
  raw_redistribution='Not bundled into competition artifact or source repository; reproducible download manifest provided')
 result=emit('B',rows,source);print({s:dict(rows=a['rows'],devices=len(a['groups'])) for s,a in result['splits'].items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('task',choices=['C','B','B-formula']);a=p.parse_args()
 {'C':c_data,'B':b_data,'B-formula':verify_b_formula}[a.task]()
