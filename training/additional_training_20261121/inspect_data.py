"""Inspect native labeled schemas, without coercing them into A's 128 features."""
from pathlib import Path
import collections,csv,hashlib,io,json,subprocess,zipfile
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/additional-training-20261121';OUT=ROOT/'output/additional_training_20261121'
def fingerprint(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def check(x):
    assert np.isfinite(x).all()
    return dict(rows=len(x),features=x.shape[1],finite=True,unique_input_rows=len({fingerprint(r) for r in x}))
def main():
    report={}
    with zipfile.ZipFile(DATA/'raw/uci1081.zip') as z:
        r=list(csv.reader(io.StringIO(z.read('gsalc.csv').decode('utf-8-sig'))));x=np.array([a[2:] for a in r],dtype=float)
        report['uci1081']=dict(**check(x),source='https://archive.ics.uci.edu/dataset/1081/gas+sensor+array+low-concentration',labels=dict(collections.Counter(a[0] for a in r)),concentrations=dict(collections.Counter(a[1] for a in r)),A_overlap=['Ethanol','Acetone','Toluene'],sensor_count=10,timepoints_per_sensor=900,compatible_with_A128=False,license='CC BY 4.0 per UCI source page',status='native auxiliary training candidate; 45 A-overlap observations; no fabricated sensor mapping')
        np.savez_compressed(DATA/'inspected/uci1081-native.npz',x=x.reshape(90,10,900),gas=np.array([a[0] for a in r]),concentration=np.array([a[1] for a in r]))
    with zipfile.ZipFile(DATA/'raw/uci308.zip') as z:
        r=list(csv.DictReader(io.StringIO(z.read('features.csv').decode())));names=list(r[0])[7:];x=np.array([[a[n] for n in names] for a in r],dtype=float)
        report['uci308']=dict(**check(x),source='https://archive.ics.uci.edu/dataset/308/gas+sensor+array+under+flow+modulation',labels=dict(collections.Counter(a['gas'] for a in r)),batches=dict(collections.Counter(a['batch'] for a in r)),A_overlap=['Ethanol','Acetone'],sensor_count=16,features_per_sensor=27,compatible_with_A128=False,license='CC BY 4.0 per UCI source page',status='30 pure-gas A-overlap samples; mixtures and air not relabeled as pure gases')
        np.savez_compressed(DATA/'inspected/uci308-native.npz',x=x,feature_names=np.array(names),gas=np.array([a['gas'] for a in r]),batch=np.array([a['batch'] for a in r]),experiment=np.array([a['exp'] for a in r]))
    mat={}
    for name in ['board drift/data_lab_after.mat','board drift/data_lab_before.mat','tima drift/data_lab_after.mat','tima drift/data_lab_before.mat']:
        b=subprocess.check_output(['bsdtar','-xOf',str(DATA/'raw/zenodo13854443.rar'),name]);d=loadmat(io.BytesIO(b))
        x=d['dataafterdrift'] if 'after' in name else d['data'];y=(d['numlabafterdrift'] if 'after' in name else d['numlab']).reshape(-1)
        mat[name]=dict(**check(x),labels={str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))},sha256=hashlib.sha256(b).hexdigest())
    report['zenodo13854443']=dict(source='https://zenodo.org/records/13854443',files=mat,compatible_with_A128=False,license='Unconfirmed: record rights text does not identify a license',status='Not admitted: gas names/37 feature semantics and reuse license unverified; do not assume all 836 rows independent')
    report['protocol']=dict(role='candidate-training-only',added_to_official_training=0,existing_external_validation_used=False,audit_read=False,original_uci224_and_uci270='same original observations; never count as new independent data',cross_source_overlaps='No compatible 128-feature schema; raw physical sample independence cannot be established from dimension checks alone.')
    OUT.mkdir(exist_ok=True);(OUT/'inspection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:{q:v for q,v in r.items() if q in ['rows','features','labels','status']} for k,r in report.items()},ensure_ascii=False))
if __name__=='__main__':main()
