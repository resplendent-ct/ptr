"""Batch10 is now disclosed development; all fits still exclude its samples."""
from common import *
from zipfile import ZipFile
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier


def raw(x,kind):
    z=np.log(np.maximum(abs(x),1e-6)).reshape(-1,16,8);s=z[:,:,2:]-z[:,:,:1]
    d=z[:,:,2:];v=d.reshape(-1,16,2,3);v=v-v.mean(3,keepdims=True)
    if kind=='log':return z.reshape(-1,128)
    if kind=='normalized':return z[:,:,1]
    if kind=='shape':return s.reshape(-1,96)
    if kind=='kinetics':return (d-d.mean(2,keepdims=True)).reshape(-1,96)
    if kind=='split_kinetics':return v.reshape(-1,96)
    if kind=='baseline_normalized':return np.concatenate([z[:,:,1:2],s+z[:,:,1:2]],2).reshape(-1,112)
    if kind=='sensor_pattern':return (z-z.mean(1,keepdims=True)).reshape(-1,128)
    if kind=='split_pattern':return np.concatenate([v.reshape(-1,96),z[:,:,1]-z[:,:,1].mean(1,keepdims=True)],1)
    if kind=='joint_invariant':return np.concatenate([s.reshape(-1,96),v.reshape(-1,96),z[:,:,1]],1)
    raise ValueError(kind)


def batch(n):
    with ZipFile(ROOT/'data/raw/gas/source.zip') as z:lines=z.read(f'Dataset/batch{n}.dat').decode().splitlines()
    x=[];y=[]
    for line in lines:
        a=line.split();x.append([float(v.split(':')[1]) for v in a[1:]]);y.append(int(a[0])-1)
    return dict(x=np.asarray(x),y=np.asarray(y))
def part(d,mask):return dict(x=d['x'][mask],y=d['y'][mask])
def cat(ds):return dict(x=np.concatenate([d['x'] for d in ds]),y=np.concatenate([d['y'] for d in ds]))
def source_split(d):
    hs=np.asarray([int(hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()[:16],16)/2**64 for x in d['x']])
    return [part(d,v) for v in [hs<.32,(hs>=.32)&(hs<.40),hs>=.40]]
def metrics(y,p):
    if p.ndim==2:p=p.argmax(1)
    cm=np.zeros((6,6),int);np.add.at(cm,(y,p),1);den=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
    return dict(accuracy=float((y==p).mean()),macro_f1=float(f1.mean()),acetaldehyde_recall=float(cm[3,3]/max(cm[3].sum(),1)),confusion=cm.tolist())
def arrays():
    cp=ROOT/read(ROOT/'output/progressive_v23_20261122/A-global/summary.json')['selected_checkpoint'];m=app.backend('A').load(cp)
    tr,_,_=dataset('A','train',m);old,_,_=dataset('A','validation',m)
    splits={b:source_split(batch(b)) for b in range(3,10)}
    return m,dict(train=cat([tr]+[v[0] for v in splits.values()]),validation=cat([old]+[v[1] for v in splits.values()]),diagnostic=cat([v[2] for v in splits.values()]),batch10=batch(10))

