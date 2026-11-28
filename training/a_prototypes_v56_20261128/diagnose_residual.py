from residual import *
seed=541331;m,tr,va,_=dataset();splits={}
for b in range(3,5):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splits[b]=[subset(d,v) for v in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
train=dict(x=np.concatenate([tr['x']]+[splits[j][0]['x'] for j in range(3,5)]),y=np.concatenate([tr['y']]+[splits[j][0]['y'] for j in range(3,5)]));v=dict(x=np.concatenate([va['x']]+[splits[j][1]['x'] for j in range(3,5)]),y=np.concatenate([va['y']]+[splits[j][1]['y'] for j in range(3,5)]));state=fit(train['x'],train['y'],4,8);p=m.predict(train['x']);w,_=fit_residual(basis(train['x'],state,'kernel'),p,train['y'],.01,1.)
for name,d in [('validation',v),('current',splits[4][2])]:
 base=m.predict(d['x']);pred=softmax(np.log(np.maximum(base,1e-8))+basis(d['x'],state,'kernel')@w)
 print(name,'labels',np.bincount(d['y'],minlength=6).tolist(),'predold',np.bincount(base.argmax(1),minlength=6).tolist(),'prednew',np.bincount(pred.argmax(1),minlength=6).tolist())
 for c in range(6):
  idx=d['y']==c;print(c,'old',np.bincount(base[idx].argmax(1),minlength=6).tolist(),'new',np.bincount(pred[idx].argmax(1),minlength=6).tolist())
