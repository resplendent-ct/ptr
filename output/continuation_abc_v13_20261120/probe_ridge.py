from probe import *
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
m,d=setup('B');p={s:m.predict(d[s]['x']) for s in d};out=OUT/('B-ridge'+os.environ.get('PROBE_STAGE',''));out.mkdir(exist_ok=True)
features={s:m.normalized(d[s]['x']) for s in d};records=[]
for kind in ('poly','rbf'):
 for count in ((10,20,30) if kind=='poly' else (.1,.5,1,2)):
  x=features['train'];v=features['validation']
  scale=StandardScaler().fit(x);x=scale.transform(x);v=scale.transform(v)
  if kind=='poly':
   corr=abs(x.T@(d['train']['y']-d['train']['y'].mean()));idx=np.argsort(corr)[-count:];transform=PolynomialFeatures(2)
   x=transform.fit_transform(x[:,idx]);v=transform.transform(v[:,idx])
  else:
   transform=Nystroem(gamma=count/x.shape[1],n_components=384,random_state=42);x=transform.fit_transform(x);v=transform.transform(v)
  scale=StandardScaler().fit(x);x=scale.transform(x);v=scale.transform(v)
  for alpha in (.1,1,10,100,1000,10000):
   model=Ridge(alpha=alpha).fit(x,d['train']['y']-p['train']);z=model.predict(v)
   for strength in (.25,.5,1.,1.5):
    error=np.maximum(p['validation']+strength*z,0)-d['validation']['y'];r=dict(kind=kind,count=count,alpha=alpha,strength=strength,rmse=float(np.sqrt(np.mean(error**2))),mae=float(abs(error).mean()));records.append(r)
  print(kind,count,sorted(records,key=lambda r:r['rmse'])[0],flush=True)
app.write_json(out/'results.json',records)
