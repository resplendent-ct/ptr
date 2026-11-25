from common import *
m,t,v=dataset('B');p=m.predict(v['x']);g,b=transform('B',t,2903,.3,m);q=m.predict(v['x']*g+b);y=v['y'];risk=(q<=120)&(p<=500)
print('paths',list(enumerate(m.meta.get('raw_paths',m.meta['paths']))))
for label,mask in [('short',y<=30),('protected_long',risk&(y>30)),('short_highpred',(y<=30)&(p>120))]:
 print(label,'n',mask.sum(),'p',np.quantile(p[mask],[0,.25,.5,.75,1]),'q',np.quantile(q[mask],[0,.25,.5,.75,1]))
print('gatecounts',risk.sum(),[(str(group),int((risk&(v['groups']==group)).sum())) for group in np.unique(v['groups'])])
