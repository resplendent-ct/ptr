exec(open(__file__.replace('positive_residual_screen.py','direct_adapter_all_check.py')).read().split("tr=data('noise','train')")[0])
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
tr=data('noise','train');va=data('noise','validation');state=adapter.geometry(m,tr['x']);p=m.predict(tr['x']);f,*_=adapter.inputs(m,tr['x'],state);f=np.c_[f,p/100.];vp=m.predict(va['x']);vf,use=adapter.features(m,va['x'],vp,state);use&=sr.route_indices(m,va['x'])<0
metric=lambda pred:dict(rmse=float(np.sqrt(np.mean((pred-va['y'])**2))),mae=float(np.mean(abs(pred-va['y']))),short_rmse=float(np.sqrt(np.mean((pred[va['y']<=30]-va['y'][va['y']<=30])**2))))
print('parent',metric(vp),flush=True);records=[]
for loss in ('squared_error','absolute_error'):
 with threadpool_limits(limits=1):fit=HistGradientBoostingRegressor(loss=loss,max_iter=96,max_leaf_nodes=7,max_bins=63,min_samples_leaf=60,l2_regularization=200.,learning_rate=.1,early_stopping=False,random_state=640217).fit(f,tr['y']-p)
 delta=fit.predict(vf)
 for lower in (0.,30.,60.,90.,120.):
  for amount in (.25,.5,.75,1.):
   pred=vp+amount*np.where(use&(vp>lower),np.maximum(delta,0.),0.);r=dict(loss=loss,lower=lower,amount=amount,**metric(pred));records.append(r);print(r,flush=True)
 import source_quantile_trees as trees
 forest,values=trees.export(fit);(OUT/f'positive-{loss}-fit.json').write_text(json.dumps(dict(state=state,forest=forest,values=values.tolist())))
(OUT/'positive-residual-screen.json').write_text(json.dumps(records,indent=2))
