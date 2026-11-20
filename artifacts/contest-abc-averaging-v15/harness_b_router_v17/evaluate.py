import argparse
from pathlib import Path
import numpy as np
from .model import Model
from .dataset import load
from .storage import digest,write_json


def group_metrics(y,pred,unit):
    e=pred-y;return {'rmse_'+unit:float(np.sqrt(np.mean(e*e))),'mae_'+unit:float(np.mean(np.abs(e))),'bias_'+unit:float(e.mean())}


def values_for(data,pred,split,task):
    unit='cycles' if task=='C' else 'minutes';v={split+'/'+k:x for k,x in group_metrics(data['y'],pred,unit).items()}
    for group in sorted(set(data['subsets'])):
        mask=data['subsets']==group;prefix=split+('_subset/' if task=='C' else '_bearing/')+group+'/'
        v.update({prefix+k:x for k,x in group_metrics(data['y'][mask],pred[mask],unit).items()})
    if task=='C':
        mask=data['y']<=30;v.update({split+'_late_le30/'+k:x for k,x in group_metrics(data['y'][mask],pred[mask],unit).items()})
    return v


def measure(checkpoint,train,validation,task,output):
    m=Model.load(checkpoint);r={'checkpoint_sha256':digest(checkpoint),'epochs':m.meta['epochs'],'steps':m.meta['steps'],'values':{},'diagnostics':{}}
    for split,path in [('train',train),('validation',validation)]:
        data=load(path);pred=m.predict(data['x']);r['values'].update(values_for(data,pred,split,task));r[split+'_sha256']=str(data['source_sha256'])
        if split=='train':
            hidden=m.forward(m.normalized(data['x']))[0]
            r['diagnostics']['train_hidden_saturation_fraction']=float(np.mean(np.abs(hidden)>.98))
        if task=='C':
            e=pred-data['y'];r['diagnostics'][split+'_nasa_score_sum']=float(np.expm1(np.where(e<0,-e/13,e/10)).sum())
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('checkpoint','train','validation','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--task',choices=['B','C'],required=True);a=p.parse_args();measure(a.checkpoint,a.train,a.validation,a.task,a.output)
