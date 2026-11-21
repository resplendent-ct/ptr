"""Verified public JSONL to immutable numeric cache, with explicit split boundaries."""
import json
from pathlib import Path
import numpy as np
from .data import read_dataset,json_value
from .storage import digest


def cache(source,destination,task,paths):
    data=read_dataset(source,'regression',[],paths)
    meta=[json_value(line)['meta'] for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    if task=='C':
        groups=[r['source_subset'].lower()+':'+str(r['unit']) for r in meta];subsets=[r['source_subset'].lower() for r in meta]
    else:groups=[r['bearing'] for r in meta];subsets=groups
    np.savez(destination,x=data['x'],y=data['y'],groups=np.asarray(groups),subsets=np.asarray(subsets),
             paths=np.asarray(data['paths']),source_sha256=np.array(data['sha256']))
    return {'rows':len(data['y']),'source_sha256':data['sha256'],'cache_sha256':digest(destination),'groups':sorted(set(groups))}


def load(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
