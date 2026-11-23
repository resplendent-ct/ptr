"""Research-only exact memoization of frozen C head outputs; never serialized."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib,json
import numpy as np

@contextmanager
def frozen_compensation_cache(max_bytes=64*1024*1024):
    import source_compensation as comp
    original=comp.outputs;cache=OrderedDict();stats=dict(hits=0,misses=0,bytes=0,max_bytes=max_bytes)
    def wrapped(model,x):
        # Hash every input to outputs(), including all frozen parameters and transforms.
        # Training targets, IDs, predictions and mutable backbone weights are not inputs.
        h=hashlib.sha256()
        arrays=[x,model.mean,model.scale]+[model.params[k] for k in comp.NAMES]
        for value in arrays:
            a=np.ascontiguousarray(value);h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
        metadata={k:model.meta.get(k) for k in ('feature_transform','condition_state','target_mean','target_scale','raw_paths','paths')}
        metadata['heads']=model.meta['source_compensation']['heads']
        h.update(json.dumps(metadata,sort_keys=True,separators=(',',':'),allow_nan=False).encode());key=h.digest()
        if key in cache:
            stats['hits']+=1;cache.move_to_end(key);return cache[key]
        stats['misses']+=1;result=tuple(original(model,x));size=sum(a.nbytes for a in result)
        if size<=max_bytes:
            while cache and stats['bytes']+size>max_bytes:
                old=cache.popitem(last=False)[1];stats['bytes']-=sum(a.nbytes for a in old)
            for a in result:a.flags.writeable=False
            cache[key]=result;stats['bytes']+=size
        return result
    comp.outputs=wrapped
    try:yield stats
    finally:comp.outputs=original
