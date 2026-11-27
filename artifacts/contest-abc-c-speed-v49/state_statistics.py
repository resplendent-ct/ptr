"""Lossless content deduplication of source statistics and alignment plans.

History retains one verified payload per digest. Per-round evidence references
that history; restoration materializes the exact original arrays before policy
or training consumes them. Prediction checkpoints are never modified here.
"""
import hashlib
import json

FIELDS=(('projection_signature','signature_reference'),('_input_alignment','alignment_reference'))
KEYS={key for pair in FIELDS for key in pair}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def compact(value, *, retain_first):
    seen=set();hashes={}
    def visit(x):
        if isinstance(x,list):return [visit(v) for v in x]
        if not isinstance(x,dict):return x
        result={k:visit(v) for k,v in x.items() if k not in KEYS}
        for payload,reference in FIELDS:
            item=x.get(payload)
            if item is not None:
                identity=id(item)
                if identity not in hashes:hashes[identity]=digest(item)
                hashed=hashes[identity];result[reference]=hashed
                key=(payload,hashed)
                if retain_first and key not in seen:result[payload]=item;seen.add(key)
            elif reference in x:result[reference]=x[reference]
        return result
    return visit(value)


def restore(history):
    known={}
    def collect(x):
        if isinstance(x,list):
            for v in x:collect(v)
        elif isinstance(x,dict):
            for payload,reference in FIELDS:
                if payload in x and reference in x:
                    item=x[payload];hashed=digest(item)
                    if hashed!=x[reference]:raise ValueError('State statistics digest mismatch')
                    known[(payload,hashed)]=item
            for k,v in x.items():
                if k not in KEYS:collect(v)
    collect(history)
    def resolve(x):
        if isinstance(x,list):
            for v in x:resolve(v)
        elif isinstance(x,dict):
            for payload,reference in FIELDS:
                if reference in x:
                    key=(payload,x[reference])
                    if key not in known:raise ValueError('Missing state statistics reference')
                    x[payload]=known[key]
            for k,v in list(x.items()):
                if k not in KEYS:resolve(v)
    resolve(history)
    return history
