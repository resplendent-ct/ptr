"""Lossless deduplication of large public-projection statistics in SDK state.

The first occurrence in history is the evidence source. Later records and
per-round evidence retain a content digest. No learned parameters are omitted.
"""
import hashlib
import json


def compact(value, *, retain_first):
    seen=set();hashes={}
    def visit(x):
        if isinstance(x,list):return [visit(v) for v in x]
        if not isinstance(x,dict):return x
        result={k:visit(v) for k,v in x.items() if k not in ('projection_signature','signature_reference')}
        signature=x.get('projection_signature')
        if signature is not None:
            identity=id(signature)
            if identity not in hashes:
                encoded=json.dumps(signature,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                hashes[identity]=hashlib.sha256(encoded).hexdigest()
            digest=hashes[identity];result['signature_reference']=digest
            if retain_first and digest not in seen:result['projection_signature']=signature;seen.add(digest)
        elif 'signature_reference' in x:result['signature_reference']=x['signature_reference']
        return result
    return visit(value)


def restore(history):
    known={}
    def collect(x):
        if isinstance(x,list):
            for v in x:collect(v)
        elif isinstance(x,dict):
            if 'projection_signature' in x and 'signature_reference' in x:
                signature=x['projection_signature'];digest=hashlib.sha256(json.dumps(signature,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
                if digest!=x['signature_reference']:raise ValueError('Projection statistics digest mismatch')
                known[digest]=signature
            for k,v in x.items():
                if k!='projection_signature':collect(v)
    collect(history)
    def resolve(x):
        if isinstance(x,list):
            for v in x:resolve(v)
        elif isinstance(x,dict):
            if 'signature_reference' in x:
                if x['signature_reference'] not in known:raise ValueError('Missing projection statistics reference')
                x['projection_signature']=known[x['signature_reference']]
            for k,v in list(x.items()):
                if k!='projection_signature':resolve(v)
    resolve(history)
    return history
