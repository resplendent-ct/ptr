"""Shared input flattening, preserved from the official baseline data contract.

This module is included in every candidate; it has no task-package dependency.
"""
import json
import math
import re

FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def flatten(inputs):
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


# Only immutable input-schema structure is cached, never samples or predictions.
from functools import lru_cache


class _DifferentStructure(Exception):
    pass


@lru_cache(maxsize=16)
def _reader(paths):
    root={}
    for index,encoded in enumerate(paths):
        tokens=json.loads(encoded)
        if not isinstance(tokens,list) or len(tokens)>16:raise ValueError('Invalid schema path')
        node=root
        for kind,key in tokens:
            if kind=='key':
                if not isinstance(key,str) or re.sub(r'[^a-z0-9]','',key.lower()) in FORBIDDEN_INPUTS:raise ValueError('Invalid schema key')
            elif kind!='index' or type(key) is not int or key<0:raise ValueError('Invalid schema index')
            if None in node:raise ValueError('Conflicting schema path')
            node=node.setdefault((kind,key),{})
        if node:raise ValueError('Duplicate or conflicting schema path')
        node[None]=index
    def compile_node(node):
        if None in node:return ('number',node[None])
        kinds={kind for kind,key in node}
        if kinds=={'key'}:
            children=tuple((key,compile_node(child)) for (kind,key),child in node.items())
            return ('dict',frozenset(key for key,_ in children),children)
        if kinds=={'index'}:
            children=tuple(compile_node(node[('index',i)]) for i in range(len(node)))
            return ('list',children)
        raise ValueError('Invalid schema shape')
    return compile_node(root)


def expected_values(inputs,paths):
    """Flatten a known schema without re-encoding every path per request.

    Unusual structures use the original validator, preserving support for empty
    containers and rejecting extra numerical fields, forbidden keys and NaNs.
    """
    if not 1<=len(paths)<=4096:raise ValueError('Invalid feature count')
    reader=_reader(tuple(paths));values=[None]*len(paths)
    def visit(value,node):
        kind=node[0]
        if kind=='number':
            if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value):
                raise _DifferentStructure()
            values[node[1]]=float(value)
        elif kind=='dict':
            if not isinstance(value,dict) or value.keys()!=node[1]:raise _DifferentStructure()
            for key,child in node[2]:visit(value[key],child)
        else:
            if not isinstance(value,list) or len(value)!=len(node[1]):raise _DifferentStructure()
            for item,child in zip(value,node[1]):visit(item,child)
    try:visit(inputs,reader)
    except _DifferentStructure:
        actual,values=flatten(inputs)
        if actual!=list(paths):raise ValueError('Prediction feature mismatch')
    return values
