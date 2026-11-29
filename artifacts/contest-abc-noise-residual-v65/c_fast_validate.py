"""Optional C-only structural validation with the original Python fallback."""
import ctypes
from pathlib import Path
import numpy as np
import source_quantile_trees as trees

try:
    _library=ctypes.PyDLL(str(Path(__file__).with_name('_c_fast_native.so')))
    _run=_library.c_validate_tree_nodes
    _run.argtypes=[ctypes.py_object,ctypes.py_object,ctypes.c_int]
    _run.restype=ctypes.c_int
except (OSError,AttributeError):
    _run=None

_tree_lists=getattr(_library,'c_tree_node_lists',None) if _run is not None else None
if _tree_lists is not None:
    _tree_lists.argtypes=[ctypes.py_object]
    _tree_lists.restype=ctypes.py_object

def node_lists(tree):
    import sys
    if _tree_lists is not None and sys.byteorder=='little':
        return _tree_lists(tree.tobytes())
    return [list(row) for row in tree.tolist()]

def validate(state,input_size,values,max_nodes=20000):
    if _run is None or not isinstance(state,dict) or 'roots' not in state or 'nodes' not in state:
        return trees.validate(state,input_size,values,max_nodes)
    # Reuse all common metadata checks on a one-node forest. The full forest
    # retains the same strict types, bounds, reachability, and link checks.
    header=dict(state,nodes=[[0,-1,-1,0.]],roots=[0])
    trees.validate(header,input_size,np.zeros(1,dtype=np.float64),max_nodes)
    roots=state['roots'];nodes=state['nodes'];n=len(nodes)
    if not isinstance(roots,list) or not 1<=len(roots)<=512 or not isinstance(nodes,list) or not 1<=n<=max_nodes or any(type(v) is not int for v in roots) or roots!=sorted(set(roots)) or roots[0]!=0 or roots[-1]>=n:
        raise ValueError('Invalid tree roots')
    if values.shape!=(n,) or values.dtype!=np.float64 or not np.isfinite(values).all():
        raise ValueError('Invalid tree values')
    code=_run(roots,nodes,input_size)
    if code==-1:return trees.validate(state,input_size,values,max_nodes)
    if code:
        raise ValueError({1:'Invalid tree node',2:'Invalid tree split',3:'Unreachable tree node',4:'Invalid tree links',5:'Incomplete tree'}[code])
    return n
