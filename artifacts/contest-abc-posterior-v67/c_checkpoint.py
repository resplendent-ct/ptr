"""Compact numeric C checkpoints; no executable object deserialization."""
import gc,io,json,math,zipfile
from pathlib import Path
import numpy as np

TREE=np.dtype([('feature','<i4'),('left','<i4'),('right','<i4'),('threshold','<f8')],align=False)
FILES={'metadata.npy','layout.npy','numeric.npy'}
MARKER='__c_numeric_tree_nodes__'

def save(model,path):
    chunks=[];layout=dict(version=1,tensors=[],forests=[]);position=0
    def append(data):
        nonlocal position
        offset=position;chunks.append(data);position+=len(data);return offset
    tensors={**model.params,**{'adam_first_'+k:v for k,v in model.first.items()},**{'adam_second_'+k:v for k,v in model.second.items()},'mean':model.mean,'scale':model.scale}
    for name,value in sorted(tensors.items()):
        data=np.asarray(value,dtype='<f8').tobytes()
        layout['tensors'].append(dict(name=name,shape=list(value.shape),offset=append(data)))
    def encode(value):
        if isinstance(value,dict):
            if set(value)=={'roots','nodes','intercept'}:
                matrix=np.asarray(value['nodes']);nodes=np.empty(len(matrix),dtype=TREE)
                for i,name in enumerate(TREE.names):nodes[name]=matrix[:,i]
                index=len(layout['forests']);layout['forests'].append(dict(offset=append(nodes.tobytes()),count=len(nodes)))
                return dict(roots=value['roots'],nodes={MARKER:index},intercept=value['intercept'])
            return {k:encode(value[k]) for k in sorted(value)}
        if isinstance(value,list):return [encode(v) for v in value]
        return value
    metadata=encode(model.meta)
    arrays=dict(metadata=np.array(json.dumps(metadata,sort_keys=True,separators=(',',':'),allow_nan=False).encode()),layout=np.array(json.dumps(layout,sort_keys=True,separators=(',',':')).encode()),numeric=np.frombuffer(b''.join(chunks),dtype=np.uint8))
    with Path(path).open('xb') as stream,zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED) as archive:
        for name,value in sorted(arrays.items()):
            buffer=io.BytesIO();np.lib.format.write_array(buffer,value,allow_pickle=False)
            info=zipfile.ZipInfo(name+'.npy',date_time=(1980,1,1,0,0,0));info.external_attr=0o600<<16
            archive.writestr(info,buffer.getvalue())

def load(archive):
    arrays={}
    for name in FILES:
        raw=archive.read(name);stream=io.BytesIO(raw);version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:raise ValueError('Unsupported packed array header')
        if fortran or dtype.hasobject or math.prod(shape)*dtype.itemsize!=len(raw)-stream.tell():raise ValueError('Invalid packed array size')
        if name=='numeric.npy':
            if len(shape)!=1 or dtype!=np.uint8:raise ValueError('Invalid numeric payload')
        elif shape or dtype.kind!='S':raise ValueError('Invalid packed document payload')
        arrays[name[:-4]]=np.frombuffer(raw,dtype=dtype,offset=stream.tell()).reshape(shape).copy()
    def document(name,**options):
        value=arrays[name]
        if value.ndim!=0 or value.dtype.kind!='S':raise ValueError('Invalid packed checkpoint document')
        return json.loads(value.item().decode('utf-8'),**options)
    layout=document('layout');data=arrays['numeric']
    if data.ndim!=1 or data.dtype!=np.uint8 or not isinstance(layout,dict) or set(layout)!={'version','tensors','forests'} or type(layout['version']) is not int or layout['version']!=1:raise ValueError('Invalid packed checkpoint layout')
    if not isinstance(layout['tensors'],list) or not 1<=len(layout['tensors'])<=100 or not isinstance(layout['forests'],list) or len(layout['forests'])>32:raise ValueError('Invalid packed checkpoint entries')
    cursor=0;tensors={};forests=[]
    def read(entry,count,dtype,shape):
        nonlocal cursor
        if type(entry['offset']) is not int or entry['offset']!=cursor:raise ValueError('Invalid packed checkpoint offset')
        end=cursor+count*dtype.itemsize
        if end>len(data):raise ValueError('Truncated packed checkpoint')
        result=np.frombuffer(data,dtype=dtype,count=count,offset=cursor).reshape(shape);cursor=end;return result
    for entry in layout['tensors']:
        if not isinstance(entry,dict) or set(entry)!={'name','shape','offset'} or not isinstance(entry['name'],str) or entry['name'] in tensors:raise ValueError('Invalid packed tensor entry')
        shape=entry['shape']
        if not isinstance(shape,list) or not 1<=len(shape)<=2 or any(type(n) is not int or n<1 for n in shape):raise ValueError('Invalid packed tensor shape')
        tensors[entry['name']]=read(entry,math.prod(shape),np.dtype('<f8'),shape)
    for entry in layout['forests']:
        if not isinstance(entry,dict) or set(entry)!={'offset','count'} or type(entry['count']) is not int or not 1<=entry['count']<=65536:raise ValueError('Invalid packed forest entry')
        forests.append(read(entry,entry['count'],TREE,(entry['count'],)))
    if cursor!=len(data):raise ValueError('Trailing packed checkpoint bytes')
    tables={}
    def decode(value):
        if MARKER in value:
            index=value[MARKER]
            if set(value)!={MARKER} or type(index) is not int or not 0<=index<len(forests):raise ValueError('Invalid packed forest reference')
            from c_fast_validate import node_lists
            tree=forests[index];rows=node_lists(tree)
            table=np.column_stack([tree[name] for name in TREE.names])
            tables[id(rows)]=(rows,table)
            return rows
        return value
    enabled=gc.isenabled()
    if enabled:gc.disable()
    try:return document('metadata',object_hook=decode),tensors,tables
    finally:
        if enabled:gc.enable()
