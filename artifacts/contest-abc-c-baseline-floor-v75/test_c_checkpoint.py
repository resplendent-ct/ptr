import copy,io,json,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
from harness_c_v6.model import Model
import c_checkpoint

class PackedCheckpointTests(unittest.TestCase):
 def test_oversized_array_header_is_rejected_before_allocation(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'model.npz';self.model.save(path)
   with zipfile.ZipFile(path) as z:files={n:z.read(n) for n in z.namelist()}
   buffer=io.BytesIO();np.lib.format.write_array_header_1_0(buffer,dict(descr='|u1',fortran_order=False,shape=(10**12,)))
   files['numeric.npy']=buffer.getvalue()+b'x';bad=Path(directory)/'bad.npz'
   with zipfile.ZipFile(bad,'w') as z:
    for name,data in files.items():z.writestr(name,data)
   with self.assertRaises(ValueError):Model.load(bad)
 @classmethod
 def setUpClass(cls):
  from test_source_robust_native import RobustNativeTests
  RobustNativeTests.setUpClass();cls.model=copy.deepcopy(RobustNativeTests.model);cls.x=RobustNativeTests.x
 def test_roundtrip_preserves_all_state_and_deterministic_bytes(self):
  with tempfile.TemporaryDirectory() as directory:
   first=Path(directory)/'first.npz';second=Path(directory)/'second.npz';self.model.save(first);loaded=Model.load(first);loaded.save(second)
   self.assertEqual(first.read_bytes(),second.read_bytes());self.assertEqual(self.model.meta,loaded.meta)
   for group in ('params','first','second'):
    for k,v in getattr(self.model,group).items():np.testing.assert_array_equal(v,getattr(loaded,group)[k])
   np.testing.assert_array_equal(self.model.predict(self.x),loaded.predict(self.x))
   before=loaded.first['w1'].copy();loaded.params['w1']+=1
   np.testing.assert_array_equal(loaded.first['w1'],before)
 def test_bad_layout_and_numeric_state_are_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   original=Path(directory)/'original.npz';self.model.save(original)
   with np.load(original,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
   layout=json.loads(arrays['layout'].item());mutations=[]
   for mode in ('offset','duplicate','trailing','nan','missing','forest'):
    changed={k:v.copy() for k,v in arrays.items()};l=copy.deepcopy(layout)
    if mode=='offset':l['tensors'][0]['offset']=8
    elif mode=='duplicate':l['tensors'][1]['name']=l['tensors'][0]['name']
    elif mode=='trailing':changed['numeric']=np.r_[changed['numeric'],np.uint8(0)]
    elif mode=='nan':changed['numeric'][:8]=np.array([np.nan],dtype='<f8').view(np.uint8)
    elif mode=='missing':l['tensors'][0]['name']='unexpected_tensor'
    elif mode=='forest':l['forests'][0]['count']=1000000
    changed['layout']=np.array(json.dumps(l).encode());path=Path(directory)/(mode+'.npz');np.savez(path,**changed)
    with self.assertRaises(ValueError,msg=mode):Model.load(path)

if __name__=='__main__':unittest.main()
