import io,json,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
from harness_b_router_v17.model import Model as B
from harness_c_v6.model import Model as C

class MetadataStorageTests(unittest.TestCase):
 def test_utf8_roundtrip_and_legacy_unicode_are_identical(self):
  for Model in (B,C):
   x=np.arange(12,dtype=float).reshape(3,4);y=np.arange(3.)
   m=Model('regression',['温度','b','c','d'],[],x,y,hidden=4)
   with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'new.npz';q=Path(tmp)/'legacy.npz';r=Path(tmp)/'again.npz';m.save(p);m.save(r)
    self.assertEqual(p.read_bytes(),r.read_bytes())
    with np.load(p,allow_pickle=False) as z:
     arrays={k:z[k] for k in z.files};self.assertEqual(arrays['metadata'].dtype.kind,'S')
     encoded=arrays['metadata'].item();arrays['metadata']=np.array(encoded.decode('utf-8'))
    with zipfile.ZipFile(q,'w') as z:
     for name,value in arrays.items():
      f=io.BytesIO();np.lib.format.write_array(f,value,allow_pickle=False);z.writestr(name+'.npy',f.getvalue())
    a=Model.load(p);b=Model.load(q);self.assertEqual(a.meta,b.meta)
    for name in a.params:
     np.testing.assert_array_equal(a.params[name],b.params[name]);np.testing.assert_array_equal(a.first[name],b.first[name]);np.testing.assert_array_equal(a.second[name],b.second[name])
    np.testing.assert_array_equal(a.predict(x),b.predict(x));self.assertLess(p.stat().st_size,q.stat().st_size)
 def test_corrupt_utf8_is_rejected(self):
  m=B('regression',['a','b'],[],np.zeros((3,2)),np.arange(3.),hidden=4)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'good.npz';q=Path(tmp)/'bad.npz';m.save(p)
   with zipfile.ZipFile(p) as a,zipfile.ZipFile(q,'w') as b:
    for name in a.namelist():
     value=a.read(name)
     if name=='metadata.npy':
      f=io.BytesIO();np.lib.format.write_array(f,np.array(b'\xffinvalid'),allow_pickle=False);value=f.getvalue()
     b.writestr(name,value)
   with self.assertRaises((ValueError,UnicodeError)):B.load(q)
if __name__=='__main__':unittest.main()
