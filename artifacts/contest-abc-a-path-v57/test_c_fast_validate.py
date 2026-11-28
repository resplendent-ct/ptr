import copy,unittest
from unittest.mock import patch
import numpy as np
import source_quantile_trees as original
import c_fast_validate as fast

class FastValidationTests(unittest.TestCase):
 def setUp(self):
  self.state=dict(version=1,roots=[0,3],nodes=[[0,1,2,.5],[0,-1,-1,0.],[1,-1,-1,0.],[1,4,5,.2],[0,-1,-1,0.],[1,-1,-1,0.]],intercept=0.,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=100,fit_seed=42,optimizer='source_histogram_quantile_v1')
  self.values=np.arange(6,dtype=np.float64)
 def assert_same(self,state,values=None):
  values=self.values if values is None else values
  try:expected=original.validate(state,2,values)
  except (ValueError,TypeError,OverflowError):
   with self.assertRaises((ValueError,TypeError,OverflowError)):fast.validate(state,2,values)
  else:self.assertEqual(fast.validate(state,2,values),expected)
 def test_all_node_fields_and_link_failures_match(self):
  if fast._run is None:self.skipTest('Compiled Python validator unavailable')
  self.assert_same(self.state)
  for i in range(6):
   for j in range(4):
    for value in (True,None,'1',-2,0,1,2,5,6,10**1000,np.int64(1),float('nan'),float('inf'),.25):
     state=copy.deepcopy(self.state);state['nodes'][i][j]=value;self.assert_same(state)
  for i in range(6):
   for value in (None,[],[0],(0,-1,-1,0.)):
    state=copy.deepcopy(self.state);state['nodes'][i]=value;self.assert_same(state)
 def test_headers_roots_and_values_match_with_fallback(self):
  for roots in ([],[1],[0,0],[0,2],[0,3,6],[0,True],(0,3)):
   state=copy.deepcopy(self.state);state['roots']=roots;self.assert_same(state)
  for key in self.state:
   state=copy.deepcopy(self.state);del state[key];self.assert_same(state)
  for values in (np.zeros(5),np.zeros(6,dtype=np.float32),np.full(6,np.nan)):self.assert_same(self.state,values)
  with patch.object(fast,'_run',None):self.assert_same(self.state)
 def test_list_subclasses_use_original_semantics(self):
  class AlternateRow(list):
   def __iter__(self):return iter([0,0,0,0.])
  state=copy.deepcopy(self.state);state['nodes'][0]=AlternateRow(state['nodes'][0]);self.assert_same(state)

if __name__=='__main__':unittest.main()
