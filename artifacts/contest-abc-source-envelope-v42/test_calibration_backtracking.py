import unittest,tempfile,copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import stage_recovery as sr

class Backtracking(unittest.TestCase):
 def test_interpolation_uses_only_parent_and_source_statistics(self):
  old=dict(gain=[2.,.5],offset=[1.,-1.]);target=dict(gain=[.5,2.],offset=[-1.,1.],reference={'rows':10})
  a=sr.partial_alignment(old,target,.5)
  np.testing.assert_allclose(a['gain'],[1.,1.]);np.testing.assert_array_equal(a['offset'],[0.,0.])
  self.assertEqual(target['gain'],[.5,2.]);self.assertEqual(a['reference'],target['reference'])
  with self.assertRaises(ValueError):sr.partial_alignment(old,target,0.)
 def trial(self,accepted):
  m=SimpleNamespace(meta={});plan={'_input_alignment':dict(gain=[.8],offset=[0.],reference={})};calls=[]
  def execute(key,model,t,v,p,folder,seconds,**kwargs):
   self.assertIs(model,m);calls.append(copy.deepcopy(p));i=len(calls)-1;success=accepted[i]
   if success:(folder/'checkpoint.npz').write_text(str(i))
   return dict(parent={'mae':10},selected={'mae':9 if success else 10},epochs=2,best_epoch=1 if success else 0,
               trace=[dict(epoch=1),dict(epoch=2)],seconds=1.,preparation_seconds=.1,search_complete=True,total_seconds=1.1)
  with tempfile.TemporaryDirectory() as temp:
   folder=Path(temp)
   with patch.object(sr,'_execute_alignment',side_effect=execute):
    result=sr.execute('B',m,{}, {},plan,folder,60,base=None,measure=None,load=None,write_json=lambda *a:None)
   saved=(folder/'checkpoint.npz').read_text() if (folder/'checkpoint.npz').exists() else None
  return result,calls,saved
 def test_full_success_never_runs_backtrack(self):
  result,calls,saved=self.trial([True]);self.assertEqual(len(calls),1);self.assertEqual(saved,'0')
 def test_failed_full_mapping_restarts_same_parent_and_retains_partial_success(self):
  result,calls,saved=self.trial([False,True]);self.assertEqual(len(calls),2);self.assertEqual(saved,'1')
  self.assertEqual(result['epochs'],4);self.assertEqual(result['best_epoch'],3)
  self.assertEqual(result['calibration_backtracking']['selected_fraction'],.5)
  self.assertEqual([x['epoch'] for x in result['trace']],[1,2,3,4])
 def test_all_failures_are_bounded_and_keep_parent(self):
  result,calls,saved=self.trial([False,False,False]);self.assertEqual(len(calls),3);self.assertIsNone(saved)
  self.assertEqual(result['best_epoch'],0);self.assertEqual(result['selected'],{'mae':10});self.assertEqual(result['epochs'],6)

if __name__=='__main__':unittest.main()
