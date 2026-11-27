import copy,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import c_fast_input as fast
from input_schema import expected_values
import contest_submission as app

class CInputTests(unittest.TestCase):
 def setUp(self):
  self.model=SimpleNamespace(meta=dict(paths=list(fast.PATHS),classes=[]))
  self.rows=[dict(id=str(i),inputs=dict(sensors=[float(i+j) for j in range(21)],settings=[1,2.,3]),answer=i,meta=dict(source_subset='工况A',unit=i//8+1)) for i in range(128)]
 def test_full_arrays_groups_and_identifiers_are_exact(self):
  with patch.object(fast,'supported',return_value=False):old=app.rows_data(self.rows,self.model)
  new=app.rows_data(iter(self.rows),self.model)
  for key in old:
   if isinstance(old[key],np.ndarray):np.testing.assert_array_equal(new[key],old[key])
   else:self.assertEqual(new[key],old[key])
 def test_known_schema_read_matches_original(self):
  for row in self.rows:self.assertEqual(fast.read(row['inputs']),expected_values(row['inputs'],fast.PATHS))
 def test_unusual_valid_structure_uses_original_validator(self):
  row=copy.deepcopy(self.rows[0]);row['inputs']['empty']=[]
  self.assertIsNone(fast.read(row['inputs']))
  app.rows_data([row],self.model)
 def test_bad_values_extra_fields_and_shape_are_rejected(self):
  for value in (True,'1',None,float('nan'),float('inf')):
   row=copy.deepcopy(self.rows[0]);row['inputs']['sensors'][0]=value
   with self.assertRaises((ValueError,TypeError)):app.rows_data([row],self.model)
  for change in ('extra','length','forbidden'):
   row=copy.deepcopy(self.rows[0])
   if change=='length':row['inputs']['sensors'].pop()
   elif change=='forbidden':row['inputs']['true_rul']=0
   else:row['inputs']['extra']=0
   with self.assertRaises(ValueError):app.rows_data([row],self.model)
 def test_incomplete_or_invalid_group_metadata_stays_unavailable(self):
  row=copy.deepcopy(self.rows[0]);row['meta']['unit']=True
  self.assertFalse(app.rows_data([row],self.model)['group_membership_known'])

if __name__=='__main__':unittest.main()
