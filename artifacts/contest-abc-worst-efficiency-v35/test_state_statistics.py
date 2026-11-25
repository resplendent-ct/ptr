import unittest,json,copy
import state_statistics as s

class StatisticsTests(unittest.TestCase):
 def test_roundtrip_aliasing_and_size(self):
  signature={'training':{'mean':list(range(128)),'covariance':[[i+j for i in range(128)] for j in range(128)]}}
  history=[{'diagnosis':{'projection_signature':signature,'label':i},'experiments':[{'diagnosis':{'projection_signature':signature}}]} for i in range(10)]
  packed=s.compact(history,retain_first=True);encoded=json.dumps(packed);self.assertLess(len(encoded),len(json.dumps(history))*.1)
  restored=s.restore(json.loads(encoded))
  for old,new in zip(history,restored):
   self.assertEqual(old['diagnosis']['projection_signature'],new['diagnosis']['projection_signature'])
   self.assertEqual(old['experiments'][0]['diagnosis']['projection_signature'],new['experiments'][0]['diagnosis']['projection_signature'])
  self.assertIs(restored[0]['diagnosis']['projection_signature'],restored[-1]['diagnosis']['projection_signature'])
 def test_corrupt_or_missing_reference_rejected(self):
  for value in ([{'signature_reference':'missing'}],[{'signature_reference':'wrong','projection_signature':{'x':1}}]):
   with self.assertRaises(ValueError):s.restore(value)
 def test_legacy_history_and_evidence(self):
  old=[{'diagnosis':{'projection_signature':{'x':[1,2]}}}]
  self.assertEqual(s.restore(copy.deepcopy(old)),old)
  evidence=s.compact(old,retain_first=False);self.assertNotIn('projection_signature',evidence[0]['diagnosis']);self.assertIn('signature_reference',evidence[0]['diagnosis'])

if __name__=='__main__':unittest.main()
