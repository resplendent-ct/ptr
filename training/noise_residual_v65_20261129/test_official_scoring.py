import unittest
from official_scoring import package,recovery,stability,resources,total

class PublishedRules(unittest.TestCase):
    def test_negative_stage_offsets_positive_before_clip(self):
        p=package('B',[50,120],[100,100],[0,0],[],[(50,50)])
        self.assertAlmostEqual(p['performance'],2.25)
        self.assertEqual(p['worst'],0)
    def test_package_clipping_and_resource_benefit_differ(self):
        packs={k:package(k,[.6 if k=='A' else .7 if k=='B' else 1.1],
                        [0 if k=='A' else 1],[1 if k=='A' else 0],[],[(1,1)]) for k in 'ABC'}
        self.assertAlmostEqual(total(packs)['performance'],4.5)
        self.assertAlmostEqual(resources([.6,.3,-.1],3600,0,0,0,[])['benefit'],.8/3)
        self.assertIsNone(total(packs)['total'])
    def test_recovery_uses_pre_drift_stage_and_stops_at_next_event(self):
        r=recovery('C',[45,54,49,80,100],[1,3])
        self.assertEqual([e['k'] for e in r['events']],[2,None])
        self.assertEqual(r['points'],1.25)
        self.assertEqual(recovery('A',[.9,.7,.81],[1])['events'][0]['k'],2)
        self.assertEqual(recovery('C',[50,55],[1])['points'],5)
        self.assertEqual(recovery('C',[50],[])['points'],5)
    def test_final_same_batch_retention_and_zero_denominator(self):
        self.assertEqual(stability('C',[(95,100)])['points'],5)
        self.assertEqual(stability('A',[(0,0)])['points'],5)
        self.assertEqual(stability('C',[(1,0)])['points'],5)
        self.assertAlmostEqual(stability('C',[(50,100)])['points'],5*.5/.95)
    def test_rank_ties_and_published_ten_team_example(self):
        for rank in range(1,11):
            r=resources([1,1,1],3600,0,0,0,[2.]*(rank-1)+[.5]*(10-rank))
            self.assertEqual(r['points'],5-(rank-1)//2)
        self.assertEqual(resources([1]*3,3600,0,0,0,[2,1,.5])['rank'],2.5)
        self.assertEqual(resources([1e-13]*3,3600,0,0,0,[])['points'],0)
        self.assertIsNone(resources([1]*3,3600,0,0,0,None)['points'])
    def test_unknown_events_and_zero_benefit_do_not_fabricate_scores(self):
        self.assertIsNone(recovery('C',[50,60],None)['points'])
        self.assertEqual(resources([-.1,0,.1],3600,0,0,0,None)['points'],0.)
if __name__=='__main__':unittest.main()
