"""A bounded course keeps accepted work and guards the original parent."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bounded_courses import run


class CourseTests(unittest.TestCase):
    def exercise(self, scores, *, accepted=None, seconds=600, key='A', predictions=None, family='next'):
        accepted = accepted or [True] * len(scores)
        models = [SimpleNamespace(meta={}, score=s) for s in [100] + scores]
        for i, model in enumerate(models):
            model.predict = lambda x, i=i: np.array(predictions[i] if predictions else [10., 20.])
        calls = []
        def execute(key, parent, training, validation, plan, folder, left):
            index = len(calls); calls.append((parent.score, left))
            (folder/'checkpoint.npz').write_text(str(index+1))
            return dict(parent={'value':parent.score}, selected={'value':scores[index]},
                        best_epoch=1 if accepted[index] else 0, epochs=2, trace=[],
                        seconds=1., preparation_seconds=.1, search_complete=True)
        def plans(model):
            return {family:dict(followup_if_improved=family, short_life_tolerance=.03, short_life_mae_tolerance=.03)}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result, evidence = run(key, models[0], {}, {'x':np.zeros((2,1)), 'y':np.array([0., 500.])},
                plans(models[0])[family], family, directory, seconds,
                execute=execute, routes=plans,
                load=lambda p:models[int(p.read_text())],
                measure=lambda key,m,data:{'value':m.score},
                improves=lambda key,new,old,plan:new['value']<old['value'],
                parent_sha256='original', projection={}, diagnosis={}, round_index=1,
                plan_digest=lambda p:'plan')
            saved=(directory/'checkpoint.npz').read_text() if (directory/'checkpoint.npz').exists() else None
        return result, evidence, calls, saved

    def test_failed_followup_keeps_first_checkpoint(self):
        result, evidence, calls, saved = self.exercise([90,95], accepted=[True,False])
        self.assertEqual(saved,'1'); self.assertEqual(result['selected'],{'value':90})
        self.assertEqual([e['accepted'] for e in evidence],[True,False])
        self.assertEqual([c[0] for c in calls],[100,90])

    def test_course_never_runs_a_third_step(self):
        result, evidence, calls, saved = self.exercise([90,80,70])
        self.assertEqual(len(calls),2); self.assertEqual(saved,'2')
        self.assertEqual(result['epochs'],4); self.assertEqual(result['best_epoch'],3)
        self.assertLessEqual(calls[1][1],calls[0][1])

    def test_structural_chain_stays_bounded_and_retains_all_successes(self):
        result,evidence,calls,saved=self.exercise([90,80,70,60],family='capacity64')
        self.assertEqual(len(calls),3);self.assertEqual(saved,'3')
        self.assertEqual(result['course_max_experiments'],3)
        result,evidence,calls,saved=self.exercise(list(range(90,10,-10)),key='B',family='log_physics')
        self.assertEqual(len(calls),8);self.assertEqual(saved,'8')
        self.assertTrue(all(calls[i+1][1]<=calls[i][1] for i in range(7)))

    def test_extended_chain_does_not_compound_short_life_guard(self):
        result,evidence,calls,saved=self.exercise([90,80,70],key='B',family='log_physics',
            predictions=[[10.,490.],[10.1,495.],[10.2,497.],[10.31,499.]])
        self.assertEqual(saved,'2');self.assertFalse(evidence[-1]['accepted'])
        self.assertTrue(evidence[-1]['training']['course_parent_guard_rejected'])

    def test_rejected_structural_step_stops_remaining_chain(self):
        result,evidence,calls,saved=self.exercise([90,80,70,60],family='capacity64',accepted=[True,True,False,True])
        self.assertEqual(len(calls),3);self.assertEqual(saved,'2')

    def test_original_parent_guard_rejects_bad_followup(self):
        result, evidence, calls, saved = self.exercise([90,110])
        self.assertEqual(saved,'1')
        self.assertTrue(evidence[1]['training']['course_parent_guard_rejected'])

    def test_short_life_tolerance_cannot_compound(self):
        # Each step increases short-life RMSE by 2.5%; together exceeds 3%.
        result, evidence, calls, saved = self.exercise([90,80], key='B',
            predictions=[[10.,490.],[10.25,495.],[10.50625,499.]])
        self.assertEqual(saved,'1')
        self.assertTrue(evidence[1]['training']['course_parent_guard_rejected'])

    def test_failed_first_step_does_not_unlock_followup(self):
        result, evidence, calls, saved = self.exercise([110],accepted=[False])
        self.assertEqual(len(calls),1); self.assertIsNone(saved)
        self.assertEqual(result['best_epoch'],0); self.assertEqual(result['selected'],{'value':100})

    def test_a_residual_chain_keeps_source_bank_when_guard_rejected(self):
        result,evidence,calls,saved=self.exercise([90,95,80],family='source_pairs_joint_early',accepted=[True,False,True])
        self.assertEqual(len(calls),2);self.assertEqual(saved,'1')
        self.assertEqual(result['selected'],{'value':90})

    def test_insufficient_budget_does_not_start(self):
        result, evidence, calls, saved = self.exercise([],seconds=14)
        self.assertIsNone(result); self.assertEqual(calls,[]); self.assertIsNone(saved)


if __name__=='__main__':unittest.main()
