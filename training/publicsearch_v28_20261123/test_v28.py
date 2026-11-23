import copy,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import run as s
import qwen_advisory as q
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from host_support.quota import Ledger,Policy,QuotaError,atomic_json
from a_source_curriculum import routes


class V28Tests(unittest.TestCase):
    def test_cfo_receives_flattened_config_when_last_initial_candidate_loses(self):
        from flaml import CFO,tune
        from optimize_a import cfo_feedback
        names=['joint','pair','drift']
        cfo=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
                points_to_evaluate=[{'route':k} for k in names],low_cost_partial_config={'route':'drift'},
                cat_hp_cost={'route':[2.,2.,1.]},cost_attr='time_total_s')
        measured=[]
        for i,loss in enumerate([-.8,-.8,-.5]):
            config=cfo.suggest(str(i));measured.append(config['route'])
            cfo.on_trial_complete(str(i),cfo_feedback(config,loss,1.))
        self.assertEqual(set(measured),set(names))

    def test_source_support_and_inherited_corrections_change_available_mechanisms(self):
        m=SimpleNamespace(meta={});data={'y':s.np.arange(3000)%6}
        base=dict(source_gas_pairs={'enabled':True},gas_conditional_drift={'strength':.7},gas_ethylene_drift={'strength':.7})
        original=copy.deepcopy(base)
        self.assertEqual(len(routes(m,data,base)),3)
        self.assertFalse(routes(m,{'y':s.np.zeros(3000)},base))
        m.meta={'source_gas_pairs':{'steps':2},'gas_conditional_drift':{'steps':2}}
        r=routes(m,None,base)
        self.assertEqual(set(r),{'source_pairs_continue_early'})
        self.assertEqual(m.meta['source_gas_pairs']['steps'],2)
        self.assertEqual(base,original)

    def test_bank_only_checkpoint_resumes_without_fitting_unsupported_drift_heads(self):
        root=Path(__file__).resolve().parents[4]
        m=s.app.backend('A').load(root/'runs/harness/a-generalization-v28/A/screen-source_pairs_isolated_early-42/checkpoint.npz')
        plans=s.app.plans_for('A',m,None)
        self.assertEqual(set(plans),{'source_pairs_continue_early'})
        self.assertNotIn('gas_conditional_drift',next(iter(plans.values())))
        self.assertNotIn('gas_ethylene_drift',next(iter(plans.values())))
        self.assertTrue(m.meta['source_gas_pairs'])

    def test_unknown_request_is_never_refunded_or_marked_verified_by_authorization(self):
        p=Policy(enabled=True,max_calls=6,max_output_tokens_per_call=512)
        root=Path(__file__).resolve().parents[4]/'runs/harness/a-generalization-v28-tests';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path=Path(tmp)/'quota.json';ledger=Ledger(path,p)
            old=ledger.reserve('failed-prior','old',10,192);ledger.settle(old,error_type='TestFailure')
            previous=ledger._read()['entries'][0].copy()
            with self.assertRaises(QuotaError):ledger.require_capacity('new')
            ticket,_=q.reserve_once(path,p,{'user_confirmed_sufficient_balance':True},'new',100)
            current=ledger._read()
            self.assertEqual(current['entries'][0],previous)
            self.assertEqual(current['policy_sha256'],ledger.policy_hash)
            self.assertEqual(current['entries'][1]['reservation_id'],ticket)
            ledger.settle(ticket,error_type='SecondFailure')
            with self.assertRaises(QuotaError):ledger.require_capacity('later')
            self.assertEqual(ledger.snapshot()['charged_output_tokens'],448)

    def test_failed_exception_reservation_restores_default_stop_policy(self):
        p=Policy(enabled=True,max_calls=1,max_output_tokens_per_call=512)
        root=Path(__file__).resolve().parents[4]/'runs/harness/a-generalization-v28-tests';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path=Path(tmp)/'quota.json';ledger=Ledger(path,p)
            old=ledger.reserve('failed-prior','old',10,192);ledger.settle(old,error_type='TestFailure')
            with self.assertRaises(QuotaError):q.reserve_once(path,p,{'user_confirmed_sufficient_balance':True},'new',100)
            self.assertEqual(ledger._read()['policy_sha256'],ledger.policy_hash)
            self.assertEqual(len(ledger._read()['entries']),1)

    def test_rejected_epochs_cannot_become_eligible_upload_points(self):
        root=Path(__file__).resolve().parents[4]
        r=s.read(root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/result.json')
        self.assertEqual(r['best_epoch'],2)
        self.assertEqual([h['epoch'] for h in r['trace'] if h['newly_selected']],[2])
        self.assertEqual([h['epoch'] for h in r['trace'] if h['eligible']],[2,3])
        for h in r['trace']:
            self.assertGreater(h['update']['steps_after'],h['update']['steps_before'])
            self.assertTrue(h['update']['inherited_parameter_tensors_changed'])


if __name__=='__main__':unittest.main(verbosity=2)
