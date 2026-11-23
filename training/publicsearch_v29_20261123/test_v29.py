import copy,gzip,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import httpx
import run as s
from gas_source_views import source_views,ramp_snapshot
from host_support.provider import PyTrioProvider,ProviderError
from qwen_advisory import finalize_saved


class ProviderTests(unittest.TestCase):
    def provider(self,handler):
        return PyTrioProvider('fixture-key-never-real',client=httpx.Client(transport=httpx.MockTransport(handler),follow_redirects=False))

    def test_compressed_json_and_generation_receipt(self):
        calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(200,headers={'content-encoding':'gzip','content-type':'application/json'},
                content=gzip.compress(json.dumps({'id':'test','choices':[{'message':{'content':'{}'}}]}).encode()))
        p=self.provider(handler);r=p.complete('Qwen/Qwen3.5-4B',[{'role':'user','content':'test'}],{'max_tokens':128})
        self.assertEqual(r['id'],'test');self.assertEqual(len(calls),1)
        self.assertEqual(json.loads(calls[0].content)['max_tokens'],128)

    def test_redirect_timeout_and_bad_json_never_retry_or_leak(self):
        for mode in ('redirect','timeout','json'):
            count=[]
            def handler(request):
                count.append(1)
                if mode=='redirect':return httpx.Response(307,headers={'location':'https://other.example/steal'})
                if mode=='timeout':raise httpx.ReadTimeout('fixture-key-never-real')
                return httpx.Response(200,content=b'not json fixture-key-never-real')
            p=self.provider(handler)
            with self.assertRaises(ProviderError) as caught:p._request('/api/openai/v1/chat/completions',{'a':1})
            self.assertEqual(len(count),1)
            self.assertNotIn('fixture-key-never-real',str(caught.exception)+json.dumps(p.last_diagnostics))

    def test_explanation_shortening_keeps_family_and_does_not_call_provider(self):
        root=Path(__file__).resolve().parents[4]/'runs/harness/a-domain-v29-tests';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            out=Path(folder);s.save(out/'qwen-status.json',{'authorization':{'fixture':True}})
            receipt=dict(text=json.dumps(dict(preferred_family='source_style_mix',reason='x'*225)),
                model='fixture',call_id='fixture',usage={'total_tokens':1},transport_diagnostics={},
                ledger_entry={'usage_verified':True,'bound_exceeded':False})
            s.save(out/'qwen-provider-receipt.json',receipt)
            with patch.object(PyTrioProvider,'complete',side_effect=AssertionError('unexpected model call')):
                r=finalize_saved(out,'fixture')
            self.assertEqual(r['decision']['preferred_family'],'source_style_mix')
            self.assertEqual(len(r['decision']['reason']),220)


class SourceViewTests(unittest.TestCase):
    def setUp(self):
        rng=s.np.random.default_rng(29)
        self.data=dict(x=s.np.exp(rng.normal(size=(96,128))),y=s.np.arange(96)%6)

    def test_style_preserves_labels_relative_response_source_and_bounds(self):
        before=copy.deepcopy(self.data);spec={'mode':'style_mix','probability':1.,'maximum_log_gain':.2}
        a,proof=source_views(self.data,spec,42);b,_=source_views(self.data,spec,42);c,_=source_views(self.data,spec,43)
        s.np.testing.assert_array_equal(a['x'],b['x']);self.assertFalse(s.np.array_equal(a['x'],c['x']))
        s.np.testing.assert_array_equal(self.data['x'],before['x']);s.np.testing.assert_array_equal(a['y'][96:],before['y'])
        s.np.testing.assert_array_equal(a['x'][96:].reshape(-1,16,8)[:,:,1],before['x'].reshape(-1,16,8)[:,:,1])
        self.assertLessEqual(proof['maximum_log_gain'],.2)
        self.assertFalse(proof['uses_validation']);self.assertTrue(proof['same_class_pairs'])

    def test_dropout_replaces_exactly_one_source_median_sensor(self):
        a,_=source_views(self.data,{'mode':'sensor_dropout','probability':1.},42)
        old=self.data['x'].reshape(-1,16,8);new=a['x'][96:].reshape(-1,16,8)
        changed=s.np.any(old!=new,axis=2);s.np.testing.assert_array_equal(changed.sum(1),s.np.ones(96))
        median=s.np.median(self.data['x'],axis=0).reshape(16,8)
        for i,j in zip(*s.np.where(changed)):s.np.testing.assert_array_equal(new[i,j],median[j])

    def test_held_schedules_still_perform_real_inherited_training(self):
        root=Path(__file__).resolve().parents[4];parent=root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/checkpoint.npz'
        m=s.app.backend('A').load(parent);ds,_=s.data(root,'A',m,source=True)
        ids=s.np.concatenate([s.np.flatnonzero(ds['train']['y']==c)[:8] for c in range(6)])
        d=s.subset(ds['train'],s.np.isin(s.np.arange(len(ds['train']['y'])),ids))
        before=ramp_snapshot(m);steps=m.meta['steps'];epochs=m.meta['epochs'];weights=m.params['w1'].copy()
        plan=s.app.plans_for('A',m,d)['hold_clean'];plan.update(max_epochs=1,min_epochs=1,patience=1)
        folder=root/'runs/harness/a-domain-v29-tests';folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            r=s.app.execute('A',m,d,d,plan,Path(temp),60,selector=lambda m,v:dict(score=0.,allowed=False))
        self.assertEqual(ramp_snapshot(m),before);self.assertGreater(m.meta['steps'],steps);self.assertEqual(m.meta['epochs'],epochs+1)
        self.assertFalse(s.np.array_equal(m.params['w1'],weights));self.assertEqual(r['migration_max_delta'],0.)

    def test_selective_schedule_advances_only_named_bank(self):
        root=Path(__file__).resolve().parents[4];parent=root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/checkpoint.npz'
        m=s.app.backend('A').load(parent);ds,_=s.data(root,'A',m,source=True)
        ids=s.np.concatenate([s.np.flatnonzero(ds['train']['y']==c)[:8] for c in range(6)])
        d=s.subset(ds['train'],s.np.isin(s.np.arange(len(ds['train']['y'])),ids))
        before=ramp_snapshot(m);plan=s.app.plans_for('A',m,d)['mature_pair_bank'];plan.update(max_epochs=1,min_epochs=1,patience=1)
        folder=root/'runs/harness/a-domain-v29-tests'
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            s.app.execute('A',m,d,d,plan,Path(temp),60,selector=lambda m,v:dict(score=0.,allowed=False))
        after=ramp_snapshot(m)
        self.assertEqual(after['source_gas_pairs']['steps'],before['source_gas_pairs']['steps']+1)
        for name in before:
            if name!='source_gas_pairs':self.assertEqual(after[name],before[name])


if __name__=='__main__':unittest.main(verbosity=2)
