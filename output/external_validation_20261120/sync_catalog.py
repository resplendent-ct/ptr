from pathlib import Path
import sys,json,importlib.util
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;DATA=ROOT/'data/external-validation-20261120'
spec=importlib.util.spec_from_file_location('transport',ROOT/'output/continuation_abc_v13_20261120/sync_swanlab_stage1.py');transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport);transport.OUT=OUT
experiments=[]
for key in 'BC':
 manifest=json.loads((DATA/key/'manifest.json').read_text());verification=json.loads((DATA/'verification.json').read_text())['results'][key]
 values={f'data/{s}_{field}':len(entry['groups']) if field=='devices' else entry['rows'] for s,entry in manifest['splits'].items() for field in ('rows','devices')}
 experiments.append(dict(name=key+'-external-validation-catalog-20261120',description='新外部带标签数据登记与接口核验；不是模型成绩。按整台设备划分，未用于训练、调参或早停。',config=dict(profile=key+'-Tuning',phase='external_data_preparation_not_model_evaluation',manifest=manifest,verification=verification,protocol=json.loads((DATA/'protocol.json').read_text()),fitted_models=0,scored_models=0,platform_submitted=False),points=[dict(step=1,values=values)]))
payload=dict(experiments=experiments);path=OUT/'swanlab/payload.json'
if '--upload' in sys.argv:
 assert json.loads(path.read_text())==payload;transport.upload(payload);transport.verify(payload)
else:transport.save(path,payload);print([(e['name'],e['points']) for e in experiments])
