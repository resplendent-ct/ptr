from pathlib import Path
import shutil,json,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38';OLD=ROOT/'artifacts/contest-abc-score-aligned-v37'
assert 'CONFIRMED C confirm2 gradual' in (OUT/'confirm-C.log').read_text()
freeze=json.loads((OUT/'confirmation-freeze.json').read_text());assert all(hashlib.sha256((SRC/f).read_bytes()).hexdigest()==h for f,h in freeze['source'].items())
archive=ROOT/'training/recovery_qwen_v38_20261125/rejected-floor-source';archive.mkdir()
for name in ('stage_recovery.py','test_source_risk_floor.py'):
 shutil.copy2(SRC/name,archive/name)
shutil.copy2(OUT/'confirmation-freeze.json',OUT/'rejected-floor-freeze.json')
shutil.copy2(OLD/'stage_recovery.py',SRC/'stage_recovery.py');(SRC/'test_source_risk_floor.py').unlink()
p=SRC/'adaptive_policy.py';s=p.read_text();needle="        result['continuation_policy']['route_evidence']={name:{k:v for k,v in policy.get('route_evidence',{}).get(name,{}).items() if k in ('trials','failures','gain_per_second')} for name in offered}\n"
assert s.count(needle)==1
s=s.replace(needle,needle+"        if 'sensor_recalibration' in result['plans']:\n            result['plans']['sensor_recalibration'].update(strategy='source_only_affine_recalibration_then_inherited_adam',input_update='Correct matched-source gain/offset before ordinary gradient routes; learning_rate controls only backbone.')\n            result['continuation_policy']['recommended_first_probe']='sensor_recalibration'\n")
p.write_text(s)
production={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*.py') if '__pycache__' not in p.parts}
(OUT/'final-predictor-decision.json').write_text(json.dumps(dict(floor_candidate_rejected=True,reason='B confirm2 gradual worst MAE increased from137.339391 to303.0705; preregistered no-regression criterion failed',final_stage_recovery_sha256=hashlib.sha256((SRC/'stage_recovery.py').read_bytes()).hexdigest(),v37_stage_recovery_sha256=hashlib.sha256((OLD/'stage_recovery.py').read_bytes()).hexdigest(),prediction_algorithm='v37 unchanged',prompt_change='Expose calibration input update and recommended first probe; no route or promotion gate forced',original_confirmation_describes_rejected_floor=True),indent=2))
print('Final predictor restored to v37; truthful calibration description installed')
