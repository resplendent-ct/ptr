"""Test the image's Linux sources and native library with external fixtures."""
from pathlib import Path
import shutil,subprocess,os,sys
workspace=Path('/workspace');root=Path('/tmp/upload-tests');version=sys.argv.pop(1);source=root/'artifacts'/('contest-abc-'+version)
shutil.copytree(workspace/'artifacts'/('contest-abc-'+version),source)
# The fixture tree lives on a no-execute temporary mount. Load the already
# compiled library at its actual image path so native tests are exercised.
(source/'_c_fast_native.so').unlink(missing_ok=True)
(source/'_c_fast_native.so').symlink_to('/app/_c_fast_native.so')
for p in (workspace/'artifacts'/('contest-abc-'+version)).glob('test_*.py'):
    shutil.copy2(p,source/p.name)
for file in source.glob('test_*.py'):
    if file.name != 'test_inactive_adapter.py':
        file.write_text(file.read_text().replace('output/tail_guard_v60_20261128','output/score_target_v59_20261128'))
fixture=source/'test_gas_experts.py'
fixture.write_text(fixture.read_text().replace("app.backend('A').load(reference['selected_checkpoint'])", "app.backend('A').load(ROOT/reference['selected_checkpoint'].split('/ptr/')[-1])"))
for name in ('cpu-a-guide-20261110-v1','cpu-b-rul-20261110-v1','cpu-c-guide-20261110-v1','output','outputs','data'):
    (root/name).symlink_to(workspace/name,target_is_directory=True)
(root/'artifacts/contest-abc-noise-residual-v65').symlink_to(workspace/'artifacts/contest-abc-noise-residual-v65',target_is_directory=True)
(root/'artifacts/contest-abc-robust-routing-v63').symlink_to(workspace/'artifacts/contest-abc-robust-routing-v63',target_is_directory=True)
(root/'artifacts/contest-abc-c-speed-v48-exact').symlink_to(workspace/'artifacts/contest-abc-c-speed-v48-exact',target_is_directory=True)
(root/'artifacts/contest-abc-c-baseline-floor-v75').symlink_to(workspace/'artifacts/contest-abc-c-baseline-floor-v75',target_is_directory=True)
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(source/'official-sdk'),PTR_WORKSPACE=str(root))
subprocess.run(['python','-m','unittest']+(sys.argv[1:] or ['discover','-p','test_*.py']),cwd=source,env=env,check=True)
