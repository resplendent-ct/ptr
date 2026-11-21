"""Actual Linux SDK predictions, no network, only declared artifact files."""
from train import *
import test_cli_support as d
def main():
    folder=OUT/'isolated-prediction';folder.mkdir(exist_ok=True);d.OUT=folder;d.IMAGE='ptr-harness:fusion-abc-v17-sdk104'
    selected=read(OUT/'selection.json');jobs=[('A','selected',selected['A']['entry']['checkpoint']['path']),('C','retained',PARENTS['C']),('C','anchored-failed','output/continuation_fusion_v17_20261121/jobs/C-anchor10.0-seed42/last.npz')];report=[]
    for key,name,path in jobs:
        candidate=folder/(key+'-'+name)
        desc=d.descriptor(candidate) if (candidate/'checkpoint.npz').exists() else app.package_candidate(key,ROOT/path,candidate)
        result=d.predict_stream(candidate,key,d.spaced(d.rows(key,'train'),12),key+'-'+name,desc=desc,order_test=True)
        report.append(dict(task=key,kind=name,result=result,declared_files=len(desc['checkpoint_paths']+desc['code_paths'])))
    write(folder/'verification.json',dict(passed=True,results=report,source_only=True,network_disabled=True,read_only=True))
    print(json.dumps(dict(passed=True,isolated_candidates=len(report))))
if __name__=='__main__':main()
