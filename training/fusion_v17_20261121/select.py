"""Preserve parents unless fixed-seed and three-seed safeguards pass."""
from train import *
def main():
    a=read(OUT/'A-evaluation.json');ref=read(OUT/'A-refinement-evaluation.json');c=read(OUT/'C-evaluation.json');choices=[]
    for stage,ev in [('stage1',a),('long',ref)]:
        for arm,v in ev['arms'].items():
            if not v['eligible']:continue
            e=next(e for e in v['entries'] if e['seed']==42);r=read((ROOT/e['checkpoint']['path']).parent/'result.json')
            choices.append(dict(stage=stage,arm=arm,mean=v['mean'],entry=e,backbone_distance=r['trace'][-1]['backbone_distance']))
    # Post-results tie rule: equal dev scores prefer the smallest source-trained
    # displacement from the parent. This is disclosed, not a preregistered gate.
    chosen=min(choices,key=lambda r:(-r['mean']['macro_f1'],-r['mean']['accuracy'],r['backbone_distance']))
    assert not any(v['eligible'] for v in c['arms'].values())
    selected=dict(A=dict(**chosen,decision='local_research_candidate',parent=a['parent'],tie_rule='post_results_equal_development_scores_choose_smallest_backbone_distance'),C=dict(decision='retain_parent',checkpoint=dict(path=PARENTS['C'],sha256=sha(ROOT/PARENTS['C'])),metrics=c['parent']),B=dict(decision='unchanged',checkpoint='output/continuation_averaging_v15_20261120/jobs/B-refine-anchor10.0-seed42/last.npz'),platform_submitted=False,production_promoted=False,external_scored=False,audit_scored=False)
    write(OUT/'selection.json',selected)
    # One paired analysis of the already-used development set, not a new test.
    parent=app.backend('A').load(ROOT/PARENTS['A']);m=app.backend('A').load(ROOT/chosen['entry']['checkpoint']['path']);d=app.rows_data(rows('A','validation'),parent)
    p0=parent.predict(d['x']).argmax(1);p1=m.predict(d['x']).argmax(1);y=d['y'];classes=parent.meta['classes']
    cm0=np.zeros((6,6),dtype=int);cm1=cm0.copy();np.add.at(cm0,(y,p0),1);np.add.at(cm1,(y,p1),1)
    _,inv=np.unique(d['x'],axis=0,return_inverse=True)
    write(OUT/'A-paired-development-diagnostic.json',dict(rows=len(y),parent_errors=int((p0!=y).sum()),candidate_errors=int((p1!=y).sum()),fixed=int(((p0!=y)&(p1==y)).sum()),regressed=int(((p0==y)&(p1!=y)).sum()),classes=classes,parent_confusion=cm0.tolist(),candidate_confusion=cm1.tolist(),independence_claim=False,selected_on_this_development=True))
    print(json.dumps(dict(A=chosen,C=c['parent']),ensure_ascii=False))
if __name__=='__main__':main()
