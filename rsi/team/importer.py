from rsi.storage import Journal,read
from .store import dump,require


def import_run(service,db,e,actor):
    root=service.path(e)
    events=Journal(root).events
    service.register(db,e,actor,{},archive=True)
    revealed={r["round"] for r in events if r["event"]=="score_revealed"}
    safe={"prompt_sent","llm_response_raw","plan_parsed","plan_rejected","node_saved","score_sealed","rollback_done"}
    published={"score_revealed","comparison","next_node_chosen","round_complete","human_decision","train_started","train_finished","experiment_ended"}
    for r in events:
        kind,k=r["event"],r["round"]
        if kind=="node_saved":
            n=int(r["node_id"][1:])
            if n>1 and n-1 in revealed:
                node=read(root/f"nodes/N{n}/node.json")
                db.execute("INSERT OR IGNORE INTO nodes VALUES(?,?,?,?)",(e,n,dump(node),f"nodes/N{n}/state"))
            continue
        if kind not in safe and not (k in revealed and kind in published):
            continue
        if k not in revealed and kind=="plan_rejected" and r.get("branch"):
            continue
        service.log(db,e,k,actor,kind,r.get("branch"),**r["payload"])
    service.log(db,e,0,actor,"legacy_imported",revealed_rounds=sorted(revealed))
