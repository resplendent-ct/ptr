import argparse
from pathlib import Path
from .engine import run
p=argparse.ArgumentParser();p.add_argument('--task',choices=['B','C'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
s=run(a.output,a.task);print({'status':s['status'],'selected':s['selected'],'metrics':s['selected_metrics']['values']})
