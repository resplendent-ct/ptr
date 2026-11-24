"""Compare immutable checkpoints using independently selected source versions."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import argparse
import cProfile
import hashlib
import io
import json
from pathlib import Path
import pstats
import sys
import time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--tag', required=True)
parser.add_argument('--full-stream', action='store_true')
parser.add_argument('--count', type=int, default=128)
args = parser.parse_args()
sys.path[:0] = [str(args.source), str(args.source/'official-sdk')]
import contest_submission as app

args.output.mkdir(parents=True, exist_ok=True)
report = dict(tag=args.tag, scope='Local public validation and fixed v26 selected checkpoints; no platform trial or remote call.', datasets={})
for key, package in [('A','cpu-a-guide-20261110-v1'), ('B','cpu-b-rul-20261110-v1'), ('C','cpu-c-guide-20261110-v1')]:
    path = args.root/'outputs/prototypes-v26-20261122'/('selected-'+key)/'checkpoint.npz'
    start = time.perf_counter(); model = app.backend(key).load(path); load_seconds = time.perf_counter()-start
    with (args.root/package/'public/validation.jsonl').open() as handle:
        data = app.rows_data((json.loads(line) for line in handle), model)
    x = data['x']; ids = np.linspace(0,len(x)-1,min(len(x),args.count),dtype=int)
    start = time.perf_counter(); model.predict(x[ids[:1]]); cold_seconds = time.perf_counter()-start
    start = time.perf_counter(); probe = np.asarray([model.predict(x[i:i+1])[0] for i in ids]); elapsed = time.perf_counter()-start
    start = time.perf_counter(); batch = model.predict(x); batch_seconds = time.perf_counter()-start
    item = dict(rows=len(x), probe_rows=len(ids), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                load_seconds=load_seconds, first_prediction_seconds=cold_seconds, probe_seconds=elapsed,
                seconds_per_row=elapsed/len(ids), batch_seconds=batch_seconds,
                stream_batch_max_delta=float(np.max(abs(probe-batch[ids]))))
    np.testing.assert_allclose(probe,batch[ids],rtol=1e-10,atol=1e-10)
    if args.full_stream:
        start = time.perf_counter(); stream = np.asarray([model.predict(row[None])[0] for row in x]); item['full_stream_seconds'] = time.perf_counter()-start
        item['full_stream_batch_max_delta'] = float(np.max(abs(stream-batch)))
        np.testing.assert_allclose(stream,batch,rtol=1e-10,atol=1e-10)
    else:
        stream = np.empty(0)
    np.savez(args.output/(args.tag+'-'+key+'.npz'), ids=ids, probe=probe, batch=batch, stream=stream)
    profile = cProfile.Profile(); profile.enable()
    for i in ids[:16]: model.predict(x[i:i+1])
    profile.disable(); text = io.StringIO(); pstats.Stats(profile,stream=text).sort_stats('cumulative').print_stats(18)
    item['profile'] = text.getvalue(); report['datasets'][key]=item
    (args.output/(args.tag+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(dataset=key,**{k:v for k,v in item.items() if k!='profile'})),flush=True)
