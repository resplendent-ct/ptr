"""Atomic JSON writes with bounded retry for transient Windows sharing failures."""
import json
import os
from pathlib import Path
import tempfile
import time
from harness.storage import read_json,digest,manifest,verify_manifest,run_lock


def write_json(path,value):
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as stream:
            stream.write(text);stream.flush();os.fsync(stream.fileno())
        for attempt in range(21):
            try:
                os.replace(name,path)
                break
            except PermissionError as exc:
                if getattr(exc,'winerror',None) not in (None,5,32,33) or attempt==20:raise
                time.sleep(min(.05*(attempt+1),.2))
    finally:
        if os.path.exists(name):os.unlink(name)
