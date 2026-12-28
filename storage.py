"""Safe publication on Windows where readers may temporarily deny replacement."""
from pathlib import Path
import json
import time
import sys


def replace(tmp: Path,path: Path):
    for delay in (.005,.01,.02,.04,.08,.16,.32):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    tmp.replace(path)


def write(path,data):
    tmp=path.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
        replace(tmp,path)
    except OSError as exc:
        if path.name!='status.json':
            raise
        print(f'Warning: status update skipped: {exc}',file=sys.stderr,flush=True)


def append(path,data):
    with path.open("a",encoding="utf-8") as out:
        out.write(json.dumps(data,allow_nan=False)+"\n")
