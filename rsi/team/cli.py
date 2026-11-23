"""Command-line entry points for the shared service and harness worker."""

import argparse
import json
import os
import socket
import time
from pathlib import Path

import httpx

from rsi.config import configuration
from rsi.experiment import initialize

from .jobs import Client, work_once
from .service import Service
from .store import identifier


def main(argv):
    parser = argparse.ArgumentParser(prog="rsi team")
    commands = parser.add_subparsers(dest="action", required=True)
    user = commands.add_parser("add-user")
    user.add_argument("name")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    worker = commands.add_parser("worker")
    worker.add_argument("--name", default=socket.gethostname())
    worker.add_argument("--once", action="store_true")
    for action in ("run", "import", "status", "reveal", "export"):
        sub = commands.add_parser(action)
        sub.add_argument("experiment", type=identifier)
        if action == "run":
            sub.add_argument("--config", type=Path)
            sub.add_argument("--settings", type=Path, help="Team window settings JSON")
            sub.add_argument("--dry-run", action="store_true")
        if action == "reveal":
            sub.add_argument("round", type=int)
        if action == "export":
            sub.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    artifacts = Path(os.environ.get("RSI_TEAM_ARTIFACTS", "runs"))
    if args.action == "serve":
        import uvicorn

        uvicorn.run("rsi.team.api:create_app", factory=True, host=args.host, port=args.port, access_log=False)
        return 0
    if args.action == "add-user":
        service = Service(
            os.environ.get("RSI_TEAM_DB", "team/team.sqlite"), artifacts, os.environ["RSI_SEAL_KEY"]
        )
        print(service.add_user(args.name))
        return 0
    worker_mode = args.action == "worker"
    client = Client(
        os.environ.get("RSI_TEAM_URL", "http://127.0.0.1:8000"),
        os.environ["RSI_WORKER_TOKEN" if worker_mode else "RSI_MEMBER_TOKEN"],
    )
    try:
        if worker_mode:
            while True:
                try:
                    busy = work_once(client, args.name, artifacts, os.environ["RSI_SEAL_KEY"])
                except httpx.TransportError:
                    if args.once:
                        raise
                    busy = False
                if args.once:
                    break
                if not busy:
                    time.sleep(2)
            return 0
        url = "/api/experiments/" + args.experiment
        if args.action == "run":
            root = artifacts / args.experiment
            if not root.exists():
                initialize(root, configuration(args.config, args.dry_run))
            else:
                from rsi.experiment import prepare
                from rsi.storage import exclusive

                with exclusive(root):
                    prepare(root)
            result = client.post(
                url, settings=json.loads(args.settings.read_bytes()) if args.settings else {}
            )
        elif args.action == "import":
            result = client.post(url, **{"import": True})
        elif args.action == "reveal":
            result = client.post(f"{url}/rounds/{args.round}/reveal")
        else:
            response = client.http.get(url + ("/export.zip" if args.action == "export" else ""))
            response.raise_for_status()
            if args.action == "export":
                args.destination.write_bytes(response.content)
                return 0
            result = response.json()
        print(json.dumps(result, ensure_ascii=False))
    finally:
        client.http.close()
    return 0
