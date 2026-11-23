import argparse
import json
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from .config import configuration
from .experiment import Experiment, initialize, prepare
from .reporting import report
from .storage import Journal, exclusive


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.log.write(value)
        self.log.flush()
        return self.terminal.write(value)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["team"]:
        from .team.cli import main as team

        return team(argv[1:])
    p = argparse.ArgumentParser(prog="rsi")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "resume", "status", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("exp_id")
        cmd.add_argument("--runs", default="runs", type=Path)
        if name == "run":
            cmd.add_argument("--config", type=Path)
            cmd.add_argument("--dry-run", action="store_true")
        if name in ("run", "resume"):
            cmd.add_argument("--auto-human", choices=["adopt", "skip", "stop"], help="mock runs only")
    contest = sub.add_parser("contest-view", help="render an exported contest saved-state history")
    contest.add_argument("history", type=Path)
    contest.add_argument("--output", type=Path)
    replay = sub.add_parser("replay", help="reconstruct pre-decision evidence from public stage records")
    replay.add_argument("trace", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "replay":
            from .stages import replay_stages

            trace = json.loads(args.trace.read_bytes())
            print(json.dumps(replay_stages(trace["rounds"]), ensure_ascii=False, indent=2))
            return 0
        if args.command == "contest-view":
            from .contest_view import contest_report

            output = args.output or args.history.with_suffix(".html")
            contest_report(args.history, output)
            print(output.resolve())
            return 0
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}", args.exp_id):
            p.error("Invalid experiment ID")
        root = (args.runs / args.exp_id).resolve()
        if args.command == "run":
            c = configuration(args.config, args.dry_run)
            if args.auto_human and c["backend"] != "mock":
                p.error("--auto-human requires the mock backend")
            initialize(root, c)
        if not (root / "config.snapshot.yaml").is_file():
            raise ValueError("Unknown experiment")
        if args.command == "status":
            events = Journal(root).events
            if not events:
                print('{"event":"initializing","round":1}')
                return 0
            last = events[-1]
            print(json.dumps({k: last[k] for k in ("round", "event", "node_id", "branch")}))
            return 0
        with exclusive(root):
            if args.command == "report":
                if (root / ".initializing").exists():
                    raise ValueError("Initial baseline pending. Resume this experiment first.")
                report(root)
            else:
                prepare(root)
                experiment = Experiment(root, automatic=args.auto_human)
                if args.auto_human and experiment.c["backend"] != "mock":
                    p.error("--auto-human requires the mock backend")
                with (
                    (root / "terminal.log").open("a", encoding="utf-8") as log,
                    redirect_stdout(Tee(sys.stdout, log)),
                    redirect_stderr(Tee(sys.stderr, log)),
                ):
                    experiment.run()
                report(root)
                reason = experiment.j.events[-1]["payload"].get("reason")
                print(f"{root.name} | {reason} | {root / 'report.html'}")
                if reason in ("training_failure", "plan_retries_exhausted"):
                    return 1
        return 0
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(f"RSI: {exc or type(exc).__name__}", file=sys.stderr)
        return 1
