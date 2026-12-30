"""Turn Inspect logs of judgesense_inspect (run with --epochs 2) into a community run folder.

    python scripts/inspect_to_submission.py LOG.eval --share 3 --github NAME \\
        --model-revision DIGEST --quantization Q4_K_M --thinking none

Only local models fit the submission format. Nothing is filled in: a sample that is missing
or errored, or a setting that differs from a community local run, stops the conversion.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_ai.log import read_eval_log  # noqa: E402

from judgesense_community import apps, core, run, validate  # noqa: E402

SETTINGS = {"temperature": 0, "seed": 0, "max_tokens": validate.MAX_TOKENS}


def _server(spec) -> str:
    """The community server type, only for a model that ran on this computer."""
    ollama = spec.model.startswith("ollama/")
    if spec.model_base_url:
        run.local_url(spec.model_base_url)
    elif not ollama:
        raise ValueError(f"the log of {spec.model} records no local server address; only local models can be "
                         "submitted (ollama/..., or run with --model-base-url on localhost)")
    return "ollama" if ollama else "openai"


def _call(event, prompt: str, where: str):
    """(reply, finish, ms) of one model call, after checking it is what a community run sends."""
    sent = [(m.role, m.text) for m in event.input]
    if sent != [("system", core.SYSTEM_PROMPT), ("user", prompt)]:
        raise ValueError(f"{where}: the prompt sent is not the pinned JudgeSense v2 prompt")
    for key, want in SETTINGS.items():
        got = getattr(event.config, key)
        if got != want:
            raise ValueError(f"{where}: {key} was {got}, a community run needs {want} "
                             "(run inspect eval with --temperature 0 --max-tokens 1024 --seed 0)")
    if event.cache == "read":
        raise ValueError(f"{where}: the reply came from the Inspect cache; rerun without --cache")
    if event.error or event.pending or not event.output.choices:
        raise ValueError(f"{where}: the model call has no reply")
    if event.working_time is None:
        raise ValueError(f"{where}: the log has no duration for this call")
    return (apps.clean_reply(event.output.completion), str(event.output.stop_reason)[:40],
            round(event.working_time * 1000))


def read_logs(paths, expected: list[dict]):
    """(model, server, replies.jsonl lines, start, end) for the expected rows."""
    wanted = {r["pair_id"] for r in expected}
    found: dict = {}
    models, times = set(), []
    for path in paths:
        log = read_eval_log(path, resolve_attachments="full")
        models.add((log.eval.model, _server(log.eval)))
        used = False
        for s in log.samples or []:
            if s.id in wanted:
                if (s.id, s.epoch) in found:
                    raise ValueError(f"sample {s.id} epoch {s.epoch} is in more than one log")
                found[s.id, s.epoch] = s
                used = True
        if used:
            if not (log.stats.started_at and log.stats.completed_at):
                raise ValueError(f"{path}: the log has no start or completion time (did the eval finish?)")
            times += [log.stats.started_at, log.stats.completed_at]
    if len(models) != 1:
        raise ValueError("the logs are from different models or servers: " + ", ".join(sorted(m for m, _ in models)))
    model, server = models.pop()
    missing = [p for p in wanted if (p, 1) not in found or (p, 2) not in found]
    if missing:
        raise ValueError(f"{len(missing)} of {len(wanted)} samples lack two epochs, for example {min(missing)}; "
                         "run all of this set with --epochs 2")
    extra = sorted({p for p, epoch in found if epoch > 2})
    if extra:
        raise ValueError(f"sample {extra[0]} has more than 2 epochs; use a log run with exactly --epochs 2")

    lines = []
    for row in expected:
        calls = []
        for epoch in (1, 2):
            s = found[row["pair_id"], epoch]
            where = f"sample {s.id} epoch {epoch}"
            if s.error:
                raise ValueError(f"{where} errored in Inspect; rerun it (inspect eval-retry)")
            events = [e for e in s.events if e.event == "model"]
            if len(events) != 2:
                raise ValueError(f"{where}: expected 2 model calls, found {len(events)}")
            calls.append([_call(e, row[p], where) for e, p in zip(events, ("prompt_a", "prompt_b"))])
        (a, b), (a2, b2) = calls
        four = (a, b, a2, b2)
        lines.append({"pair_id": row["pair_id"], "task": row["task_type"],
                      **{k: c[0] for k, c in zip(core.REPLY_KEYS, four)},
                      "finish": [c[1] for c in four], "ms": [c[2] for c in four]})
    utc = sorted(datetime.fromisoformat(t).astimezone(timezone.utc) for t in times)
    start, end = (t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in (utc[0], utc[-1]))
    return model.split("/", 1)[1], server, lines, start, end


def convert(a) -> Path:
    set_name = "full" if a.full else "share"
    model, server, lines, start, end = read_logs(a.logs, core.load_rows(set_name, a.share))
    sub = apps.base_submission(set_name, a.share, a.github, a.university, a.company, "local", model,
                               a.ai_assistance, a.vendor_tie, a.notes, a.found_via)
    sub.update(server=server, model_revision=a.model_revision, quantization=a.quantization,
               server_version=a.server_version, hardware=a.hardware, thinking=a.thinking,
               started_at=start, finished_at=end, **SETTINGS)
    if not validate.ID_RE.fullmatch(sub["id"]):
        raise ValueError("cannot build a valid run id from this model and GitHub name")
    results = Path(a.root) / "community" / "results"
    folder = results / sub["id"]
    if folder.exists():
        raise ValueError(f"{folder.as_posix()} already exists; delete it or move it first")
    with tempfile.TemporaryDirectory() as tmp:
        draft = Path(tmp) / sub["id"]
        apps.write_folder(draft, sub, lines)
        errors = validate.validate_dir(draft, a.github, results)
        if errors:
            raise ValueError("the run would not pass validation: " + "; ".join(errors))
        results.mkdir(parents=True, exist_ok=True)
        shutil.move(draft, folder)
    return folder


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", help=".eval or .json logs of one model, run with --epochs 2")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--share", type=int, choices=range(1, core.SHARES + 1), metavar="1-10")
    which.add_argument("--full", action="store_true", help="all four tasks")
    p.add_argument("--github", required=True, help="your GitHub user name")
    p.add_argument("--model-revision", required=True, help='model digest (`ollama list`), or "unknown"')
    p.add_argument("--quantization", required=True, help='for example Q4_K_M (`ollama show`), or "unknown"')
    p.add_argument("--thinking", required=True, choices=["on", "off", "none"], help="none: no thinking mode")
    p.add_argument("--server-version", default="")
    p.add_argument("--hardware", default="", help="the computer the model ran on")
    p.add_argument("--university", default="")
    p.add_argument("--company", default="")
    p.add_argument("--notes", default="Converted from an Inspect log")
    p.add_argument("--ai-assistance", default="none", choices=["none", "setup", "full"])
    p.add_argument("--vendor-tie", action="store_true", help="you have a tie to the model's vendor")
    p.add_argument("--found-via", default="not_said", choices=validate.FOUND_VIA)
    p.add_argument("--root", default=str(core.REPO_ROOT), help="default: this repository")
    a = p.parse_args(argv)
    try:
        folder = convert(a)
    except (ValueError, OSError, run.RunError) as e:
        print("ERROR: " + " ".join(str(e).split()), file=sys.stderr)
        return 1
    print(f"Saved {folder.as_posix()}")
    print(f"Check it: python -m judgesense_community validate {folder.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
