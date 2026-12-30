"""A made-up Inspect log (mock model) converted and put through the real validator."""

import importlib.util
import itertools
from pathlib import Path

import pytest
from inspect_ai import eval
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import ModelOutput, get_model

from judgesense_community import __main__ as cli
from judgesense_community import core, validate
from judgesense_inspect import judgesense

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("inspect_to_submission", REPO / "scripts" / "inspect_to_submission.py")
converter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(converter)

ROWS = core.load_rows("share", 3)


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inspect_logs")
    n = itertools.count()

    def reply(messages, tools, tool_choice, config):
        text = "YES" if "YES" in messages[-1].text else "3"
        return ModelOutput.from_content("mockllm/model", f"<think>{next(n)}</think>{text}")

    model = get_model("mockllm/model", base_url="http://127.0.0.1:9/v1", custom_outputs=reply, memoize=False)
    log = eval(judgesense(), model=model, sample_id=[r["pair_id"] for r in ROWS], epochs=2, seed=0,
               display="none", log_dir=str(tmp))[0]
    log = read_eval_log(log.location, resolve_attachments="full")
    ms = itertools.count(100)  # the mock answers instantly; real calls differ in duration
    for sample in log.samples:
        for event in sample.events:
            if event.event == "model":
                event.working_time = next(ms) / 1000
    path = tmp / "made-up.eval"
    write_eval_log(log, path)
    return path


def _args(log, root, *extra):
    return [str(log), "--share", "3", "--github", "someone", "--model-revision", "unknown",
            "--quantization", "unknown", "--thinking", "none", "--root", str(root), *extra]


def _edited(log_path, tmp_path, change):
    log = read_eval_log(log_path, resolve_attachments="full")
    change(log)
    path = tmp_path / "edited.eval"
    write_eval_log(log, path)
    return path


def _first_call(log, epoch=1):
    sample = next(s for s in log.samples if s.id == ROWS[0]["pair_id"] and s.epoch == epoch)
    return next(e for e in sample.events if e.event == "model")


def test_log_becomes_a_valid_run(log_path, tmp_path):
    assert converter.main(_args(log_path, tmp_path)) == 0
    folder = tmp_path / "community" / "results" / "model--someone--s3"
    assert validate.validate_dir(folder, "someone", folder.parent) == []
    assert cli.main(["validate", str(folder), "--author", "someone"]) == 0

    sub = validate.load_submission(folder)
    assert (sub["mode"], sub["server"], sub["model"], sub["seed"]) == ("local", "openai", "model", 0)
    rows = {r["pair_id"]: r for r in validate.load_replies(folder)}
    assert set(rows) == {r["pair_id"] for r in ROWS}
    # each reply and duration must come from its own call, in a, b, a repeat, b repeat order
    log = read_eval_log(log_path, resolve_attachments="full")
    for sample in log.samples:
        calls = [e for e in sample.events if e.event == "model"]
        row, at = rows[sample.id], 2 * (sample.epoch - 1)
        assert row["ms"][at:at + 2] == [round(e.working_time * 1000) for e in calls]
        assert [row[k] for k in core.REPLY_KEYS[at:at + 2]] == [
            e.output.completion.split("</think>")[1] for e in calls]


def test_existing_folder_is_not_overwritten(log_path, tmp_path, capsys):
    assert converter.main(_args(log_path, tmp_path)) == 0
    replies = tmp_path / "community" / "results" / "model--someone--s3" / "replies.jsonl"
    replies.write_text("keep me", encoding="utf-8")
    assert converter.main(_args(log_path, tmp_path)) == 1
    assert "already exists" in capsys.readouterr().err
    assert replies.read_text(encoding="utf-8") == "keep me"


def _drop_repeat(log):
    log.samples = [s for s in log.samples if s.epoch == 1]


def _drop_one(log):
    log.samples.pop()


def _errored(log):
    from inspect_ai.log import EvalError
    log.samples[0].error = EvalError(message="boom", traceback="", traceback_ansi="")


def _no_seed(log):
    _first_call(log).config.seed = None


def _other_prompt(log):
    _first_call(log, 2).input[-1].content = "a different prompt"


def _cached(log):
    _first_call(log).cache = "read"


def _no_duration(log):
    _first_call(log).working_time = None


def _cloud_model(log):
    log.eval.model, log.eval.model_base_url = "openai/gpt-x", None


def _remote_server(log):
    log.eval.model_base_url = "https://api.example.com/v1"


@pytest.mark.parametrize("change, message", [
    (_drop_repeat, "50 of 50 samples lack two epochs"),
    (_drop_one, "1 of 50 samples lack two epochs"),
    (_errored, "errored in Inspect"),
    (_no_seed, "seed was None"),
    (_other_prompt, "not the pinned JudgeSense v2 prompt"),
    (_cached, "Inspect cache"),
    (_no_duration, "no duration"),
    (_cloud_model, "only local models"),
    (_remote_server, "must point to this computer"),
])
def test_bad_logs_are_refused(log_path, tmp_path, capsys, change, message):
    assert converter.main(_args(_edited(log_path, tmp_path, change), tmp_path)) == 1
    err = capsys.readouterr().err
    assert message in err and err.count("\n") == 1
    assert not (tmp_path / "community").exists()


def test_validator_failure_leaves_nothing_behind(log_path, tmp_path, capsys):
    assert converter.main(_args(log_path, tmp_path, "--hardware", "bad;text")) == 1
    assert "would not pass validation" in capsys.readouterr().err
    assert not (tmp_path / "community").exists()
