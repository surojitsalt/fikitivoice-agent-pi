import json
import logging
import re

from fikiti.config import LogConfig, load_config
from fikiti.logs import TurnLog, setup_logging, summarize


def test_turn_log_appends_json_lines(tmp_path):
    turns = TurnLog(tmp_path / "logs" / "turns.jsonl")
    turns.write(mode="typed", total_ms=120)
    turns.write(mode="wake", skill="timer", transcribe_ms=150, total_ms=900)
    records = [json.loads(line) for line in (tmp_path / "logs" / "turns.jsonl").read_text().splitlines()]
    assert [r["mode"] for r in records] == ["typed", "wake"]
    assert all("ts" in r for r in records)


def test_turn_log_can_be_off():
    TurnLog(None).write(mode="typed")  # no error, nothing written


def test_turn_log_never_fails_the_turn(tmp_path):
    (tmp_path / "file").write_text("")
    TurnLog(tmp_path / "file" / "turns.jsonl").write(mode="typed")  # parent is a file: logged, not raised


def test_summary_shows_medians_per_mode(tmp_path):
    path = tmp_path / "turns.jsonl"
    rows = [{"mode": "hands-free", "transcribe_ms": t, "first_audio_ms": t * 5, "total_ms": t * 20} for t in (100, 140, 200)]
    rows += [{"mode": "typed", "skill": "clock", "total_ms": 3}, {"mode": "typed", "error": "OllamaUnavailable"},
             {"mode": "wake", "reason": "wake", "total_ms": 500}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    text = summarize(path)
    assert "6 turns logged" in text
    assert re.search(r"hands-free\s+transcribe\s+140 ms\s+200 ms\s+3\n", text)  # median, p90, count
    assert "Skills answered 1 of 6 turns (16%); 1 interrupted or stopped; 1 with errors." in text


def test_summary_without_a_log(tmp_path):
    assert "No turns logged yet" in summarize(tmp_path / "missing.jsonl")


def test_setup_logging_writes_to_the_log_folder(tmp_path):
    path = setup_logging(LogConfig(dir=tmp_path))
    logging.getLogger("fikiti").warning("hello from a test")
    for handler in logging.getLogger("fikiti").handlers:
        handler.flush()
    assert path == tmp_path / "fikiti.log" and "hello from a test" in path.read_text()
    logger = logging.getLogger("fikiti")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)


def test_log_dir_in_config_expands_home(tmp_path):
    (tmp_path / "config.yaml").write_text("log:\n  dir: ~/somewhere\n  turns: false\n")
    cfg = load_config(tmp_path / "config.yaml")
    assert not str(cfg.log.dir).startswith("~") and cfg.log.dir.name == "somewhere" and cfg.log.turns is False
