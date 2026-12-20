from pathlib import Path

import pytest

from fikiti.config import DEFAULT_SYSTEM_PROMPT, load_config


def test_defaults_when_no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("fikiti.config.PROJECT_DIR", tmp_path / "installed-elsewhere")  # no project to fall back on
    cfg = load_config()
    assert cfg.llm.model == "llama3.2:1b"
    assert cfg.llm.system_prompt == DEFAULT_SYSTEM_PROMPT
    assert cfg.tts.model_path == tmp_path / "models/kokoro-v1.0.onnx"


def test_partial_overrides_keep_other_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("llm:\n  model: llama3.2:3b\n  temperature: 0.2\n")
    cfg = load_config(path)
    assert cfg.llm.model == "llama3.2:3b"
    assert cfg.llm.temperature == 0.2
    assert cfg.llm.num_ctx == 4096
    assert cfg.stt.model == "mlx-community/whisper-small-mlx"


def test_relative_model_paths_resolve_against_config_folder(tmp_path):
    folder = tmp_path / "conf"
    folder.mkdir()
    (folder / "config.yaml").write_text("tts:\n  model_path: m/k.onnx\n  voices_path: /abs/v.bin\n")
    cfg = load_config(folder / "config.yaml")
    assert cfg.tts.model_path == folder / "m/k.onnx"
    assert cfg.tts.voices_path == Path("/abs/v.bin")


@pytest.mark.parametrize(
    "text, message",
    [
        ("llm:\n  modle: x\n", "unknown setting(s): modle"),
        ("lmm:\n  model: x\n", "unknown setting(s): lmm"),
        ("llm: just-a-string\n", "expected a mapping"),
        ("- a list\n", "expected a mapping"),
    ],
)
def test_invalid_config_is_rejected(tmp_path, text, message):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_config(path)


def test_missing_explicit_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_project_config_file_loads():
    cfg = load_config(Path(__file__).parent.parent / "config.yaml")
    assert cfg.llm.model == "llama3.2:1b"


def test_started_from_another_folder_it_uses_the_project_config(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "models").mkdir(parents=True)
    (project / "config.yaml").write_text("llm:\n  model: llama3.2:3b\n")
    monkeypatch.setattr("fikiti.config.PROJECT_DIR", project)
    monkeypatch.chdir(tmp_path)  # e.g. your home folder: no config.yaml here
    cfg = load_config()
    assert cfg.llm.model == "llama3.2:3b"
    assert cfg.tts.model_path == project / "models/kokoro-v1.0.onnx"


def test_a_config_in_the_current_folder_wins(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yaml").write_text("llm:\n  model: from-project\n")
    (tmp_path / "config.yaml").write_text("llm:\n  model: from-here\n")
    monkeypatch.setattr("fikiti.config.PROJECT_DIR", project)
    monkeypatch.chdir(tmp_path)
    assert load_config().llm.model == "from-here"


def test_without_a_config_the_project_models_are_still_found(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "models").mkdir(parents=True)
    monkeypatch.setattr("fikiti.config.PROJECT_DIR", project)
    monkeypatch.chdir(tmp_path)
    assert load_config().tts.model_path == project / "models/kokoro-v1.0.onnx"


def test_project_dir_points_at_this_checkout():
    from fikiti.config import PROJECT_DIR

    assert (PROJECT_DIR / "pyproject.toml").is_file() and (PROJECT_DIR / "src" / "fikiti").is_dir()
