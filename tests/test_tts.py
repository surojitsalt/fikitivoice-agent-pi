import pytest

from fikiti.config import TTSConfig
from fikiti.tts import PiperTTS, TTSError, voice_file


def test_finds_whichever_voice_is_in_the_folder(tmp_path):
    assert voice_file(tmp_path) is None
    (tmp_path / "en_GB-alan-low.onnx").touch()
    (tmp_path / "en_GB-alan-low.onnx.json").touch()
    assert voice_file(tmp_path).name == "en_GB-alan-low.onnx"


def test_missing_voice_says_how_to_get_it(tmp_path):
    with pytest.raises(TTSError, match="download-models"):
        PiperTTS(TTSConfig(model_dir=tmp_path))
