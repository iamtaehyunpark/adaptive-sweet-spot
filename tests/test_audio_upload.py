import io
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf

from interface.app import save_audio_upload


def wav_bytes(channels=2):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((100, channels), np.float32), 48000, format="WAV")
    return buffer.getvalue()


def test_upload_validates_audio_and_preserves_existing_files(tmp_path):
    existing = tmp_path / "tone.wav"
    existing.write_bytes(b"original")
    first = save_audio_upload(wav_bytes(), "tone.wav", tmp_path)
    second = save_audio_upload(wav_bytes(), "tone.wav", tmp_path)
    assert first != second
    assert existing.read_bytes() == b"original"
    assert sf.info(tmp_path / first).channels == 2


@pytest.mark.parametrize("body,name", [(b"", "x.wav"), (b"not audio", "x.wav"),
                                      (b"anything", "x.exe"), (wav_bytes(4), "quad.wav")])
def test_invalid_upload_leaves_no_file(tmp_path, body, name):
    with pytest.raises(ValueError):
        save_audio_upload(body, name, tmp_path)
    assert not list(tmp_path.iterdir())


def test_upload_decodes_unicode_names_and_removes_directories(tmp_path):
    name = save_audio_upload(wav_bytes(), quote("../../音楽.wav"), tmp_path)
    assert name.startswith("音楽-")
    assert (tmp_path / name).is_file()
