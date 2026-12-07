import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("models_download", ROOT / "MAS" / "models_download.py")
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)


def fake_archive(tmp_path):
    archive = tmp_path / "src" / "Models.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Models/Nest10/config.yaml", "x: 1\n")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def test_downloads_verifies_and_extracts(tmp_path):
    archive, digest = fake_archive(tmp_path)
    dest = tmp_path / "pkg"; dest.mkdir()
    out = md.ensure_models(str(dest), url=archive.as_uri(), expected_sha256=digest, allow_gdrive=False)
    assert (Path(out) / "Nest10" / "config.yaml").exists()
    assert list(dest.iterdir()) == [dest / "Models"]  # temporary archive removed


def test_wrong_checksum_is_never_extracted(tmp_path):
    archive, _ = fake_archive(tmp_path)
    dest = tmp_path / "pkg"; dest.mkdir()
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        md.ensure_models(str(dest), url=archive.as_uri(), expected_sha256="0" * 64, allow_gdrive=False)
    assert not (dest / "Models").exists()


def test_existing_models_are_left_untouched(tmp_path):
    (tmp_path / "Models").mkdir()
    assert md.ensure_models(str(tmp_path), url="file:///nonexistent") == str(tmp_path / "Models")


def test_published_checksum_matches_zenodo_record():
    assert md.MODELS_SHA256 == "3022e73f298ffa7e4bfce1e5751aaf0d647c3560a1d18d2865f4eb51577a822b"
