"""Download and verify the trained MAS models (DeepLabCut pose model and Detectron2 nest detector).

The models are archived on Zenodo (https://doi.org/10.5281/zenodo.24935942). The archive is
checked against its SHA-256 before extraction; the former Google Drive copy is only a fallback.
Run ``python -m MAS.models_download [destination]`` to fetch them explicitly.
"""
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

MODELS_DOI = "10.5281/zenodo.24935942"
ZENODO_URL = "https://zenodo.org/records/24935942/files/Models.zip?download=1"
GDRIVE_ID = "1PNR0ztzzbm1dguC0SC7GYl6dO9EI-ya4"
MODELS_SHA256 = "3022e73f298ffa7e4bfce1e5751aaf0d647c3560a1d18d2865f4eb51577a822b"


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _from_zenodo(target, url):
    with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)


def _from_gdrive(target):
    import gdown
    gdown.download(id=GDRIVE_ID, output=target, quiet=False)


def ensure_models(root, url=ZENODO_URL, expected_sha256=MODELS_SHA256, allow_gdrive=True):
    """Make sure ``root/Models`` exists; download, verify and extract it otherwise.

    Returns the path of the Models folder. Raises RuntimeError if no source gives an
    archive with the expected checksum (a corrupted or substituted file is never extracted).
    """
    models_dir = os.path.join(root, "Models")
    if os.path.isdir(models_dir):
        return models_dir
    sources = [("Zenodo", lambda target: _from_zenodo(target, url))]
    if allow_gdrive:
        sources.append(("Google Drive (fallback)", _from_gdrive))
    errors = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = os.path.join(tmp, "Models.zip")
        for name, fetch in sources:
            print(f"Downloading MAS models from {name}...")
            try:
                fetch(archive)
            except Exception as exc:  # network errors, missing gdown, etc.
                errors.append(f"{name}: {exc!r}")
                continue
            found = sha256(archive)
            if found != expected_sha256:
                errors.append(f"{name}: checksum mismatch ({found})")
                continue
            with zipfile.ZipFile(archive) as zip_ref:
                zip_ref.extractall(root)
            print(f"Models verified (SHA-256 {expected_sha256[:12]}...) and installed in {models_dir}")
            return models_dir
    raise RuntimeError("Could not obtain the MAS models. Download Models.zip from "
                       f"https://doi.org/{MODELS_DOI} and unzip it into {root}. Details: " + "; ".join(errors))


if __name__ == "__main__":
    destination = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    ensure_models(destination)
