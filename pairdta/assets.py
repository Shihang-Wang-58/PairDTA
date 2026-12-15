"""Install selected assets and verify every input against the release manifest."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data")
BASE = "https://github.com/Shihang-Wang-58/PairDTA/releases/download/v1.0.0"
ASSETS = json.loads((ROOT / "configs/assets.json").read_text())
SOURCES = json.loads((ROOT / "configs/sources.json").read_text())


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def check(file, sha):
    if not file.is_file() or digest(file) != sha:
        raise ValueError(
            f"Missing or changed file {file}. Reinstall the corresponding asset."
        )


def download(url, file, sha):
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        check(file, sha)
        return
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        candidate = Path(tmp) / "download"
        with (
            urllib.request.urlopen(url, timeout=90) as response,
            candidate.open("wb") as dest,
        ):
            shutil.copyfileobj(response, dest)
        check(candidate, sha)
        candidate.replace(file)


def sources(group):
    for name, meta in SOURCES.items():
        if (group == "classic" and name.split("/")[0] in ("davis", "kiba")) or (
            group == "moleculeace" and name.startswith("moleculeace/")
        ):
            yield name, meta


def verify(*groups):
    for group in groups:
        for name, sha in ASSETS[group]["files"].items():
            check(DATA / name, sha)
        for name, meta in sources(group):
            check(DATA / "sources" / name, meta["sha256"])


def extract(archive, expected):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError(f"Unexpected archive members in {archive}")
        for name, sha in expected.items():
            target = DATA / name
            if target.exists():
                check(target, sha)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                f = Path(tmp) / "part"
                with z.open(name) as src, f.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                check(f, sha)
                f.replace(target)


def install(groups, local=None, offline_sources=None, base=BASE):
    for group in groups:
        spec = ASSETS[group]
        archive = (local or Path("downloads")) / spec["filename"]
        if local is None:
            download(base.rstrip("/") + "/" + spec["filename"], archive, spec["sha256"])
        check(archive, spec["sha256"])
        extract(archive, spec["files"])
        if group in ("classic", "moleculeace"):
            if offline_sources:
                extract(
                    offline_sources / f"{group}-source.zip",
                    {"sources/" + name: m["sha256"] for name, m in sources(group)},
                )
            else:
                for name, meta in sources(group):
                    download(meta["url"], DATA / "sources" / name, meta["sha256"])
        verify(group)
        print(f"Verified {group}", flush=True)
