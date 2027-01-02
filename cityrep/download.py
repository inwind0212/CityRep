"""Download the data, or parts of it, and check every file.

The data repository holds the data folder as it is used here, and files.json with the size and the SHA-256 checksum of every
file. Files that are present and complete are not downloaded again.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = os.environ.get("CITYREP_URL", "https://huggingface.co/datasets/Junyuan-0212/CityRep/resolve/main")  # the address of the data repository


def checksum(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_index(root: Path) -> dict:
    """List every file of a data folder with size and checksum in files.json."""
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "files.json")
    with ThreadPoolExecutor(8) as pool:
        index = {str(p.relative_to(root)): [p.stat().st_size, s] for p, s in zip(paths, pool.map(checksum, paths))}
    (root / "files.json").write_text(json.dumps(index, indent=0), encoding="utf-8")
    return index


def chosen(path: str, scopes, tasks, models, cards, raw: bool = False) -> bool:
    """Whether a file belongs to the wanted part: labels of the scopes and tasks, vectors of the models, raw files."""
    part = path.split("/")
    if part[0] == "raw":
        return raw
    if part[0] == "embeddings":
        return part[1] in scopes and ("all" in models or part[2] in models) and (len(part) < 5 or not tasks or part[3] in {cards[part[1]][t].get("part_of", t) for t in tasks if t in cards[part[1]]})
    if part[0] in ("city", "global"):
        return part[0] in scopes and (len(part) == 2 or not tasks or part[1] in tasks)
    return True


def fetch(url: str, target: Path, size: int, sha256: str, tries: int = 5) -> None:
    """Get one file; an interrupted download is continued."""
    if target.is_file() and target.stat().st_size == size and checksum(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(tries):
        have = part.stat().st_size if part.is_file() else 0
        try:
            if have < size:
                request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(request, timeout=60) as answer, open(part, "ab" if answer.status == 206 else "wb") as f:
                    while block := answer.read(1 << 20):
                        f.write(block)
            if part.stat().st_size == size and checksum(part) == sha256:
                part.replace(target)
                return
            if part.stat().st_size >= size:
                part.unlink()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise OSError(f"{url} does not have the expected content")


def download(root: Path, scopes=("city",), tasks=None, models=(), raw: bool = False, url: str = URL, jobs: int = 4) -> tuple[int, int]:
    """Bring the wanted part of the data to ``root``; returns the number of files and their size."""
    root.mkdir(parents=True, exist_ok=True)
    url = url.rstrip("/")
    with urllib.request.urlopen(f"{url}/files.json", timeout=60) as answer:
        index = json.load(answer)
    fetch(f"{url}/tasks.json", root / "tasks.json", *index["tasks.json"])
    cards = json.loads((root / "tasks.json").read_text(encoding="utf-8"))
    files = {p: v for p, v in index.items() if chosen(p, scopes, tasks, models, cards, raw)}
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda p: fetch(f"{url}/{p}", root / p, *files[p]), files))
    return len(files), sum(size for size, _ in files.values())
