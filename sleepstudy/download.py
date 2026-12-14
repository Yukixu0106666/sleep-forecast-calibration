"""Download only required PMData files from a public mirror, without overwriting inputs."""

import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE = "https://huggingface.co/datasets/aai530-group6/pmdata/resolve/main/"


def fetch(root, relative):
    dest = root / relative
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(BASE + relative, timeout=180) as response, path.open("wb") as stream:
            copyfileobj(response, stream)
        if dest.suffix == ".json":
            if not isinstance(json.loads(path.read_text()), (list, dict)):
                raise ValueError("Invalid JSON data")
        elif "effective_time_frame" not in path.read_text().splitlines()[0]:
            raise ValueError("Invalid wellness file")
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)
