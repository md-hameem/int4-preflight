"""Fetch only pinned public index JSON and exact header ranges. Run the CLI twice."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from int4_preflight import shard_map

MODELS = [
    ("timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k", "7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106", False),
    ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", False),
    ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", False),
    ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", True),
]


def region(url, start, size):
    span = f"{start}-{start + size - 1}"
    req = Request(url, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
    with urlopen(req, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {span}/"):
            raise ValueError("server did not honor byte range " + span)
        data = response.read(size)
        if len(data) != size:
            raise ValueError("short range response")
        return data


def check(folder, repo, revision, sharded):
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    target = folder / ("model.safetensors.index.json" if sharded else "model.safetensors")
    if sharded:
        with urlopen(base + target.name, timeout=30) as response:
            target.write_bytes(response.read(4_000_000))
        names = list(shard_map(target))
    else:
        names = [target.name]
    for name in names:
        prefix = region(base + name, 0, 8)
        size = int.from_bytes(prefix, "little")
        if not 2 <= size <= 100_000_000:
            raise ValueError("invalid header size")
        (folder / name).write_bytes(prefix + region(base + name, 8, size))
    for group in ("128", "64"):
        cmd = [sys.executable, str(Path(__file__).with_name("int4_preflight.py")),
               str(target), "--group", group]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode not in (0, 1) or result.stderr:
            raise RuntimeError(result.stderr)
        d = json.loads(result.stdout)
        failures = d.pop("incompatible_widths")
        if result.returncode != int(bool(failures)):
            raise RuntimeError("incorrect CLI status")
        print(repo, len(names), "files", len(failures), "incompatible", d, flush=True)


if __name__ == "__main__":
    for model in MODELS:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), *model)
