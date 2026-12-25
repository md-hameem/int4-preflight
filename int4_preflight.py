"""Check TorchAO INT4 group divisibility before conversion. No weight data read.

CLI: python int4_preflight.py model.safetensors --exclude lm_head.weight
Python: audit({name: layer.weight.shape for name, layer in model.named_modules()
               if isinstance(layer, torch.nn.Linear)})
An eligible shape does not guarantee kernel support or successful conversion.
"""
import argparse
import json
from fnmatch import fnmatchcase
from pathlib import Path


EMBEDDING_NAMES = {
    "embed", "embedding", "embeddings", "embed_tokens", "embed_positions",
    "token_embedding", "token_embeddings", "word_embeddings", "word_embedding",
    "position_embedding", "position_embeddings", "pos_embed", "pos_embedding",
    "positional_embedding", "tok_embeddings", "token_type_embeddings",
    "relative_attention_bias", "wte", "wpe", "shared",
}


def embedding_like(name):
    parts = name.lower().split(".")
    if parts[-1] == "weight":
        parts.pop()
    return bool(parts and parts[-1] in EMBEDDING_NAMES)


def audit(shapes, group=128, exclude=(), *, infer_embeddings=False):
    if group not in (32, 64, 128, 256):
        raise ValueError("unsupported group size")
    checked = total = affected = 0
    failures, excluded, skipped = {}, [], []
    for name, shape in shapes.items():
        if len(shape) != 2:
            continue
        if any(fnmatchcase(name, pattern) for pattern in exclude):
            excluded.append(name)
            continue
        if infer_embeddings and embedding_like(name):
            skipped.append(name)
            continue
        rows, width = shape
        if any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError(f"invalid dimensions for {name}")
        checked += 1
        total += rows * width
        if width % group:
            failures[name] = width
            affected += rows * width
    return dict(group_size=group, checked=checked, excluded=excluded,
                suspected_embeddings=skipped,
                incompatible_widths=failures, affected_parameters=affected,
                total_parameters=total)


def read_shapes(path):
    # Read only the safetensors header, never execute checkpoint code.
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated header length")
        length = int.from_bytes(prefix, "little")
        if not 2 <= length <= 100_000_000:
            raise ValueError("invalid safetensors header size")
        header = f.read(length)
        if len(header) != length:
            raise ValueError("truncated header")
        entries = json.loads(header)
        return {k: v["shape"] for k, v in entries.items() if k != "__metadata__"}


def shard_map(index):
    weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError("expected a nonempty weight_map")
    shards = {}
    for key, name in weights.items():
        if (not isinstance(name, str) or not name.endswith(".safetensors")
                or any(c in name for c in "/\\:")):
            raise ValueError(f"expected a sibling shard filename, got {name!r}")
        shards.setdefault(name, set()).add(key)
    return shards


def checkpoint_shapes(path):
    if not path.name.endswith(".safetensors.index.json"):
        return read_shapes(path)
    shapes = {}
    for name, expected in shard_map(path).items():
        shard = path.parent / name
        if shard.resolve().parent != path.parent.resolve():
            raise ValueError(f"shard outside index directory: {name}")
        actual = read_shapes(shard)
        if expected != actual.keys():
            raise ValueError(f"index/header mismatch in {name}")
        shapes.update(actual)
    return shapes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path, help="safetensors files or *.safetensors.index.json")
    p.add_argument("--keep-embeddings", action="store_true",
                   help="disable the embedding name heuristic")
    p.add_argument("--group", type=int, choices=(32, 64, 128, 256), default=128)
    p.add_argument("--include", action="append", help="weight name glob (default *.weight)")
    p.add_argument("--exclude", action="append", default=[], help="intentional skip glob")
    args = p.parse_args()
    shapes = {}
    for path in args.files:
        try:
            matrices = checkpoint_shapes(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            p.error(f"{path}: {exc}")
        for k, v in matrices.items():
            if any(fnmatchcase(k, g) for g in (args.include or ["*.weight"])):
                if k in shapes:
                    p.error(f"duplicate key across shards: {k}")
                shapes[k] = v
    try:
        report = audit(shapes, args.group, args.exclude,
                       infer_embeddings=not args.keep_embeddings)
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))
    if not report["checked"]:
        p.error("no matching matrices")
    return int(bool(report["incompatible_widths"]))


if __name__ == "__main__":
    raise SystemExit(main())
