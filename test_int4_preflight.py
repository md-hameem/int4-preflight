import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from int4_preflight import audit, checkpoint_shapes


class Preflight(unittest.TestCase):
    def test_embedding_names_only_match_leaf(self):
        keys = ["model.embed_tokens.weight", "bert.embeddings.word_embeddings.weight",
                "pos_embed", "pos_embed.weight", "decoder.embed_positions.weight",
                "transformer.wte.weight", "position_embeddings.weight"]
        shapes = {k: (3, 17) for k in keys}
        shapes["embeddings.projection.weight"] = (2, 17)
        report = audit(shapes, infer_embeddings=True)
        self.assertEqual(report["suspected_embeddings"], keys)
        self.assertEqual(report["incompatible_widths"], {"embeddings.projection.weight": 17})
        self.assertEqual(audit(shapes)["checked"], len(shapes))

    def test_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / "model.safetensors.index.json"
            mapping = {"a.weight": "a.safetensors", "b.weight": "b.safetensors"}
            index.write_text(json.dumps({"weight_map": mapping}))
            for key, filename in mapping.items():
                raw = json.dumps({key: {"shape": [8, 64]}}).encode()
                (index.parent / filename).write_bytes(len(raw).to_bytes(8, "little") + raw)
            self.assertEqual(checkpoint_shapes(index), {k: [8, 64] for k in mapping})
            for invalid in ("../outside.safetensors", "b.safetensors", "missing.safetensors"):
                mapping["a.weight"] = invalid
                index.write_text(json.dumps({"weight_map": mapping}))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    checkpoint_shapes(index)

    def test_mixed(self):
        report = audit({"a": (64, 64), "b": (96, 64), "c": (16, 128),
                        "head": (2, 15), "bias": (9,)}, exclude=["head"])
        self.assertEqual(report["incompatible_widths"], {"a": 64, "b": 64})
        self.assertEqual(report["affected_parameters"], 10240)
        self.assertEqual(report["total_parameters"], 12288)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "small.safetensors"
            names = ["x.weight", "relative_position_bias_table", "x.other_weight"]
            raw = json.dumps({name: {"shape": [1, 64], "dtype": "F32",
                                     "data_offsets": [256*i, 256*(i+1)]}
                              for i, name in enumerate(names)}).encode()
            path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(256 * len(names)))
            for flags, expected in [([], 1), (["--group", "64"], 0),
                                    (["--exclude", "*"], 2)]:
                cmd = [sys.executable, str(Path(__file__).with_name("int4_preflight.py")),
                       str(path), *flags]
                result = subprocess.run(cmd, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                if expected == 1:
                    self.assertEqual(json.loads(result.stdout)["incompatible_widths"],
                                     {"x.weight": 64})

    def test_torchao_5096(self):
        try:
            import torch
            import torchao
        except ModuleNotFoundError as e:
            if e.name in ("torch", "torchao"):
                self.skipTest("requires torch and torchao 0.18.0")
            raise
        from torchao.quantization import Int4WeightOnlyConfig, quantize_
        if torchao.__version__.split("+")[0] != "0.18.0":
            self.skipTest("historical reproducer targets TorchAO 0.18.0")
        model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 96))
        config = Int4WeightOnlyConfig()
        before = [m.weight.detach().clone() for m in model]
        result = audit({n: p.shape for n, p in model.named_parameters()}, config.group_size)
        self.assertEqual(result["incompatible_widths"], {"0.weight": 64, "1.weight": 64})
        quantize_(model, config)
        for old, layer in zip(before, model):
            self.assertIs(type(layer.weight), torch.nn.Parameter)
            self.assertTrue(torch.equal(old, layer.weight))


if __name__ == "__main__":
    unittest.main()
