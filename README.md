# int4-preflight

Check whether candidate linear weights satisfy `in_features % group_size == 0` before TorchAO INT4 weight-only quantization. This Python CLI reads **only safetensors headers** and optional shard index JSON. It never loads weights, builds a model, checks kernel dependencies such as `mslk`, or measures conversion success, speed or accuracy.

[Issue #5096](https://github.com/pytorch/ao/issues/5096) describes a silent skip in TorchAO 0.18.0. [PR #5097](https://github.com/pytorch/ao/pull/5097) proposes raising an error. This check lists all incompatible candidate widths in one pass, even without PyTorch installed.

## Run locally

Python 3.9+ with the standard library. No GPU, installation or network access required for local checks.

```sh
python int4_preflight.py model.safetensors
python int4_preflight.py model.safetensors.index.json --group 64
python int4_preflight.py model-00001-of-00002.safetensors model-00002-of-00002.safetensors
python int4_preflight.py model.safetensors --include "*.weight" --exclude "*lm_head.weight"
```

Use the index **or** its shards, once each. Index entries must point to sibling files. Each shard header must match its assigned index keys exactly. A local index alone contains no shapes. The CLI reads local files only. For a remote example that retrieves just the index and header byte ranges, see [check_headers.py](check_headers.py).

Output is JSON. Exit **0** means all selected widths divide evenly, **1** means at least one is incompatible, and **2** means invalid input or no candidates. `incompatible_widths` maps tensor names to their last dimension. `affected_parameters` counts elements in those matrices, without estimating memory savings.

## What counts as a candidate?

Headers do not identify PyTorch module classes. By default the CLI checks only rank-two keys ending in `.weight`. Repeated `--include` globs replace this default. Repeated `--exclude` globs take precedence. Glob matching is case sensitive.

- Tied output heads can appear as runtime `nn.Linear` modules without a separate `lm_head.weight` in the checkpoint, as in the SmolLM2 and Qwen2.5 examples below. Counts cover stored matrices only.
- The check assumes `nn.Linear` layout `[out_features, in_features]`. GPT-2 `Conv1D` stores transposed weights, so its input width is on the other axis.

The CLI strips a trailing `.weight` and compares the final path component, lowercased, against [EMBEDDING_NAMES](int4_preflight.py). Names like `embed_tokens`, `word_embeddings`, `embed_positions`, `pos_embed`, `wte` and `wpe` go into `suspected_embeddings` and stay out of totals. Bare `pos_embed` is already outside the default glob. A nested projection like `embeddings.projection.weight` remains eligible. Use `--keep-embeddings` to disable the heuristic.

Unusual embedding names, shared weights, non-linear matrices and transposed or already packed weights can mislead this check. Explicitly exclude intentional skips such as an output head. If the model is already constructed, supply the actual target modules instead. The Python API disables name inference by default.

```python
from torch import nn
from int4_preflight import audit

shapes = {name: layer.weight.shape for name, layer in model.named_modules()
          if isinstance(layer, nn.Linear)}
print(audit(shapes, group=128))
```

## Results on pinned checkpoint headers

Counts show **incompatible / candidate matrices** after filtering. No model weights were downloaded for these checks.

| Checkpoint | Files | Suspected embeddings | Group 128 | Group 64 |
| --- | ---: | ---: | ---: | ---: |
| [ViT-Tiny](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k/tree/7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106) | 1 | 0 | 37/49 | 0/49 |
| [Whisper-tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) | 1 | 3 | 0/64 | 0/64 |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 1 | 1 | 180/210 | 0/210 |
| [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B/tree/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b) | 2 + index | 1 | 0/252 | 0/252 |

ViT-Tiny has 3,730,944 parameters in matrices whose input width of 192 fails the 128 check. Width 192 divides evenly by 64. Runtime support still depends on the chosen backend.

## Reproduce

```sh
python -m unittest -v test_int4_preflight
python check_headers.py
```

The first command runs offline. The optional regression test uses TorchAO 0.18.0 and PyTorch (tested on 2.12.0 CPU). It verifies that two incompatible toy layers retained their original dense weights. The second command contacts Hugging Face and requests each 8-byte length prefix followed by the exact JSON header range. It rejects full-file responses and cleans up temporary header files.
