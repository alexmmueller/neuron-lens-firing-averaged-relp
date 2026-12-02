# Provenance

Exact revisions and byte sizes for every input artifact.

## Source code

| Repository | Revision |
|---|---|
| [`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens) | `f6db22579cf66eedd231459b285086dd1dd18ac5` |

The author's `scripts/checks/lobe_reads.py` at that revision is the baseline
pre-processing, scoring and evaluator convention this study inherits.
`docs/findings.md:2354–2355` at that revision states the open question
answered here.

## Hugging Face artifacts

| Repo (type) | Revision | File | Size (bytes) |
|---|---|---|---|
| `Qwen/Qwen3-8B` (model) | `b968826d9c46dd6066d109eabc6255188de91218` | `model-00001-of-00005.safetensors` | 3,996,250,744 |
| `Qwen/Qwen3-8B` (model) | `b968826d9c46dd6066d109eabc6255188de91218` | `config.json` | 728 |
| `Qwen/Qwen3-8B` (model) | `b968826d9c46dd6066d109eabc6255188de91218` | `tokenizer.json` | 11,422,654 |
| `Qwen/Qwen3-8B` (model) | `b968826d9c46dd6066d109eabc6255188de91218` | `tokenizer_config.json` | 9,732 |
| `stdlogits/rs-lenses` (model) | `27d75b156e80c34100ecbb25f83ebb60dd4870e7` | `qwen3-8b/s-lens/mid.pt` | 2,415,928,335 |
| `stdlogits/neuron-lens` (dataset) | `e31e1f9c85d727acc835166e5855a0e3b9d35e76` | `qwen3-8b/token_counts.pt` | 6,069,264 |
| `stdlogits/neuron-lens` (dataset) | `e31e1f9c85d727acc835166e5855a0e3b9d35e76` | `qwen3-8b/neurons/acts/L01.parquet` | 16,416,530 |
| `stdlogits/neuron-lens` (dataset) | `e31e1f9c85d727acc835166e5855a0e3b9d35e76` | `qwen3-8b/neurons/acts/L02.parquet` | 16,454,027 |
| `stdlogits/neuron-lens` (dataset) | `e31e1f9c85d727acc835166e5855a0e3b9d35e76` | `qwen3-8b/neurons/acts/L03.parquet` | 17,959,181 |

`lab_artifacts.py` encodes these pins and refuses to use a file with the
wrong size or wrong HF `.cache/huggingface/download/*.metadata` provenance.

## SHA-256 of the three activation tables (observed)

| File | SHA-256 |
|---|---|
| `qwen3-8b/neurons/acts/L01.parquet` | `17424cd15472e518b5c5b58a8ce2fe1bd482a49153038378d24564f8e6abb347` |
| `qwen3-8b/neurons/acts/L02.parquet` | `1c5b1a9be644af5ca9393e4ed45c48c64b4bd1e86a9fd3cd8fefde49a8dfb7b9` |
| `qwen3-8b/neurons/acts/L03.parquet` | `afeddd3c7bc082d22bbf3525da7c12d956e89cccea0187ade56071c9db1d1870` |

Recorded for cross-checking — authoritative identity is the HF revision pin.
