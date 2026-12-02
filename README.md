# neuron-lens firing-averaged RelP direction (Qwen3-8B L1–L3)

A small weights-only replication-extension study that answers one explicit
open question in [`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens)
at pinned revision
[`f6db2257…`](https://github.com/stdlogits/neuron-lens/tree/f6db22579cf66eedd231459b285086dd1dd18ac5),
`docs/findings.md:2354–2355`:

> Whether the firing-averaged RelP direction (the gate's and `up`'s weights
> set by each firing's activation) improves on the up row at L1–L3 (§7).

**Answer (summarised, full write-up in [`REPORT.md`](REPORT.md)):** no. Under
three natural aggregators (mean / median / per-firing-unit average), with the
author's own preprocessing from `scripts/checks/lobe_reads.py`, the firing-
averaged RelP direction is substantially worse than the bare up row on modal-
token percentile and top-64 coverage at L1, L2 and L3.

| Layer | up_only modal% | mean | median | firingunit |
|---|---:|---:|---:|---:|
| L1 | **77.60** | 40.69 | 46.08 | 44.03 |
| L2 | **69.71** | 59.42 | 60.91 | 60.46 |
| L3 | **74.12** | 58.25 | 62.57 | 61.25 |

All per-layer scoring records are under [`results/`](results/).

## What this is and isn't

- **Weights-only, no inference.** No model forward pass; uses the released
  activation catalog, S-mid lens, and Qwen3-8B weight shard 1 for layers 0–4.
- **Same-catalog, not held-out.** The direction is defined on and scored
  against the same catalog firings; this is not independent-corpus
  generalisation.
- **Single-operationalisation sensitivity sweep.** The author named the
  direction but not the aggregation rule. This study sweeps three natural
  choices; a positive variant under a different, author-unanamed rule
  (activation-weighted, fitted coefficients, raw-residual Jacobian) is not
  ruled out.

## Reproducing

### Environment

Python 3.11+. The reproduction was run on macOS with Apple Silicon (MPS)
using `/opt/anaconda3/bin/python` (torch 2.11, pyarrow 26, transformers 5.x,
safetensors 0.8, huggingface_hub 2.4).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Artifacts (~6.5 GB on first run)

Fetches the exact pinned revisions listed in `PROVENANCE.md`. Downloads only
the files actually needed for the L1–L3 experiment (shard 1 of Qwen3-8B,
S-mid lens, token counts, three activation tables).

```bash
python scripts/fetch_artifacts.py --artifact-root ./artifacts --layers 1 2 3
```

### Scoring

Each `(aggregator, layer)` combination runs in ~90 s on MPS. Writes per-
layer JSONs into `results/`.

```bash
# baseline + firing-averaged mean
UNIT_NORMALIZE=1 AGGREGATOR=mean       LAYERS=1,2,3 \
  python run_firing_averaged_extension.py

UNIT_NORMALIZE=1 AGGREGATOR=median     LAYERS=1,2,3 \
  python run_firing_averaged_extension.py

UNIT_NORMALIZE=1 AGGREGATOR=firingunit LAYERS=1,2,3 \
  python run_firing_averaged_extension.py
```

`UNIT_NORMALIZE=0` keeps raw γ-folded rows (not `lobe_reads.py`'s
preprocessing); verified to agree with `UNIT_NORMALIZE=1` for the mean
aggregator within the last reported digit on every cell.

## File layout

```
.
├── README.md                              — this file
├── REPORT.md                              — the short write-up
├── PROVENANCE.md                          — pinned revisions and byte sizes
├── LICENSE                                — MIT
├── requirements.txt
├── lab_core.py                            — baseline helper (load_context,
│                                             evaluate_direction, paired_metrics)
├── lab_artifacts.py                       — artifact pins + validation
├── run_firing_averaged_extension.py       — the scoring harness
├── scripts/
│   └── fetch_artifacts.py                 — explicit pinned HF downloads
└── results/
    ├── result-L0{1,2,3}-unitnorm-mean.json
    ├── result-L0{1,2,3}-unitnorm-median.json
    ├── result-L0{1,2,3}-unitnorm-firingunit.json
    ├── result-L0{1,2,3}-rawrows-mean.json  — sensitivity: raw γ-folded rows
    └── summary.json
```

## Credit

The underlying interpretability work, baseline methodology, open question,
and reference implementation are
[`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens).
This repository contributes only the extension scoring at L1–L3.
