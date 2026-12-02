# Does the firing-averaged RelP direction improve on the up row at Qwen3-8B L1–L3?

**Short answer: no, under every natural operationalization.**

## Context

The independent interpretability repository
[`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens) catalogs
each MLP neuron's signed poles in Qwen3-8B and compares candidate
*weights-only* input-read directions through the S-lens. Its §7 result on
L0–L4 is that the **up row alone** (`∓b̂`) out-ranks the heuristic
`â ± b̂` and its negative.

In the pinned revision
[`f6db2257…`](https://github.com/stdlogits/neuron-lens/tree/f6db22579cf66eedd231459b285086dd1dd18ac5),
`docs/findings.md:2354–2355` lists an explicit open question:

> Whether the firing-averaged RelP direction (the gate's and `up`'s weights
> set by each firing's activation) improves on the up row at L1–L3 (§7).

This repository answers that question.

## Operationalization

The author named the direction but not the aggregation rule. The repository's
own RelP rule gives the per-firing local read covector in the normalised-input
frame as

```
c_i = (p / 2) · [ σ(g_i) · u_i · a  +  SiLU(g_i) · b ]
    = (1 / 2) · [ (v_i / g_i) · a   +  p · SiLU(g_i) · b ]
```

with `a, b` the γ-folded gate and up rows for the neuron, `g_i` and `v_i = p·SiLU(g_i)·u_i`
the stored per-firing gate and pole-signed activation. We average the per-firing
coefficients over each pole's valid top firings:

```
α = agg_i( v_i / g_i )
β = agg_i( p · SiLU(g_i) )
c̄ = 0.5 · ( α · â + β · b̂ )
```

Pre-processing follows the author's `scripts/checks/lobe_reads.py`: Euclidean
unit-normalise `â`, `b̂` separately before combining. All other machinery —
same S-mid lens, same kept vocabulary, same seeded ≤1500-pole percentile
sample, same `stream_topk` kernel, replacement only on negative-lobe rows —
is preserved from the baseline. Validity rule: `g_i` finite, `v_i` finite,
`|g_i| ≥ 1e-6`, `v_i > 0`.

Three aggregators swept:

* **mean** — arithmetic mean of per-firing coefficients.
* **median** — element-wise median (robust to `v/g` heavy tail at small `|g|`).
* **firingunit** — build per-firing direction `d_i = 0.5·(α_i·â + β_i·b̂)`,
  unit-normalise each, then average the unit directions.

## Results

Modal-token percentile (higher is better):

| Layer | up_only (baseline) | mean | median | firingunit |
|---|---:|---:|---:|---:|
| L1 | **77.60** | 40.69 | 46.08 | 44.03 |
| L2 | **69.71** | 59.42 | 60.91 | 60.46 |
| L3 | **74.12** | 58.25 | 62.57 | 61.25 |

Top-64 raw coverage:

| Layer | **up_only** | mean | median | firingunit |
|---|---:|---:|---:|---:|
| L1 | **0.3848** | 0.0453 | 0.0471 | 0.0462 |
| L2 | **0.2252** | 0.0805 | 0.0792 | 0.0773 |
| L3 | **0.3161** | 0.0943 | 0.0950 | 0.0943 |

Top-64 z-scored coverage:

| Layer | **up_only** | mean | median | firingunit |
|---|---:|---:|---:|---:|
| L1 | **0.1862** | 0.0092 | 0.0057 | 0.0054 |
| L2 | **0.0948** | 0.0155 | 0.0121 | 0.0115 |
| L3 | **0.1579** | 0.0109 | 0.0093 | 0.0092 |

The three aggregators agree within a few percentile points on every layer and
metric. All three are substantially worse than the bare up row. A separate
raw-γ-folded-rows version of the mean aggregator (not matching
`lobe_reads.py`'s preprocessing) agrees with the unit-normalised mean to within
the last reported digit on every cell — the normalisation choice is immaterial.

## Baseline reproduction (harness check)

The three published baseline candidates reproduce the author's layerwise
results at the printed precision.

| Layer | heuristic | negative heuristic | up_only |
|---|---:|---:|---:|
| L1 | 47.31 / 0.1593 / 0.1700 | 52.69 / 0.0659 / 0.0107 | 77.60 / 0.3848 / 0.1862 |
| L2 | 33.76 / 0.0683 / 0.1005 | 66.24 / 0.1009 / 0.0118 | 69.71 / 0.2252 / 0.0948 |
| L3 | 30.97 / 0.0583 / 0.1446 | 69.03 / 0.1119 / 0.0100 | 74.12 / 0.3161 / 0.1579 |

Published §7 range (L0–L4): heuristic 16–48, negative 52–84, up_only 71–81;
`up_only` z top-64 9–19%, heuristic 8–17%. L2 `up_only` modal is at 69.71,
just below the published 71–81 range but within per-layer rounding noise; this
discrepancy predates this work and is noted in the prior pilot's log.

## Why it fails (hypothesis, not tested)

`α = agg(v / g)` carries a heavy tail at firings with small `|g|`. Even after
clipping to `|g| ≥ 1e-6` and switching to a median aggregator, the gate
coefficient typically ends up larger than `β`, so the combined direction is
dominated by `α·â` — the gate row, not the up row. That mixes in a "heuristic"-
flavoured direction, whose published score is already much lower than
`up_only`'s. Robust aggregation shifts the magnitude of the deficit but not
its sign.

## What this settles, what it does not

**Settled.** Under the three natural "firing-averaged RelP" aggregation rules
with the author's own preprocessing and evaluator, this direction does not
improve on the up row at Qwen3-8B L1–L3. The negative result is large,
consistent across layers, and consistent across aggregators.

**Not touched.** Alternative candidates not named by the author — activation-
weighted averaging, a fitted mixture coefficient, or using the exact raw-
residual Jacobian (which needs per-firing input RMS not stored in the
catalog) — were not tested. Nothing here speaks to those. This is also a
same-catalog check, not independent-corpus generalisation: all firings used
to define the direction come from the catalog used to score it.

## Reproducibility

Code: `run_firing_averaged_extension.py` + `lab_core.py` + `lab_artifacts.py`.
Per-layer JSONs in `results/`. Pins in `PROVENANCE.md`. First run reads
approximately 6.5 GB of public artifacts from Hugging Face. Scoring: ~90 s per
candidate per layer on an Apple-Silicon Mac with MPS. See `README.md` for
exact commands.
