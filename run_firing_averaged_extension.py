"""Firing-averaged RelP extension at Qwen3-8B L1-L3 (one-shot experiment).

Author-posed open question (docs/findings.md:2354-2355, pin
f6db22579cf66eedd231459b285086dd1dd18ac5):
    Whether the firing-averaged RelP direction improves on the up row at L1-L3.

Operationalization (declared, not prescribed):
    For each signed pole (n, p) and its stored top firings' (g_i, v_i):
      valid: finite g_i, finite v_i, |g_i| >= 1e-6, v_i > 0 (pole-signed stored)
      alpha = mean_i( v_i / g_i )     over valid firings
      beta  = mean_i( p * SiLU(g_i) ) over valid firings
      cbar  = 0.5 * ( alpha * a + beta * b )
    where a, b are the gamma-folded raw gate/up rows (NOT unit-normalized).

Protocol inherited from the frozen baseline:
  * replace ONLY negative-lobe rows (torch.where in evaluate_direction)
  * invalid eligible rows (active negative-lobe with peaks) => STOP
  * invalid outcome-ineligible negative-lobe rows => up-only fallback (logged)
  * same S-mid lens, same kept vocabulary, same seed (=layer), same sample
    (<=1500 poles for percentile), same stream_topk kernel

Reads nothing new from the network. Writes results into
local-baseline-pilot/firing-averaged-relp/.
"""
from __future__ import annotations
import json, sys, time, os
from pathlib import Path

import torch
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lab_core import load_context, evaluate_direction, paired_metrics, _unit  # noqa: E402

ARTIFACT_ROOT = Path(os.environ.get(
    'ARTIFACT_ROOT',
    HERE / 'artifacts',
))
OUT = Path(os.environ.get('OUT', HERE / 'results'))
OUT.mkdir(parents=True, exist_ok=True)

ABS_G_MIN = 1e-6
# If True, follow the author's lobe_reads.py convention: unit-normalize
# gate/up rows separately (Euclidean, dim=1) BEFORE combining. The repo's
# three baseline candidates all use this convention.
# If False, use raw gamma-folded rows (the local-Jacobian argument).
UNIT_NORMALIZE = os.environ.get('UNIT_NORMALIZE', '1') != '0' if 'os' in dir() else True


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_raw_rows_and_tops(layer: int):
    """Return (gate_raw [n,d] FP32 CPU, up_raw [n,d] FP32 CPU, top_gate [2n,64] FP32 CPU, top_val [2n,64] FP32 CPU)."""
    from safetensors import safe_open
    shard = ARTIFACT_ROOT / 'Qwen__Qwen3-8B' / 'model-00001-of-00005.safetensors'
    with safe_open(str(shard), framework='pt', device='cpu') as t:
        gamma = t.get_tensor(f'model.layers.{layer}.post_attention_layernorm.weight').float()
        gate = t.get_tensor(f'model.layers.{layer}.mlp.gate_proj.weight').float() * gamma
        up = t.get_tensor(f'model.layers.{layer}.mlp.up_proj.weight').float() * gamma
    acts = ARTIFACT_ROOT / 'stdlogits__neuron-lens' / f'qwen3-8b/neurons/acts/L{layer:02d}.parquet'
    tbl = pq.read_table(str(acts), columns=['layer', 'neuron', 'pole', 'top_gate', 'top_val'])
    n = gate.shape[0]
    assert tbl['layer'].to_pylist() == [layer] * (2 * n)
    assert tbl['neuron'].to_pylist() == list(range(n)) * 2
    assert tbl['pole'].to_pylist() == [1] * n + [-1] * n
    top_gate = torch.tensor(tbl['top_gate'].to_pylist(), dtype=torch.float32)
    top_val = torch.tensor(tbl['top_val'].to_pylist(), dtype=torch.float32)
    assert top_gate.shape == (2 * n, 64)
    assert top_val.shape == (2 * n, 64)
    return gate, up, top_gate, top_val


@torch.no_grad()
def build_firing_averaged_rows(gate_raw: torch.Tensor, up_raw: torch.Tensor,
                                top_gate: torch.Tensor, top_val: torch.Tensor,
                                unit_normalize: bool = True,
                                aggregator: str = 'mean'):
    """Form [2n,d] firing-averaged RelP covectors.

    unit_normalize=True matches lobe_reads.py's baseline preprocessing:
    gate and up rows are each Euclidean-unit-normalized before combining.
    unit_normalize=False keeps raw gamma-folded rows (local-Jacobian frame).

    aggregator:
      * 'mean'       : arithmetic mean of per-firing coefficients (default).
      * 'median'     : element-wise median of per-firing coefficients (robust
                       to v/g outliers at small |g|).
      * 'firingunit' : build per-firing direction d_i = 0.5*(alpha_i*a + beta_i*b),
                       Euclidean-unit-normalize each d_i, then average the unit
                       vectors. Downweights outlier per-firing magnitudes.
    """
    assert aggregator in {'mean', 'median', 'firingunit'}
    n, d = gate_raw.shape
    if unit_normalize:
        a_mat = gate_raw / gate_raw.norm(dim=1, keepdim=True)
        b_mat = up_raw / up_raw.norm(dim=1, keepdim=True)
    else:
        a_mat, b_mat = gate_raw, up_raw
    poles = torch.cat([torch.ones(n), -torch.ones(n)])  # [2n]
    silu = torch.nn.functional.silu
    valid_mask = torch.isfinite(top_gate) & torch.isfinite(top_val) & (top_gate.abs() >= ABS_G_MIN) & (top_val > 0)
    counts = valid_mask.sum(dim=1)
    g_safe = torch.where(valid_mask, top_gate, torch.ones_like(top_gate))
    v_over_g = torch.where(valid_mask, top_val / g_safe, torch.full_like(top_gate, float('nan')))
    silu_g = torch.where(valid_mask, silu(top_gate), torch.full_like(top_gate, float('nan')))
    # per-firing beta_i uses the pole sign
    beta_per = poles[:, None] * silu_g  # NaN at invalid positions
    alpha_per = v_over_g                # NaN at invalid positions
    if aggregator == 'mean':
        denom = counts.clamp_min(1).float()
        alpha = torch.where(valid_mask, alpha_per, torch.zeros_like(alpha_per)).sum(dim=1) / denom
        beta = torch.where(valid_mask, beta_per, torch.zeros_like(beta_per)).sum(dim=1) / denom
        a_rep = a_mat.repeat(2, 1); b_rep = b_mat.repeat(2, 1)
        rows = 0.5 * (alpha[:, None] * a_rep + beta[:, None] * b_rep)
    elif aggregator == 'median':
        alpha = torch.tensor([torch.nanmedian(alpha_per[i][valid_mask[i]]).item() if counts[i] > 0 else float('nan')
                              for i in range(2 * n)])
        beta = torch.tensor([torch.nanmedian(beta_per[i][valid_mask[i]]).item() if counts[i] > 0 else float('nan')
                              for i in range(2 * n)])
        a_rep = a_mat.repeat(2, 1); b_rep = b_mat.repeat(2, 1)
        rows = 0.5 * (alpha[:, None] * a_rep + beta[:, None] * b_rep)
    else:  # firingunit: average of per-firing UNIT directions
        a_rep = a_mat.repeat(2, 1)  # [2n, d]
        b_rep = b_mat.repeat(2, 1)
        rows = torch.full((2 * n, d), float('nan'), dtype=torch.float32)
        for i in range(2 * n):
            if counts[i] == 0:
                continue
            idx = valid_mask[i].nonzero(as_tuple=True)[0]
            a_i = alpha_per[i, idx]  # [k]
            b_i = beta_per[i, idx]   # [k]
            per = 0.5 * (a_i[:, None] * a_rep[i][None, :] + b_i[:, None] * b_rep[i][None, :])  # [k, d]
            nrm = per.norm(dim=1, keepdim=True).clamp_min(1e-12)
            rows[i] = (per / nrm).mean(dim=0)
    finite_rows = torch.isfinite(rows).all(dim=1) & (counts > 0)
    rows = torch.where(finite_rows[:, None], rows, torch.full_like(rows, float('nan')))
    return rows, counts, finite_rows


def eligibility_mask(ctx) -> torch.Tensor:
    peaks_present = torch.tensor([bool(p) for p in ctx.peaks])
    return ctx.negative_lobe & ctx.active & peaks_present


def fill_fallback(relp_rows_cpu: torch.Tensor, ctx, up_only_rows_cpu: torch.Tensor,
                  heuristic_rows_cpu: torch.Tensor):
    """Replace invalid rows per protocol.

    Eligible negative-lobe rows that are invalid are checked separately and
    cause a hard stop. Here we fill:
      * negative-lobe background (silent / peakless / invalid) -> up-only
      * positive-lobe rows (never consumed; need finite to pass _unit) -> heuristic
    """
    nan = torch.isnan(relp_rows_cpu).any(dim=1)
    bg_mask = nan & ctx.negative_lobe.cpu()
    out = relp_rows_cpu.clone()
    out[bg_mask] = up_only_rows_cpu[bg_mask]
    nan = torch.isnan(out).any(dim=1)
    out[nan] = heuristic_rows_cpu[nan]
    assert torch.isfinite(out).all(), 'residual NaN after fallback'
    return out, int(bg_mask.sum()), int(nan.sum())


def run_layer(layer: int, device: str) -> dict:
    t0 = time.time()
    ctx = load_context(layer, str(ARTIFACT_ROOT), device=device)
    gate_raw, up_raw, top_gate, top_val = load_raw_rows_and_tops(layer)
    n, d = gate_raw.shape
    assert d == ctx.K.shape[0]
    unit_norm = os.environ.get('UNIT_NORMALIZE', '1') != '0'
    aggregator = os.environ.get('AGGREGATOR', 'mean')
    print(f'L{layer}: unit_normalize={unit_norm} aggregator={aggregator}', flush=True)
    relp_cpu, counts, finite_rows = build_firing_averaged_rows(gate_raw, up_raw, top_gate, top_val,
                                                                unit_normalize=unit_norm,
                                                                aggregator=aggregator)
    elig = eligibility_mask(ctx)
    invalid_eligible = int(((~finite_rows) & elig).sum())
    if invalid_eligible:
        rows = ((~finite_rows) & elig).nonzero().squeeze(1).tolist()[:12]
        raise RuntimeError(
            f'L{layer}: {invalid_eligible} eligible negative-lobe rows had no valid firings '
            f'(first few row IDs: {rows}); frozen protocol says STOP.'
        )
    # Up-only (CPU) fallback rows + heuristic placeholder for positive-lobe
    unit_b = _unit(up_raw.float())
    up_only_cpu = torch.cat([-unit_b, unit_b])
    heuristic_cpu = ctx.directions['heuristic'].detach().cpu().float()
    filled, bg_fallbacks, pos_fallbacks = fill_fallback(relp_cpu, ctx, up_only_cpu, heuristic_cpu)
    relp_rows = filled.to(device)
    # Score four candidates on the SAME seeded sample
    print(f'L{layer}: eligible={int(elig.sum())} bg_fallback={bg_fallbacks} pos_fill={pos_fallbacks} '
          f'valid_median={int(counts.median())} valid_min={int(counts.min())}', flush=True)
    outputs = {}
    for name, rows, label in [
        ('up_only', None, 'up_only'),
        ('heuristic', None, 'heuristic'),
        ('negative_heuristic', None, 'negative_heuristic'),
        ('firing_averaged_relp', relp_rows, 'firing_averaged_relp'),
    ]:
        tc = time.time()
        res = evaluate_direction(ctx, candidate=label, negative_rows=rows)
        m = res['metrics']
        outputs[name] = res
        print(f'  {name:>22s}  modal%={m["modal_token_percentile"]:7.3f}  '
              f'top64_raw={m["top64_raw_coverage"]:.4f}  top64_z={m["top64_z_coverage"]:.4f}  '
              f'[{time.time()-tc:.1f}s]', flush=True)
    paired = {name: {k: v for k, v in paired_metrics(outputs['up_only'], outputs[name]).items()
                      if k != 'per_pole'}
              for name in ['heuristic', 'negative_heuristic', 'firing_averaged_relp']}
    for name, d_ in paired.items():
        print(f'  DELTA vs up_only  {name:>22s}  raw={d_["raw_coverage_delta"]:+.4f}  '
              f'z={d_["z_coverage_delta"]:+.4f}', flush=True)
    payload = {
        'layer': layer,
        'device': device,
        'elapsed_s': time.time() - t0,
        'extension_formula': '0.5 * (mean(v/g) * gate + mean(p*silu(g)) * up); raw gamma-folded rows; mean over valid top firings',
        'validity_rule': {'abs_g_min': ABS_G_MIN, 'require': ['finite_g', 'finite_v', 'v_positive_signed']},
        'eligible_rows': int(elig.sum()),
        'background_fallbacks_up_only': bg_fallbacks,
        'positive_lobe_fills_heuristic_placeholder': pos_fallbacks,
        'valid_firing_counts': {'min': int(counts.min()), 'median': int(counts.median()), 'max': int(counts.max())},
        'per_candidate_metrics': {k: v['metrics'] for k, v in outputs.items()},
        'per_candidate_config': {k: v['config'] for k, v in outputs.items()},
        'paired_vs_up_only': paired,
        'provenance': outputs['up_only']['provenance'],
    }
    suffix = ('-unitnorm' if unit_norm else '-rawrows') + f'-{aggregator}'
    out_file = OUT / f'result-L{layer:02d}{suffix}.json'
    out_file.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f'  saved {out_file} ({time.time()-t0:.1f}s total)\n', flush=True)
    return payload


def main():
    layers = [int(x) for x in os.environ.get('LAYERS', '2,1,3').split(',')]
    device = os.environ.get('DEVICE', pick_device())
    print(f'layers={layers} device={device}', flush=True)
    results = {}
    for L in layers:
        results[L] = run_layer(L, device)
    # Compact summary
    summary = {
        'layers': layers,
        'device': device,
        'summary': {L: {'candidate_metrics': r['per_candidate_metrics'],
                         'paired_vs_up_only': r['paired_vs_up_only']}
                     for L, r in results.items()},
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print('wrote summary.json', flush=True)


if __name__ == '__main__':
    main()
