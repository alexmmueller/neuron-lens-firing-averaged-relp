"""Readable baseline math; importing this module performs no I/O or experiments.

Arithmetic follows pinned lobe_reads.py and readout.s_tops. No firing-averaged
candidate is implemented. Scores are rankings, not calibrated probabilities.
"""
import ast
import re
import torch
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import uuid
from lab_artifacts import ArtifactStore, baseline_pins, CODE_REV


@torch.no_grad()
def load_context(layer, artifact_root, device='cpu', *, manifest=None, tokenizer=None):
    """Explicit local-only I/O: load ONE L1–L3 baseline layer, never a model.

    Artifacts are validated in place, not copied. torch payloads use safe
    weights_only=True and mmap=True; safetensors maps only named weights.
    K may be a dict keyed by layer: do not stack or upcast the full payload.
    ``tokenizer`` is an optional already-loaded decoder for small fixtures.
    """
    pins = baseline_pins((layer,))
    store = ArtifactStore(artifact_root, manifest=manifest)
    locations = {p.filename:store.fetch(p) for p in pins}
    model_dir = Path(artifact_root)/'Qwen__Qwen3-8B'
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    counts = torch.load(locations['qwen3-8b/token_counts.pt'], map_location='cpu', weights_only=True, mmap=True)['counts']
    if counts.ndim != 1 or not bool(torch.isfinite(counts).all()) or bool((counts < 0).any()):
        raise ValueError('counts must be a finite nonnegative vector')
    ids = (counts >= 5).nonzero().squeeze(1)
    keep = torch.tensor([i for i in ids.tolist() if '\ufffd' not in tokenizer.decode([i])],dtype=torch.long)
    if not len(keep):
        raise ValueError('no usable vocabulary')
    index = {}
    for row, token in enumerate(keep.tolist()):
        index.setdefault(tokenizer.decode([token],skip_special_tokens=True).strip().lower(),[]).append(row)
    lens = torch.load(locations['qwen3-8b/s-lens/mid.pt'], map_location='cpu',weights_only=True,mmap=True)
    K = lens['K'][layer].float().to(device)
    from safetensors import safe_open
    with safe_open(locations['model-00001-of-00005.safetensors'],framework='pt',device='cpu') as tensors:
        embedding = tensors.get_tensor('model.embed_tokens.weight')[keep].float()
        embedding = (embedding-embedding.mean(0)).to(device,torch.float16)
        gamma = tensors.get_tensor(f'model.layers.{layer}.post_attention_layernorm.weight').float()
        gate = tensors.get_tensor(f'model.layers.{layer}.mlp.gate_proj.weight').float()*gamma
        up = tensors.get_tensor(f'model.layers.{layer}.mlp.up_proj.weight').float()*gamma
    directions = candidate_directions(gate.to(device),up.to(device))
    import pyarrow.parquet as pq
    table = pq.read_table(locations[f'qwen3-8b/neurons/acts/L{layer:02d}.parquet'],
        columns=['layer','neuron','pole','neg_lobe','act_top','peak_tokens']).to_pydict()
    n = len(gate)
    if table['layer'] != [layer]*(2*n) or table['neuron'] != list(range(n))*2 or table['pole'] != [1]*n+[-1]*n:
        raise ValueError('catalog layer/neuron/pole order mismatch')
    neg = torch.tensor(table['neg_lobe'],dtype=torch.float32)
    act = torch.tensor(table['act_top'],dtype=torch.float32)
    if not bool(torch.isfinite(neg).all() and torch.isfinite(act).all()):
        raise ValueError('catalog masks require finite inputs')
    _matrix(K, 'K'); _matrix(embedding, 'embedding')
    if K.shape != (gate.shape[1],gate.shape[1]):
        raise ValueError('K shape mismatch')
    provenance = {'code_revision':CODE_REV,'artifacts':[asdict(p) for p in pins],
                  'artifact_root':str(Path(artifact_root).resolve()),'device':str(device),
                  'torch_version':str(torch.__version__),'full_model_instantiated':False,
                  'inference':False,'training':False,'extension_constructed_by_loader':False}
    return BaselineContext(layer, embedding, K, directions, neg>.5, act>=.05,
                           [parse_peaks(s,index) for s in table['peak_tokens']], provenance)


def save_result(result, output_root, *, allow_write=False):
    """Explicit output gate, UUID filename and exclusive creation; never overwrite."""
    if not allow_write:
        raise PermissionError('result writes require allow_write=True')
    if 'config' not in result or 'provenance' not in result:
        raise ValueError('result must include config and provenance')
    payload = json.dumps(result,indent=2,allow_nan=False)+'\n'
    root = Path(output_root)
    root.mkdir(parents=True,exist_ok=True)
    target = root/f'result-{uuid.uuid4().hex}.json'
    with target.open('x') as handle:
        handle.write(payload)
    return target


def _unit(rows):
    _matrix(rows, 'rows')
    norm = rows.norm(dim=1, keepdim=True)
    if bool((norm == 0).any()):
        raise ValueError('zero direction cannot be normalized')
    return rows / norm


def candidate_directions(gate, up):
    """Gamma-weighted [neurons,d] rows → three [2*neurons,d] candidates.

    Normalize gate/up separately Euclideanly. Pole order: positive then negative.
    """
    _matrix(gate, 'gate'); _matrix(up, 'up')
    if gate.shape != up.shape or gate.device != up.device:
        raise ValueError('gate/up shapes and devices must match')
    a, b = _unit(gate.float()), _unit(up.float())
    main = torch.cat([a+b, a-b])
    return {'heuristic': main, 'negative_heuristic': -main, 'up_only': torch.cat([-b,b])}


@dataclass
class BaselineContext:
    """One layer: centered FP16 embedding [v,d], S-mid K [d,d], directions
    [2*n,d], CPU boolean masks [2*n], one list of peak groups per pole."""
    layer: int
    embedding: torch.Tensor
    K: torch.Tensor
    directions: dict
    negative_lobe: torch.Tensor
    active: torch.Tensor
    peaks: list
    provenance: dict


def _mask(mask, n):
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != (n,):
        raise ValueError(f'mask must be boolean shape ({n},)')


@torch.no_grad()
def evaluate_direction(context, candidate='heuristic', *, negative_rows=None, k=64,
                       chunk=256, sample_size=1500, progress=None):
    """Score fixed [2*n,d] covectors, replacing ONLY negative-lobe rows.

    Learner-supplied negative_rows must already be constructed; this does not
    implement an extension. Ordinary poles stay heuristic in layer z moments.
    Modal percentile: FP32, strict '<', CPU randperm seed=layer, <=1500 poles.
    Coverage: FP16 products with FP32 moments, all eligible poles.
    Returns JSON-compatible aggregate and paired-pole-ready records.
    """
    c = context
    main = c.directions['heuristic']
    _matrix(main, 'heuristic'); _matrix(c.K, 'K'); _matrix(c.embedding, 'embedding')
    n, d = main.shape
    _mask(c.negative_lobe, n); _mask(c.active, n)
    if n % 2 or c.K.shape != (d,d) or c.embedding.shape[1] != d or len(c.peaks) != n:
        raise ValueError('context shape mismatch')
    if c.K.device != main.device or c.embedding.device != main.device:
        raise ValueError('context device mismatch')
    if type(sample_size) is not int or not 1 <= sample_size <= 1500:
        raise ValueError('sample_size must be 1..1500')
    neg = c.directions[candidate] if negative_rows is None else negative_rows
    _matrix(neg, 'negative_rows')
    if neg.shape != main.shape or neg.device != main.device:
        raise ValueError('negative_rows must match heuristic shape and device')
    for groups in c.peaks:
        for group in groups:
            if not group or any(type(i) is not int or not 0 <= i < len(c.embedding) for i in group):
                raise ValueError('invalid kept-vocabulary peak ID')
    selected = [i for i in range(n) if c.negative_lobe[i] and c.active[i] and c.peaks[i]]
    if not selected:
        raise ValueError('no eligible negative-lobe poles')
    sample = torch.tensor(selected)[torch.randperm(len(selected), generator=torch.Generator().manual_seed(c.layer))[:sample_size]]
    rows = torch.where(c.negative_lobe.to(main.device)[:,None], neg, main)
    cov = _unit(rows.float() @ c.K.float())
    tops = stream_topk(cov, c.embedding, k=k, chunk=chunk, progress=progress)
    percentiles = {}
    for start in range(0, len(sample), chunk):
        ids = sample[start:start+chunk].tolist()
        sampled = _unit(neg[ids].float() @ c.K.float())
        first = torch.tensor([c.peaks[i][0][0] for i in ids], device=main.device)
        scores = sampled @ c.embedding.float().T
        vals = (scores < scores.gather(1,first[:,None])).float().mean(1)
        percentiles.update(zip(ids, vals.cpu().tolist()))
        del scores, sampled, vals
        _sync(main.device)
    per_pole = []
    for i in selected:
        targets = {j for group in c.peaks[i] for j in group}
        record = {'row':i, 'neuron':i % (n//2), 'pole':1 if i < n//2 else -1,
                  'modal_token_percentile':None if i not in percentiles else 100*percentiles[i]}
        for kind in ('raw','z'):
            record[f'top{k}_{kind}_hit'] = bool(targets & set(tops[kind][0][i].tolist()))
        per_pole.append(record)
    metrics = {'modal_token_percentile':100*torch.tensor(list(percentiles.values()),dtype=torch.float32,device=main.device).mean().item()}
    for kind in ('raw','z'):
        metrics[f'top{k}_{kind}_coverage'] = sum(p[f'top{k}_{kind}_hit'] for p in per_pole)/len(per_pole)
    return {'candidate':candidate, 'layer':c.layer, 'metrics':metrics, 'per_pole':per_pole,
            'sample_rows':sample.tolist(), 'config':{'k':k,'chunk':chunk,'sample_size':sample_size,
                'seed':c.layer,'percentile_dtype':'float32','topk_dtype':'float16',
                'moments_dtype':'float32','eligible_poles':len(selected)},
            'provenance':dict(c.provenance, learner_rows_supplied=negative_rows is not None)}


def paired_metrics(reference, candidate):
    """Candidate-minus-reference outcomes on identical pole IDs and sample."""
    if reference['layer'] != candidate['layer'] or reference['sample_rows'] != candidate['sample_rows'] or reference['config'] != candidate['config']:
        raise ValueError('paired evaluation requires same layer, sample and configuration')
    left, right = reference['per_pole'], candidate['per_pole']
    if [p['row'] for p in left] != [p['row'] for p in right]:
        raise ValueError('paired pole rows must agree')
    k = reference['config']['k']
    pairs = []
    for a,b in zip(left,right):
        p = {'row':a['row']}
        for kind in ('raw','z'):
            p[f'{kind}_hit_delta'] = int(b[f'top{k}_{kind}_hit'])-int(a[f'top{k}_{kind}_hit'])
        p['percentile_delta'] = None if a['modal_token_percentile'] is None else b['modal_token_percentile']-a['modal_token_percentile']
        pairs.append(p)
    return {'per_pole':pairs, **{f'{kind}_coverage_delta':sum(p[f'{kind}_hit_delta'] for p in pairs)/len(pairs) for kind in ('raw','z')}}


def parse_peaks(text, index):
    """Parse author ``repr(token)×count | ...`` into kept-vocabulary ID groups.

    ``index`` maps stripped/lowercase text to *kept-row* IDs, not tokenizer IDs.
    Counts determine stored order; the first usable group is the modal target.
    Only literal strings are accepted; no evaluation of executable expressions.
    """
    out = []
    for part in str(text).split(' | '):
        match = re.match(r'^(.*)×(\d+)$', part.strip())
        if match:
            try:
                token = ast.literal_eval(match[1])
                if isinstance(token, str) and index.get(token.strip().lower()):
                    out.append(index[token.strip().lower()])
            except (ValueError, SyntaxError):
                pass
    return out


def _matrix(x, name):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or min(x.shape) == 0:
        raise ValueError(f'{name} must be a nonempty rank-2 tensor')
    if not x.is_floating_point() or not bool(torch.isfinite(x).all()):
        raise ValueError(f'{name} must contain finite floating-point values')


def _sync(device):
    if torch.device(device).type == 'mps':
        torch.mps.synchronize()


@torch.no_grad()
def stream_topk(cov, emb, k=64, chunk=256, progress=None):
    """Two-pass author kernel, bounded to ``chunk × vocabulary`` scores.

    cov [poles,d], emb [vocabulary,d] FP16. Products use FP16, accumulation
    FP32. z=(score-mean_across_all_poles)/sqrt(max(E[s²]-E[s]²,1e-12)).
    Returns {raw|z: (CPU row IDs [poles,k], CPU scores [poles,k])}.
    MPS barriers after each chunk bound queued temporary allocations.
    """
    _matrix(cov, 'cov'); _matrix(emb, 'emb')
    if cov.shape[1] != emb.shape[1] or cov.device != emb.device or emb.dtype != torch.float16:
        raise ValueError('cov/emb width and device must agree; emb must be FP16')
    if not isinstance(chunk, int) or chunk < 1 or not isinstance(k, int) or not 1 <= k <= len(emb):
        raise ValueError('positive chunk and 1 <= k <= vocabulary required')
    n = len(cov)
    total = torch.zeros(len(emb), device=cov.device, dtype=torch.float32)
    square = torch.zeros_like(total)
    for start in range(0, n, chunk):
        scores = (cov[start:start+chunk].half() @ emb.T).float()
        if not bool(torch.isfinite(scores).all()):
            raise ValueError('nonfinite FP16 product')
        total += scores.sum(0)
        square += scores.square().sum(0)
        del scores
        _sync(cov.device)
        if progress: progress('moments', start, n)
    mean = total / n
    std = (square / n - mean.square()).clamp_min(1e-12).sqrt()
    out = {kind: [[], []] for kind in ('raw', 'z')}
    for start in range(0, n, chunk):
        scores = (cov[start:start+chunk].half() @ emb.T).float()
        for kind, values in [('raw', scores), ('z', (scores-mean)/std)]:
            top = values.topk(k, dim=1)
            out[kind][0].append(top.indices.cpu())
            out[kind][1].append(top.values.cpu())
        del scores, values, top
        _sync(cov.device)
        if progress: progress('topk', start, n)
    return {kind: tuple(torch.cat(part) for part in parts) for kind, parts in out.items()}
