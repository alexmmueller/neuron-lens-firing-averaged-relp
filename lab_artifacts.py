"""Explicit pinned public artifact I/O. No downloads or filesystem work on import."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile

CODE_REV = 'f6db22579cf66eedd231459b285086dd1dd18ac5'
MODEL_REV = 'b968826d9c46dd6066d109eabc6255188de91218'
LENS_REV = '27d75b156e80c34100ecbb25f83ebb60dd4870e7'
CATALOG_REV = 'e31e1f9c85d727acc835166e5855a0e3b9d35e76'


@dataclass(frozen=True)
class Pin:
    """Immutable artifact identity; size is bytes, sha256 is optional hex."""
    repo: str
    revision: str
    repo_type: str
    filename: str
    size: int
    sha256: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', self.repo) or not re.fullmatch(r'[a-f0-9]{40}', self.revision):
            raise ValueError('public repo and exact 40-hex revision required')
        if self.repo_type not in ('model', 'dataset') or self.size <= 0:
            raise ValueError('model/dataset and positive expected byte size required')
        p = PurePosixPath(self.filename)
        if p.is_absolute() or '..' in p.parts or not p.parts or '\\' in self.filename:
            raise ValueError('filename must stay inside artifact root')
        if self.sha256 is not None and not re.fullmatch(r'[a-f0-9]{64}', self.sha256):
            raise ValueError('sha256 must be 64 lowercase hex digits')


def baseline_pins(layers=(2,)):
    """Only one weight shard, S-mid, counts/tokenizer, and requested L1–L3 tables."""
    layers = tuple(layers)
    if not layers or len(set(layers)) != len(layers) or any(type(x) is not int or x not in (1,2,3) for x in layers):
        raise ValueError('unique layers from 1,2,3 required')
    specs = [Pin('Qwen/Qwen3-8B', MODEL_REV, 'model', name, size) for name, size in [
        ('model-00001-of-00005.safetensors',3996250744), ('config.json',728),
        ('tokenizer.json',11422654), ('tokenizer_config.json',9732)]]
    specs += [Pin('stdlogits/rs-lenses', LENS_REV, 'model','qwen3-8b/s-lens/mid.pt',2415928335),
              Pin('stdlogits/neuron-lens', CATALOG_REV,'dataset','qwen3-8b/token_counts.pt',6069264)]
    sizes = {1:16416530, 2:16454027, 3:17959181}
    return specs + [Pin('stdlogits/neuron-lens', CATALOG_REV, 'dataset',f'qwen3-8b/neurons/acts/L{x:02d}.parquet',sizes[x]) for x in layers]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


class ArtifactStore:
    """Reuse artifacts in-place; reject unknown provenance, never infer a revision.

    Root layout is ``repo.replace('/', '__')/filename``. Existing HF local-dir
    metadata must match the pin, or supply a manifest {artifacts:[Pin fields]}.
    A manifest checksum or 64-hex HF etag is verified by streaming the file.
    Downloads require an explicit fetch(..., allow_downloads=True).
    """
    def __init__(self, root, manifest=None):
        self.root = Path(root)
        self.records = [] if manifest is None else json.loads(Path(manifest).read_text())['artifacts']

    def path(self, pin):
        return self.root / pin.repo.replace('/', '__') / pin.filename

    def validate(self, pin):
        path = self.path(pin)
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; downloads are disabled by default')
        if path.stat().st_size != pin.size:
            raise ValueError(f'size mismatch: {path}')
        record = next((r for r in self.records if all(r.get(k) == getattr(pin,k) for k in ('repo','revision','repo_type','filename','size'))), None)
        sha = pin.sha256
        if record is not None:
            recorded_sha = record.get('sha256')
            if sha and recorded_sha and sha != recorded_sha:
                raise ValueError('checksum disagreement in manifest')
            sha = sha or recorded_sha
        else:
            meta = self.root/pin.repo.replace('/', '__')/'.cache/huggingface/download'/f'{pin.filename}.metadata'
            lines = meta.read_text().splitlines() if meta.is_file() else []
            if len(lines) < 2 or lines[0] != pin.revision:
                raise ValueError(f'unknown or mismatched provenance: {path}')
            if re.fullmatch(r'[a-f0-9]{64}', lines[1]):
                if sha and sha != lines[1]:
                    raise ValueError('checksum disagreement in cached metadata')
                sha = sha or lines[1]
        if sha and _sha256(path) != sha:
            raise ValueError(f'checksum mismatch: {path}')
        return path

    def fetch(self, pin, *, allow_downloads=False):
        """Validate local bytes; explicitly permitted downloads stage before publish.

        Public anonymous access uses token=False. Corrupt existing files fail
        closed instead of silently overwriting or fetching another revision.
        """
        if self.path(pin).exists() or not allow_downloads:
            return self.validate(pin)
        from huggingface_hub import hf_hub_download
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.fetch-', dir=self.root) as stage:
            staged = ArtifactStore(stage)
            folder = Path(stage)/pin.repo.replace('/', '__')
            hf_hub_download(repo_id=pin.repo, filename=pin.filename, revision=pin.revision,
                            repo_type=pin.repo_type, token=False, local_dir=folder)
            staged.validate(pin)
            target = self.path(pin)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            staged.path(pin).replace(target)
            metadata = Path('.cache/huggingface/download')/f'{pin.filename}.metadata'
            dest = self.root/pin.repo.replace('/', '__')/metadata
            dest.parent.mkdir(parents=True, exist_ok=True)
            (folder/metadata).replace(dest)
        return self.validate(pin)
