"""Files of a run: JSON, actor checkpoints and their hashes, progress records."""
import hashlib
import json
import time
from pathlib import Path

import torch

from ..model import DecoderTransformer


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def state_hash(model):
    """SHA-256 of all parameters: two actors with the same hash are bit-identical."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_actor(path, model, step, **extra):
    torch.save(dict(state=model.state_dict(), config=model.config, step=step,
                    actor_sha256=state_hash(model), **extra), path)


def load_actor(path):
    checkpoint = torch.load(path, weights_only=True)
    model = DecoderTransformer(**checkpoint['config'])
    model.load_state_dict(checkpoint['state'])
    if state_hash(model) != checkpoint['actor_sha256']:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return model


def write_progress(output, trace, step, updates, started):
    """Save the per-update trace so far and a small status file a monitor can poll."""
    write_json(Path(output) / 'trace.json', trace)
    write_json(Path(output) / 'status.json', dict(state='complete' if step == updates else 'running',
                                                  step=step, seconds=time.monotonic() - started))
