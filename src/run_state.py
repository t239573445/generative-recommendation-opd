"""Record input identities and protect each RecIF run directory."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os


def stream_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_fingerprint(folder):
    files = sorted(path for path in folder.iterdir()
                   if path.suffix in {".safetensors", ".bin", ".json", ".txt", ".jinja"})
    # Keep a single identity for resume safety without writing a model file list.
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(stream_hash(path)))
    return digest.hexdigest()


@contextmanager
def locked_run(folder, config, resume):
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    # Lock the directory inode so concurrent --resume callers cannot both take an optimizer step.
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = folder / "config.json"
        payload = json.dumps(config, indent=2, sort_keys=True) + "\n"
        if resume:
            if not config_path.is_file() or json.loads(config_path.read_text()) != config:
                raise ValueError("Cannot resume: run configuration or input fingerprints differ")
        else:
            pending = folder / "config.partial"
            pending.write_text(payload)
            pending.replace(config_path)
        yield hashlib.sha256(payload.encode()).hexdigest()
    finally:
        os.close(descriptor)


def committed(folder):
    return sorted(folder.glob("step-" + "[0-9]" * 8 + ".pt"))
