"""Download the pinned Octo checkpoint and tokenizer into the project cache."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_bootstrap import activate
activate()

from vla.octo_contract import CHECKPOINT_DIR, CHECKPOINT_REPO, CHECKPOINT_REVISION, CHECKPOINT_STEP


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, path, sha256=None):
    if path.is_file() and path.stat().st_size > 0 and (sha256 is None or _sha256(path) == sha256):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.part")
    print(f"Downloading {path.name}", flush=True)
    subprocess.run(["wget", "--quiet", "--continue", "--timeout=30", "--tries=4",
                    "-O", str(partial), url], check=True)
    if sha256 is not None and _sha256(partial) != sha256:
        partial.unlink()
        raise ValueError(f"SHA-256 verification failed for {path.name}")
    partial.replace(path)


def prepare():
    source = f"https://huggingface.co/{CHECKPOINT_REPO}/resolve/{CHECKPOINT_REVISION}"
    config_file = CHECKPOINT_DIR / "config.upstream.json"
    download(f"{source}/config.json", config_file)
    download(f"{source}/dataset_statistics.json", CHECKPOINT_DIR / "dataset_statistics.json")
    download(f"{source}/example_batch.msgpack", CHECKPOINT_DIR / "example_batch.msgpack",
             "705a7a4edc67acaa2c0fffd24b6e8ba7f49f0b73676496a19e2ce73f57bb828e")
    weights = f"{CHECKPOINT_STEP}/default/checkpoint"
    download(f"{source}/{weights}", CHECKPOINT_DIR / weights,
             "644b2d8102f6d2a3145243223a7f0cc77165486ff9da087af590d8f814152c50")

    tokenizer = CHECKPOINT_DIR.parent / "t5-base"
    tokenizer_source = "https://huggingface.co/google-t5/t5-base/resolve/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
    for filename in ("config.json", "tokenizer.json", "spiece.model"):
        download(f"{tokenizer_source}/{filename}", tokenizer / filename)
    config = json.loads(config_file.read_text())
    config["text_processor"]["kwargs"]["tokenizer_name"] = str(tokenizer)
    config["model"]["task_tokenizers"]["language"]["kwargs"]["encoder"] = str(tokenizer)
    staged = CHECKPOINT_DIR / "config.json.part"
    staged.write_text(json.dumps(config, indent=2) + "\n")
    staged.replace(CHECKPOINT_DIR / "config.json")
    print(f"Prepared checkpoint in {CHECKPOINT_DIR}")


def main():
    cache = CHECKPOINT_DIR.parent
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()


if __name__ == "__main__":
    main()
