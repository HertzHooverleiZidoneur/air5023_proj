"""Cache hash-verified files from the pinned vendors or a local mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

from audit_assets import DEFAULT_ASSETS_ROOT, asset_path, load_lock, locked_files, sha256


LFS_HEADER = b"version https://git-lfs.github.com/spec/v1\n"


def receive(temporary, source_root, repository, commit, relative):
    if source_root is not None:
        source = asset_path(source_root, f"{repository}/{relative}")
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, temporary)
        return

    pinned_path = quote(f"{repository}/{commit}/{relative}", safe="/")
    with urlopen(f"https://raw.githubusercontent.com/{pinned_path}", timeout=30) as stream:
        header = stream.read(len(LFS_HEADER))
        if header != LFS_HEADER:
            temporary.write(header)
            shutil.copyfileobj(stream, temporary)
            return

    with urlopen(f"https://media.githubusercontent.com/media/{pinned_path}", timeout=60) as stream:
        shutil.copyfileobj(stream, temporary)


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")


def cache_file(assets_root, source_root, entry):
    repository, commit, relative, expected = entry
    label = f"{repository}/{relative}"
    try:
        path = asset_path(assets_root, label)
        if path.exists():
            verify(path, expected)
            return "reused", label

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                receive(temporary, source_root, repository, commit, relative)
                temporary.flush()
                verify(pending, expected)
                try:
                    os.link(pending, path)
                except FileExistsError:
                    verify(path, expected)
                    return "reused", label
            finally:
                pending.unlink(missing_ok=True)
        return "copied", label
    except (OSError, ValueError) as exc:
        return "failed", f"{label}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--from-dir", type=Path, help="local mirror with owner/repo/path layout")
    args = parser.parse_args()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda entry: cache_file(args.assets_root, args.from_dir, entry),
            locked_files(load_lock()),
        ))
    errors = [message for status, message in results if status == "failed"]
    print(f"Assets: {sum(s == 'copied' for s, _ in results)} copied, "
          f"{sum(s == 'reused' for s, _ in results)} reused, {len(errors)} failed")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
