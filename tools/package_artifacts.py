"""Produce deterministic cache-only release tarballs; never include raw datasets."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Writer:
    def __init__(self, target):
        self.target = target
        self.sha = hashlib.sha256()

    def write(self, data):
        self.sha.update(data)
        if self.target:
            self.target.write(data)
        return len(data)

    def flush(self):
        if self.target:
            self.target.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["practice_scipy", "practice_gtsam", "actual_gtsam"])
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Omit to compute archive checksum only")
    args = parser.parse_args()
    spec = json.loads((ROOT / "artifacts/manifest.json").read_text())["profiles"][args.profile]
    for name, expected in spec["cache_sha256"].items():
        path = args.cache_dir / name
        with path.open("rb") as f:
            observed = hashlib.file_digest(f, "sha256").hexdigest()
        if observed != expected:
            raise SystemExit(f"Cache hash mismatch: {name}")
    target = args.output.open("xb") if args.output else None
    writer = Writer(target)
    try:
        with tarfile.open(fileobj=writer, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(spec["cache_sha256"]):
                path = args.cache_dir / name
                info = tarfile.TarInfo(f"{args.profile}/{name}")
                info.size = path.stat().st_size
                info.mode = 0o644
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as f:
                    tar.addfile(info, f)
    finally:
        if target:
            target.close()
    print(f"{writer.sha.hexdigest()}  {spec['bundle']}", flush=True)


if __name__ == "__main__":
    main()
