"""Package derived map geometry and graph evidence without visual-feature caches."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "artifacts/exports"
PROFILES = ("actual_gtsam", "practice_gtsam", "practice_scipy")


def add(tar, name, content):
    info = tarfile.TarInfo(name)
    info.size = len(content)
    info.mtime = info.uid = info.gid = 0
    info.mode = 0o644
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(content))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [ROOT / "artifacts/floor_mask.npz"]
    for profile in PROFILES:
        files.extend(sorted((EXPORTS / profile).glob("*")))
    files = [p for p in files if p.is_file()]
    checksums = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    manifest = {
        "format": 1,
        "profiles": list(PROFILES),
        "historical_checkpoint": "32dd7b3b409f62e59e8479fdd44d2a5c178c7036",
        "contents": "Derived geometry, occupancy, poses, graph evidence, routes and calibration",
        "excludes": ["raw images", "target photographs", "VLAD descriptors", "SIFT features"],
        "runtime_note": "Not a complete frozen-map runtime cache; see README.",
        "sha256": checksums,
    }
    with (
        args.output.open("xb") as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as tar,
    ):
        add(tar, "MANIFEST.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        for path in files:
            add(tar, str(path.relative_to(ROOT)), path.read_bytes())
    with args.output.open("rb") as stream:
        print(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {args.output.name}")


if __name__ == "__main__":
    main()
