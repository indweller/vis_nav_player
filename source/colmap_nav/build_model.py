"""
Offline COLMAP reconstruction of a recording's exploration routes.

    uv run source/colmap_nav/build_model.py --data data/eval/dev_like/10-c1
    uv run source/colmap_nav/build_model.py --data <dir> --mapper global|incremental|both

Under <data>/colmap/: images/ (symlinks r<route>_<frame>.jpg to traj_<route>/<frame>.jpg for every
stride-th frame, config.frame_stride), database.db (SIFT features, the map agent's frozen poses as
position priors, sequential then spatial matching on them), sparse/<mapper>/<model>/ (the global
mapper, GLOMAP, and the incremental one, both from that database; priors are not used in mapping or
bundle adjustment, and the intrinsics stay fixed), timings.json and frames_<mapper>.npz (route,
frame, registered, model, and the planar pose in the map agent's frame of every stride-th
frame, from the largest model aligned to the map agent's poses). Everything is rebuilt on every run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import pycolmap
from colmap_nav import config
from colmap_nav.align import (
    camera_arrays,
    fit_plane,
    image_name,
    parse_name,
    planar_poses,
    robust_sim2,
)
from frozen_map import MAP_NAME

DEFAULT = "data/eval/dev_like/10-c1"


def routes_of(data: Path) -> list[Path]:
    return sorted(data.glob("traj_*"), key=lambda p: int(p.name.split("_")[1]))


def link_images(data: Path, images: Path, stride: int) -> list[str]:
    """Symlinks every stride-th frame of every route; the names, in route then frame order."""
    shutil.rmtree(images, ignore_errors=True)
    images.mkdir(parents=True)
    names = []
    folders = routes_of(data)
    assert len(folders) <= 10, "names r<route>_ sort by route only up to 10 routes"
    for route, folder in enumerate(folders):
        frames = sorted(int(p.stem) for p in folder.glob("*.jpg"))
        for frame in frames[::stride]:
            name = image_name(route, frame)
            (images / name).symlink_to((folder / f"{frame}.jpg").resolve())
            names.append(name)
    return names


def write_priors(db_path: Path, data: Path) -> None:
    """The map agent's frozen pose (x, y, 0) of every image as its position prior."""
    with np.load(data / MAP_NAME) as saved:
        poses = {r: saved[f"poses_{r}"] for r in range(len(routes_of(data)))}
    with pycolmap.Database.open(db_path) as db:
        for im in db.read_all_images():
            route, frame = parse_name(im.name)
            prior = pycolmap.PosePrior()
            prior.corr_data_id = im.data_id
            prior.position = np.array([*poses[route][frame, :2], 0.0])
            prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
            db.write_pose_prior(prior)


def sparse_models(out: Path) -> dict[int, Path]:
    return {int(p.name): p for p in out.iterdir() if p.is_dir() and p.name.isdigit()}


def timed(timings: dict, key: str, fn, *args, **kwargs):
    print(f"{key} ...", flush=True)
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    timings[key] = round(time.perf_counter() - t0, 1)
    print(f"{key}: {timings[key]} s", flush=True)
    return result


def run_global(db: Path, images: Path, out: Path) -> None:
    opts = pycolmap.GlobalPipelineOptions()
    opts.mapper.bundle_adjustment.refine_focal_length = False
    opts.mapper.bundle_adjustment.refine_principal_point = False
    opts.mapper.bundle_adjustment.refine_extra_params = False
    opts.mapper.bundle_adjustment.ceres.use_gpu = False
    opts.mapper.global_positioning.use_gpu = False
    pycolmap.global_mapping(db, images, out, opts)


def run_incremental(db: Path, images: Path, out: Path) -> None:
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_use_gpu = False
    opts.use_prior_position = False
    opts.max_runtime_seconds = config.INCREMENTAL_LIMIT_S
    pycolmap.incremental_mapping(db, images, out, opts)


def write_frames(root: Path, mapper: str, frames: list[tuple[int, int]], data: Path) -> None:
    """frames_<mapper>.npz: the largest model's planar poses aligned to the map agent's."""
    models = {
        i: pycolmap.Reconstruction(p) for i, p in sparse_models(root / "sparse" / mapper).items()
    }
    n = len(frames)
    model = np.full(n, -1)
    pose = np.full((n, 3), np.nan)
    if models:
        index = {f: i for i, f in enumerate(frames)}
        for m, recon in models.items():
            for im in recon.images.values():
                if im.has_pose:
                    model[index[parse_name(im.name)]] = m
        biggest = max(models, key=lambda m: models[m].num_reg_images())
        names, centres, forward, down = camera_arrays(
            im for im in models[biggest].images.values() if im.has_pose
        )
        planar = planar_poses(fit_plane(centres, down), centres, forward)
        with np.load(data / MAP_NAME) as saved:
            target = np.array([saved[f"poses_{r}"][f] for r, f in map(parse_name, names)])
        sim = robust_sim2(planar[:, :2], target[:, :2])
        for name, p in zip(names, sim.poses(planar), strict=True):
            pose[index[parse_name(name)]] = p
    np.savez(
        root / f"frames_{mapper}.npz",
        route=np.array([f[0] for f in frames]),
        frame=np.array([f[1] for f in frames]),
        registered=model >= 0,
        model=model,
        x=pose[:, 0],
        y=pose[:, 1],
        yaw=pose[:, 2],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    p.add_argument("--mapper", choices=["global", "incremental", "both"], default="both")
    args = p.parse_args()
    root = args.data / "colmap"
    images, db = root / "images", root / "database.db"
    stride = config.frame_stride(args.data)
    timings: dict = {"stride": stride}

    names = timed(timings, "links", link_images, args.data, images, stride)
    frames = [parse_name(n) for n in names]
    timings["images"] = len(names)
    db.unlink(missing_ok=True)

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = config.CAMERA_PARAMS
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.use_gpu = False
    extraction.sift.max_num_features = config.MAX_FEATURES
    extraction.sift.peak_threshold = config.PEAK_THRESHOLD
    extraction.sift.domain_size_pooling = True
    timed(
        timings,
        "features",
        pycolmap.extract_features,
        db,
        images,
        image_names=names,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extraction,
        device=pycolmap.Device.cpu,
    )
    write_priors(db, args.data)

    matching = pycolmap.FeatureMatchingOptions()
    matching.use_gpu = False
    sequential = pycolmap.SequentialPairingOptions()
    sequential.overlap = config.SEQUENTIAL_OVERLAP
    sequential.quadratic_overlap = False
    sequential.loop_detection = False
    timed(
        timings,
        "sequential",
        pycolmap.match_sequential,
        db,
        matching_options=matching,
        pairing_options=sequential,
        device=pycolmap.Device.cpu,
    )
    spatial = pycolmap.SpatialPairingOptions()
    spatial.max_num_neighbors = config.SPATIAL_NEIGHBOURS
    spatial.max_distance = config.SPATIAL_DISTANCE_M
    spatial.ignore_z = True
    timed(
        timings,
        "spatial",
        pycolmap.match_spatial,
        db,
        matching_options=matching,
        pairing_options=spatial,
        device=pycolmap.Device.cpu,
    )
    with pycolmap.Database.open(db) as d:
        timings["median_features_per_image"] = statistics.median(
            d.num_keypoints_for_image(im.image_id) for im in d.read_all_images()
        )
        timings["verified_pairs"] = d.num_verified_image_pairs()

    runs = {"global": run_global, "incremental": run_incremental}
    for mapper in ["global", "incremental"] if args.mapper == "both" else [args.mapper]:
        out = root / "sparse" / mapper
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        timed(timings, mapper, runs[mapper], db, images, out)
        if mapper == "incremental":
            timings["incremental_stopped_at_limit"] = timings[mapper] >= config.INCREMENTAL_LIMIT_S
        write_frames(root, mapper, frames, args.data)

    (root / "timings.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
