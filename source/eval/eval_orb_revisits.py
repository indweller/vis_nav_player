"""
Headroom for offline loop closing: how many true revisits does the built atlas already link?

    uv run source/eval/eval_orb_revisits.py --data data/eval/dev_like/10-c1
    ORB_CACHE_SUFFIX=_s1 uv run source/eval/eval_orb_revisits.py --data data/8869523a7415

Loads the atlas (build_map.py; ORB_CACHE_SUFFIX picks the variant) and, per route pair, counts the
keyframe pairs more than 200 frames apart within 0.2 m and 30 degrees in truth that share map
points, or have a covisibility or loop edge (orbslam_nav/revisits.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from orbslam_nav import config
from orbslam_nav.build_map import atlas_path
from orbslam_nav.revisits import links, revisit_pairs, table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/eval/dev_like/10-c1"))
    args = p.parse_args()
    slam = config.open_system({}, load_atlas=atlas_path(args.data))
    ids, times, covisible, loops = slam.get_graph()
    print(
        f"{atlas_path(args.data)}.osa: {len(ids)} keyframes, {len(covisible)} covisibility edges, "
        f"{len(loops)} loop or merge edges"
    )
    pairs = revisit_pairs(args.data, ids, times)
    print(table(args.data.name, pairs, links(slam, pairs)))
    config.shutdown(slam)


if __name__ == "__main__":
    main()
