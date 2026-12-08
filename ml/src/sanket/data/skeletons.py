"""Generate public 2D skeleton animations from one training example per INCLUDE-50 word."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sanket.data.keypoint_index import load_split_index
from sanket.paths import REPO_ROOT

# The first seven points are nose, shoulders, elbows and wrists, followed by both hands.
POSE = [0, 11, 12, 13, 14, 15, 16]


def animation(path: Path) -> dict[str, object]:
    with np.load(path) as c:
        pose = c["pose"][:, POSE]
        xy = np.concatenate([pose[:, :, :2], c["left"][:, :, :2], c["right"][:, :, :2]], axis=1)
        valid = np.concatenate(
            [
                (pose[:, :, 3] >= 0.5) & c["pose_present"][:, None],
                np.repeat(c["left_present"][:, None], 21, axis=1),
                np.repeat(c["right_present"][:, None], 21, axis=1),
            ],
            axis=1,
        )
        # Preserve aspect when fitting the whole motion into a 512 by 512 square.
        xy[:, :, 0] *= c["frame_size"][0] / c["frame_size"][1]
        visible = xy[valid]
        lo, hi = visible.min(axis=0), visible.max(axis=0)
        xy = np.rint(256 + (xy - (lo + hi) / 2) * (450 / max(1e-5, float(max(hi - lo)))))
        frames = [
            [
                point.astype(int).tolist() if ok else None
                for point, ok in zip(row, mask, strict=True)
            ]
            for row, mask in zip(xy, valid, strict=True)
        ]
        return {"t": (c["t_ms"] - c["t_ms"][0]).astype(int).tolist(), "frames": frames}


def main() -> None:
    root = REPO_ROOT / "data/keypoints/v1"
    training = load_split_index("include50", "train", root)
    if training.missing:
        raise ValueError("Extract the complete INCLUDE-50 training split first")
    groups: dict[str, list[tuple[float, int, Path]]] = defaultdict(list)
    for item in training.items:
        with np.load(item.path) as seq:
            visible = seq["left_present"] | seq["right_present"]
            groups[item.label].append((float(visible.mean()), len(visible), item.path))
    out = REPO_ROOT / "web/public/signs"
    out.mkdir(parents=True, exist_ok=True)
    for label, items in groups.items():
        median = np.median([n for _, n, _ in items])
        _, _, path = min(items, key=lambda x: (-x[0], abs(x[1] - median), x[2]))
        result = {"source": path.relative_to(root).as_posix(), **animation(path)}
        (out / f"{label}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(f"Wrote {len(groups)} training skeletons")


if __name__ == "__main__":
    main()
