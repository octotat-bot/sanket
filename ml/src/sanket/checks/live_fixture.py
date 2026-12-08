"""Build Chromium's fake-camera input from the decoded Phase 4 parity frames."""

import json
from pathlib import Path

import cv2

from sanket.paths import CACHE_DIR

BIRD_TEST_CLIP = "Animals/4. Bird/MVI_2988.MOV"


def build(parity_dir: Path, output: Path) -> None:
    meta = json.loads((parity_dir / "expected.json").read_text())
    if meta["video"] != BIRD_TEST_CLIP:
        raise ValueError("The live test expects the official Bird test clip")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    try:
        with partial.open("wb") as stream:
            # INCLUDE video recorded at 25 fps. Frozen endpoints give the spotter an idle period.
            stream.write(b"YUV4MPEG2 W854 H480 F25:1 Ip A1:1 C420jpeg\n")
            for i in range(meta["n_frames"]):
                frame = cv2.imread(str(parity_dir / "frames480" / f"{i:04d}.png"))
                if frame is None or frame.shape[:2] != (480, 854):
                    raise ValueError(f"Missing or incorrectly sized parity frame {i}")
                data = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
                copies = 1 + 25 * (i == 0) + 38 * (i == meta["n_frames"] - 1)
                for _ in range(copies):
                    stream.write(b"FRAME\n")
                    stream.write(data)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    build(CACHE_DIR / "parity", CACHE_DIR / "live" / "bird_test.y4m")
