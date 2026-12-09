import json

from sanket.data.splits import load_split, video_key
from sanket.paths import REPO_ROOT


def test_all_published_skeletons_are_timed_training_examples() -> None:
    vocab = json.loads((REPO_ROOT / "spec/vocab_include50.json").read_text())
    out = REPO_ROOT / "web/public/signs"
    assert {p.stem for p in out.glob("*.json")} == {w["label"] for w in vocab["words"]}
    training = {video_key(p) for p in load_split("include50", "train")}
    for path in out.glob("*.json"):
        clip = json.loads(path.read_text())
        assert video_key(clip["source"]) in training
        t = clip["t"]
        assert t[0] == 0 and t == sorted(set(t))
        assert len(clip["frames"]) == len(t)
        for frame in clip["frames"]:
            assert len(frame) == 49
            assert all(
                p is None or (len(p) == 2 and all(0 <= xy <= 512 for xy in p)) for p in frame
            )
