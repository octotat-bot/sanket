"""Score held-out webcam recordings locally. Publish aggregate counts only."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from sanket.data.recorded import clip_arrays, load_spec, validate_session
from sanket.evaluate_recorded import META, softmax
from sanket.keypoints.features import FeatureSpec, clip_to_model_input
from sanket.paths import REPO_ROOT, SPEC_PATH


def aggregate(inbox: Path) -> dict[str, Any]:
    meta = json.loads(META.read_text())
    spec = json.loads(SPEC_PATH.read_text())
    recording = load_spec()
    seen: dict[tuple[str, str, str], str] = {}
    signers: set[str] = set()
    classes: set[int] = set()
    counts = dict(signs=0, correct=0, accepted=0, correct_accepted=0, idle=0, rejected_idle=0)
    model = META.parent / meta["files"]["fp32"]
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != meta["sha256"][model.name]:
        raise ValueError("Classifier hash mismatch")
    runtime = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    fs = FeatureSpec.from_spec()
    cal = meta["calibration"]
    for path in sorted(inbox.glob("sanket-rec-*.json")):
        session = json.loads(path.read_text())
        errors = validate_session(session, recording)
        if errors:
            raise ValueError(f"{path.name}: {errors[:3]}")
        if session["consent"]["text_sha256"] != recording["consent_text_sha256"]:
            raise ValueError(f"{path.name}: unexpected consent text")
        pin = spec["extractor"]["models"]["holistic_landmarker"]["sha256"]
        if (
            session["spec_version"] != meta["spec_version"]
            or session["model_sha256"].get("holistic_landmarker") != pin
            or session["mediapipe_version"] != spec["extractor"]["mediapipe_version"]
            or session["extract_height"] != spec["downscale"]["height"]
        ):
            raise ValueError(f"{path.name}: incompatible tracker or feature spec")
        for clip in session["clips"]:
            key = session["participant_id"], session["session_id"], clip["clip_id"]
            fingerprint = hashlib.sha256(json.dumps(clip, sort_keys=True).encode()).hexdigest()
            if key in seen:
                if seen[key] != fingerprint:
                    raise ValueError("Conflicting copies of a recording")
                continue
            seen[key] = fingerprint
            target = clip["label_id"]
            is_sign = clip["kind"] == "sign"
            if is_sign:
                if not 0 <= target < len(meta["labels"]) or meta["labels"][target] != clip["label"]:
                    raise ValueError("Unexpected word label")
            elif target != -1 or clip["label"] != "no_sign":
                raise ValueError("Unexpected idle label")
            x = clip_to_model_input(clip_arrays(clip), fs, T=meta["T"])
            logits = runtime.run(["logits"], {"x": x[None].astype(np.float32)})[0][0]
            p = softmax(logits, cal["temperature"])
            best, second = np.argsort(-p)[:2]
            accepted = p[best] >= cal["min_prob"] and p[best] - p[second] >= cal["min_margin"]
            if is_sign:
                classes.add(target)
                signers.add(session["participant_id"])
                counts["signs"] += 1
                counts["correct"] += int(best == target)
                counts["accepted"] += int(accepted)
                counts["correct_accepted"] += int(accepted and best == target)
            else:
                counts["idle"] += 1
                counts["rejected_idle"] += int(not accepted)
    if len(signers) < 2:
        return {"status": "awaiting pooled participant recordings"}
    return {"status": "measured", "model_sha256": digest, "words": len(classes), **counts}


def main() -> None:
    report = aggregate(REPO_ROOT / "data/realworld/inbox")
    results = REPO_ROOT / "reports"
    (results / "real_world.json").write_text(json.dumps(report, indent=2) + "\n")
    text = "# Real-webcam evaluation\n\n"
    if report["status"] == "measured":
        n, correct = report["signs"], report["correct"]
        text += (
            f"The shipped Transformer recognized {correct}/{n} sign clips "
            f"({100 * correct / n:.1f}% top-1) across {report['words']} distinct words. "
            f"It accepted {report['accepted']} of those clips and gave an accepted correct "
            f"answer on {report['correct_accepted']}. It rejected {report['rejected_idle']} "
            f"of {report['idle']} everyday movements.\n\n"
        )
    else:
        text += "Real-webcam accuracy is unmeasured pending consented sessions.\n\n"
    text += (
        "The primary result pools original, fixed-duration clips and uses the shipped fp32 "
        "model with frozen thresholds. It measures word classification on prompted webcam clips. "
        "Live spotting adds a separate source of errors. Recordings stay private and are "
        "used solely for evaluation. Repeated saves of the same clip count once. "
        "No fine-tuning is performed.\n\n"
        "Reproduce locally with `make real-world-report` after saving session JSON files in "
        "`data/realworld/inbox/`. Only aggregate results may be published.\n"
    )
    (results / "real_world.md").write_text(text)


if __name__ == "__main__":
    main()
