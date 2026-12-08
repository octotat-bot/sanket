import json
from pathlib import Path

from test_recorded import session

from sanket.data.recorded import load_spec
from sanket.paths import SPEC_PATH
from sanket.real_world import aggregate


def test_private_sessions_pool_once_without_identifiers(tmp_path: Path) -> None:
    spec = json.loads(SPEC_PATH.read_text())
    data = session()
    data["spec_version"] = spec["spec_version"]
    data["consent"]["text_sha256"] = load_spec()["consent_text_sha256"]
    data["model_sha256"]["holistic_landmarker"] = spec["extractor"]["models"][
        "holistic_landmarker"
    ]["sha256"]
    for file in ("a", "b"):
        (tmp_path / f"sanket-rec-{file}.json").write_text(json.dumps(data))
    assert aggregate(tmp_path)["status"] != "measured"
    data["participant_id"] = "P-BCD345"
    (tmp_path / "sanket-rec-c.json").write_text(json.dumps(data))
    result = aggregate(tmp_path)
    assert result["signs"] == 2 and result["words"] == 1
    assert "P-" not in json.dumps(result)
