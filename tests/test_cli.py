import json
from pathlib import Path

from numguard.cli import main

KO = "1. 연결실적내용 단위 : 백만원 영업이익 1,591,702 2. 정보제공내역"


def test_check_json(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "ko.txt").write_text(KO)
    (tmp_path / "en.json").write_text(
        json.dumps({"headline": "Profit ₩1.59tn", "summary": "Profit ₩15.9tn.", "full": []})
    )
    assert (
        main(
            ["check", "--source", str(tmp_path / "ko.txt"), "--summary", str(tmp_path / "en.json"), "--json"]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["action"] == "review" and out["n_flagged"] == 1
    assert [x["status"] for x in out["spans"]] == ["within_rounding", "scale_mismatch"]


def test_check_plain_text(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "ko.txt").write_text(KO)
    (tmp_path / "en.txt").write_text("Operating profit was ₩1.59tn.")
    main(["check", "--source", str(tmp_path / "ko.txt"), "--summary", str(tmp_path / "en.txt")])
    assert capsys.readouterr().out.startswith("PUBLISH")


def test_example_flags_only_the_planted_scale_error(capsys) -> None:  # type: ignore[no-untyped-def]
    d = Path(__file__).resolve().parents[1] / "examples"
    main(["check", "--source", str(d / "wind_filing_ko.txt"), "--summary", str(d / "wind_summary_en.txt")])
    out = capsys.readouterr().out
    assert out.startswith("REVIEW  (1 of 8") and "₩26.9tn" in out and "not whose" in out
