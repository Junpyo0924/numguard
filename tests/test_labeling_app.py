"""Labeling app: labels record dwell_ms; the page carries the pace guard; the API stays blind."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from labeling import app as appmod

ITEM = {
    "item_id": "t:1:run|v|0:en1",
    "rcept_no": "1",
    "run_id": "run|v|0",
    "span_id": "en1",
    "stratum": "flagged",
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample" / "tbatch.json").write_text(json.dumps({"items": [ITEM]}))
    monkeypatch.setattr(appmod, "SAMPLE", tmp_path / "sample")
    monkeypatch.setattr(appmod, "LABELS", tmp_path / "labels")
    return TestClient(appmod.app)


def test_label_records_dwell_ms(client: TestClient, tmp_path: Path) -> None:
    r = client.post(
        "/api/label",
        json={"batch": "tbatch", "idx": 0, "label": "correct", "confidence": 3, "dwell_ms": 4321},
    )
    assert r.status_code == 200
    rec = json.loads((tmp_path / "labels" / "tbatch.jsonl").read_text().splitlines()[-1])
    assert rec["dwell_ms"] == 4321 and rec["label"] == "correct"


def test_label_without_dwell_ms_still_saves(client: TestClient, tmp_path: Path) -> None:
    r = client.post("/api/label", json={"batch": "tbatch", "idx": 0, "label": "correct", "confidence": 3})
    assert r.status_code == 200
    rec = json.loads((tmp_path / "labels" / "tbatch.jsonl").read_text().splitlines()[-1])
    assert rec["dwell_ms"] is None


def test_page_has_uniform_pace_guard(client: TestClient) -> None:
    html = client.get("/").text
    assert "MIN_MS" in html and "lockLeft() > 0" in html and "dwell_ms" in html
    # the guard must not depend on anything item-specific (the browser never gets the stratum)
    assert "stratum" not in html and "flagged" not in html


def test_label_for_a_replaced_sample_is_refused(client: TestClient, tmp_path: Path) -> None:
    body = {"batch": "tbatch", "idx": 0, "label": "correct", "confidence": 3, "token": appmod.token(ITEM)}
    assert client.post("/api/label", json=body).status_code == 200
    new = {**ITEM, "item_id": "t:2:run|v|0:en9"}
    (tmp_path / "sample" / "tbatch.json").write_text(json.dumps({"items": [new], "v": 2}))
    assert client.post("/api/label", json=body).status_code == 409  # shown item != item now at idx 0
    assert client.post("/api/label", json={**body, "token": appmod.token(new)}).status_code == 200
    assert client.post("/api/label", json={**body, "idx": 5}).status_code == 409
    keys = [json.loads(x)["key"] for x in (tmp_path / "labels" / "tbatch.jsonl").read_text().splitlines()]
    assert keys == [ITEM["item_id"], new["item_id"]]
    assert "run" not in appmod.token(ITEM)


def test_browser_shortcuts_are_not_labels(client: TestClient) -> None:
    html = client.get("/").text
    guard = html.index("e.metaKey || e.ctrlKey")
    assert guard < html.index("LABELS.find(d => d.key === k)")  # Cmd+5 (switch tab) must not save a label
    assert '"rounded"' in client.get("/api/schema").text
