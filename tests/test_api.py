import pytest
from fastapi.testclient import TestClient

from src.serving.main import app


def poses(n_frames=10):
    pose = [{"x": 0.5 + 0.001 * i, "y": 0.5, "z": 0.0, "visibility": 0.9} for i in range(33)]
    hand = [{"x": 0.5 + 0.001 * i, "y": 0.6, "z": 0.0} for i in range(21)]
    return [
        {"pose": pose, "left_hand": hand, "right_hand": None,
         "left_conf": 0.9, "right_conf": 0.0}
        for _ in range(n_frames)
    ]


def test_health_and_root():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert "model_loaded" in body
        assert body["status"] in {"ok", "degraded"}
        assert client.get("/").status_code == 200


def test_rejects_too_few_frames():
    with TestClient(app) as client:
        r = client.post("/recognize", json={"frames": poses(2)})
        assert r.status_code in {422}


def test_rejects_empty_frames():
    with TestClient(app) as client:
        r = client.post("/recognize", json={"frames": []})
        assert r.status_code == 422


def test_recognize_matches_model_availability():
    with TestClient(app) as client:
        health = client.get("/health").json()
        r = client.post("/recognize", json={"frames": poses(10), "session_id": "test"})
        if not health["model_loaded"]:
            assert r.status_code == 503
            pytest.skip("model not trained yet (expected before make train)")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"known", "unknown"}
        assert 0.0 <= body["confidence"] <= 1.0
        assert "processing_ms" in body
        assert body["window_frames"] == 10


def test_enroll_validates_input():
    with TestClient(app) as client:
        r = client.post("/enroll", json={"frames": poses(2), "sw": "asante"})
        assert r.status_code == 422
        r = client.post("/enroll", json={"frames": poses(10), "sw": ""})
        assert r.status_code == 422
