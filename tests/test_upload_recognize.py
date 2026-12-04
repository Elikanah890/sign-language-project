"""Server-side upload recognition for the full-vocabulary dictionary.

Decodes the uploaded clip with the same python Holistic pipeline used for the
6,962-clip index, so a clip that is in the dataset must come back as itself.
"""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.serving.main import app

INGINE = Path("data/DICTIONERY/I - 18 Sept 2020/ingine - another; othe.mp4")


@pytest.mark.skipif(not INGINE.exists(), reason="dataset video not present")
def test_recognize_upload_returns_ingine():
    with TestClient(app) as client:
        health = client.get("/health").json()
        if not health.get("full_vocab"):
            pytest.skip("full-vocabulary mode is not being served")
        with INGINE.open("rb") as fh:
            r = client.post(
                "/recognize/upload",
                files={"file": (INGINE.name, fh, "video/mp4")},
            )
    assert r.status_code == 200, r.text[:200]
    body = r.json()
    assert body["status"] == "known"
    assert body["sw"] == "ingine"
    assert body["confidence"] > 0.9
