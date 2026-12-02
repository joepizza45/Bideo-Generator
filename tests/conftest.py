import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("BIDEO_PREVIEW_DELAY", "0")


@pytest.fixture()
def app_client(tmp_path):
    from fastapi.testclient import TestClient

    from bideo.server import create_app

    app = create_app(tmp_path / "outputs")
    with TestClient(app) as client:
        client.output_dir = tmp_path / "outputs"
        yield client


def wait_done(client, job_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise TimeoutError(job_id)
