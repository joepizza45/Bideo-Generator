import io
import json

import pytest
from PIL import Image

from bideo.video_io import read_video
from conftest import wait_done


def post_job(client, params, image=None):
    files = {"image": ("start.png", image, "image/png")} if image is not None else None
    return client.post("/api/jobs", data={"params": json.dumps(params)}, files=files)


def png_bytes(size=(640, 480), color=(30, 120, 200)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    for x in range(0, size[0], 40):  # some texture so camera motion is visible
        img.paste((240, 240, 240), (x, 0, x + 4, size[1]))
    img.save(buf, "PNG")
    return buf.getvalue()


def test_index_and_static(app_client):
    r = app_client.get("/")
    assert r.status_code == 200 and "Bideo" in r.text
    assert app_client.get("/static/app.js").status_code == 200
    assert app_client.get("/static/app.css").status_code == 200


def test_system_info(app_client):
    s = app_client.get("/api/system").json()
    keys = {m["key"] for m in s["models"]}
    assert {"preview", "wan2.2-5b", "ltx-video"} <= keys
    preview = next(m for m in s["models"] if m["key"] == "preview")
    assert preview["available"] is True
    assert "16:9" in s["aspects"] and "cinematic" in s["styles"] and "orbit" in s["cameras"]
    assert s["auto"]["t2v"] in keys


def test_text_to_video_preview(app_client):
    r = post_job(app_client, {"prompt": "waves at sunset", "model": "preview", "duration": 2, "seed": 7})
    assert r.status_code == 200, r.text
    job = wait_done(app_client, r.json()["jobs"][0]["id"])
    assert job["status"] == "done", job
    assert job["final_prompt"].startswith("Waves at sunset.")
    assert job["plan"]["seed"] == 7 and job["plan"]["width"] == 832
    frames, fps = read_video(app_client.output_dir / job["id"] / "video.mp4")
    assert frames.shape == (job["plan"]["num_frames"], 480, 832, 3)
    assert fps == 24
    assert app_client.get(job["poster"]).status_code == 200
    assert app_client.get(job["video"].split("?")[0]).status_code == 200


def test_image_to_video_matches_image_aspect(app_client):
    r = post_job(app_client, {"prompt": "", "model": "preview", "aspect_ratio": "auto", "camera": "pan_left", "duration": 1}, png_bytes((480, 640)))
    assert r.status_code == 200, r.text
    job = wait_done(app_client, r.json()["jobs"][0]["id"])
    assert job["status"] == "done", job
    assert job["mode"] == "i2v"
    assert job["plan"]["height"] > job["plan"]["width"]  # portrait in, portrait out
    assert app_client.get(job["input_image"]).status_code == 200
    frames, _ = read_video(app_client.output_dir / job["id"] / "video.mp4")
    assert abs(frames[0].astype(int) - frames[-1].astype(int)).mean() > 1  # the camera actually moved


def test_variations_get_consecutive_seeds(app_client):
    r = post_job(app_client, {"prompt": "a lighthouse", "model": "preview", "duration": 1, "count": 3, "seed": 100})
    jobs = r.json()["jobs"]
    assert [j["request"]["seed"] for j in jobs] == [100, 101, 102]
    for j in jobs:
        assert wait_done(app_client, j["id"])["status"] == "done"


def test_smooth_motion_doubles_fps(app_client):
    r = post_job(app_client, {"prompt": "a lighthouse", "model": "preview", "duration": 1, "smooth": True})
    job = wait_done(app_client, r.json()["jobs"][0]["id"], timeout=120)
    assert job["status"] == "done", job
    assert job["output_fps"] == 48
    jdir = app_client.output_dir / job["id"]
    assert (jdir / "raw.mp4").exists()
    _, fps = read_video(jdir / "video.mp4")
    assert fps == 48


def test_extend_appends_to_source(app_client):
    first = wait_done(app_client, post_job(app_client, {"prompt": "a road trip", "model": "preview", "duration": 2}).json()["jobs"][0]["id"])
    r = post_job(app_client, {"prompt": "the car drives on", "extend_from": first["id"], "duration": 2})
    assert r.status_code == 200, r.text
    ext = wait_done(app_client, r.json()["jobs"][0]["id"])
    assert ext["status"] == "done", ext
    assert ext["mode"] == "i2v" and ext["model"] == "preview"
    src, _ = read_video(app_client.output_dir / first["id"] / "video.mp4")
    out, _ = read_video(app_client.output_dir / ext["id"] / "video.mp4")
    assert len(out) == len(src) + ext["plan"]["num_frames"] - 1
    assert ext["seconds"] > first["seconds"]


@pytest.mark.parametrize(
    "params, status",
    [
        ({"prompt": "", "model": "preview"}, 400),  # text-to-video needs a prompt
        ({"prompt": "x", "model": "nope"}, 422),
        ({"prompt": "x", "duration": 0.1}, 422),
        ({"prompt": "x", "style": "unknown"}, 422),
        ({"prompt": "x", "extend_from": "000000000000"}, 400),
        ({"prompt": "x", "model": "wan2.2-5b"}, 400),  # no GPU in CI
    ],
)
def test_validation(app_client, params, status):
    assert post_job(app_client, params).status_code == status


def test_rejects_non_images(app_client):
    r = post_job(app_client, {"prompt": "x", "model": "preview"}, b"definitely not an image")
    assert r.status_code == 400


def test_text_only_model_rejects_images(app_client, monkeypatch):
    monkeypatch.setitem(app_client.app.state.engine.hw.info(), "ai_ready", True)
    r = post_job(app_client, {"prompt": "x", "model": "wan2.1-1.3b"}, png_bytes())
    assert r.status_code == 400 and "image" in r.json()["detail"]


def test_cancel_and_delete(app_client):
    jobs = app_client.app.state.jobs
    jobs.engine.preview.frame_delay = 0.05  # slow enough to catch it mid-render
    ids = [j["id"] for j in post_job(app_client, {"prompt": "slow", "model": "preview", "duration": 10, "count": 2}).json()["jobs"]]
    second = app_client.post(f"/api/jobs/{ids[1]}/cancel").json()
    assert second["status"] == "cancelled"  # still queued, cancelled immediately
    app_client.post(f"/api/jobs/{ids[0]}/cancel")
    assert wait_done(app_client, ids[0])["status"] == "cancelled"
    assert app_client.delete(f"/api/jobs/{ids[0]}").status_code == 200
    assert app_client.get(f"/api/jobs/{ids[0]}").status_code == 404
    assert not (app_client.output_dir / ids[0]).exists()


def test_gallery_survives_restart(tmp_path):
    from fastapi.testclient import TestClient

    from bideo.server import create_app

    out = tmp_path / "outputs"
    with TestClient(create_app(out)) as c:
        job_id = post_job(c, {"prompt": "persist me", "model": "preview", "duration": 1}).json()["jobs"][0]["id"]
        assert wait_done(c, job_id)["status"] == "done"
    with TestClient(create_app(out)) as c:
        listed = c.get("/api/jobs").json()["jobs"]
        assert [j["id"] for j in listed] == [job_id]
        assert listed[0]["status"] == "done"


def test_enhance_endpoint(app_client):
    r = app_client.post("/api/enhance", json={"prompt": "a dog", "style": "documentary", "camera": "handheld"})
    body = r.json()
    assert body["method"] == "smart" and "Handheld camera" in body["prompt"]


def test_access_token(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from bideo.server import create_app

    monkeypatch.setenv("BIDEO_TOKEN", "s3cret")
    with TestClient(create_app(tmp_path / "out")) as c:
        assert c.get("/api/system").status_code == 401
        assert c.get("/?token=wrong").status_code == 401
        assert c.get("/?token=s3cret").status_code == 200  # sets a cookie...
        assert c.get("/api/system").status_code == 200  # ...that later requests reuse
