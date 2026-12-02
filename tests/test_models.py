import pytest

from bideo.models import ASPECT_RATIOS, MODELS, auto_model, resolve_frames, resolve_size


@pytest.mark.parametrize("key", list(MODELS))
@pytest.mark.parametrize("aspect", list(ASPECT_RATIOS))
def test_sizes_respect_model_grid(key, aspect):
    spec = MODELS[key]
    w, h = resolve_size(spec, ASPECT_RATIOS[aspect])
    assert w % spec.size_multiple == 0 and h % spec.size_multiple == 0
    bw, bh = spec.base_size
    assert 0.8 < (w * h) / (bw * bh) < 1.2  # stays near the native pixel budget
    assert abs((w / h) / ASPECT_RATIOS[aspect] - 1) < 0.12


def test_native_resolution_is_used_exactly():
    spec = MODELS["wan2.1-1.3b"]
    assert resolve_size(spec, 16 / 9) == (832, 480)
    assert resolve_size(spec, 9 / 16) == (480, 832)
    assert resolve_size(MODELS["wan2.2-5b"], 16 / 9) == (1280, 704)


@pytest.mark.parametrize("key", list(MODELS))
@pytest.mark.parametrize("seconds", [1, 2.5, 5, 8, 30])
def test_frames_on_grid_and_capped(key, seconds):
    spec = MODELS[key]
    n = resolve_frames(spec, seconds)
    assert (n - 1) % spec.frame_step == 0
    assert 2 <= n <= spec.max_frames


def test_default_lengths():
    assert resolve_frames(MODELS["wan2.2-5b"], 5) == 121
    assert resolve_frames(MODELS["wan2.1-1.3b"], 5) == 81
    assert resolve_frames(MODELS["ltx-video"], 5) == 121


def test_auto_model_choices():
    assert auto_model("t2v", 0, has_gpu=False) == "preview"
    assert auto_model("t2v", 24, has_gpu=True) == "wan2.2-5b"
    assert auto_model("i2v", 16, has_gpu=True) == "ltx-video"
    assert auto_model("t2v", 15, has_gpu=True) == "wan2.1-1.3b"  # free Colab T4
    assert auto_model("t2v", 8, has_gpu=True) == "wan2.1-1.3b"
    assert auto_model("i2v", 8, has_gpu=True) == "ltx-video"
    for mode in ("t2v", "i2v"):
        for vram in (4, 8, 12, 16, 24, 48, 80):
            assert mode in MODELS[auto_model(mode, vram, True)].modes


def test_every_model_has_a_pipeline_per_mode():
    for spec in MODELS.values():
        assert spec.modes
        for mode in spec.modes:
            ref = spec.ref(mode)
            assert ref.pipeline
            if spec.family != "preview":
                assert ref.repo and "/" in ref.repo
            assert set(spec.steps) == {"draft", "standard", "high"}
