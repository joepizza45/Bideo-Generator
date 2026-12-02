"""Runs the real diffusers code path end to end on tiny randomly-initialised models.

Covers both model families (Wan and LTX-Video), text- and image-to-video,
normal and low-RAM loading: model loading (incl. Wan's float32 VAE override),
every pipeline argument Bideo sends, separate prompt encoding, per-step
progress, cancellation and frame conversion. Skipped when torch/diffusers
aren't installed or the tiny test text encoder can't be downloaded.
"""

import dataclasses
import threading

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")


def _tiny_t5():
    try:
        return (
            transformers.T5EncoderModel.from_pretrained("hf-internal-testing/tiny-random-t5"),
            transformers.AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-t5"),
        )
    except Exception as exc:  # offline
        pytest.skip(f"tiny test text encoder unavailable: {exc}")


@pytest.fixture(scope="module")
def tiny_repos(tmp_path_factory):
    text_encoder, tokenizer = _tiny_t5()
    torch.manual_seed(0)
    wan = diffusers.WanPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=diffusers.AutoencoderKLWan(
            base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True]
        ),
        transformer=diffusers.WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
            text_dim=32, freq_dim=256, ffn_dim=32, num_layers=2, cross_attn_norm=True,
            qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
        ),
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(shift=7.0),
        expand_timesteps=True,  # same layout as Wan-AI/Wan2.2-TI2V-5B-Diffusers
    )
    torch.manual_seed(0)
    ltx = diffusers.LTXPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=diffusers.AutoencoderKLLTXVideo(
            in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 8, 8, 8),
            decoder_block_out_channels=(8, 8, 8, 8), layers_per_block=(1, 1, 1, 1, 1),
            decoder_layers_per_block=(1, 1, 1, 1, 1), spatio_temporal_scaling=(True, True, False, False),
            decoder_spatio_temporal_scaling=(True, True, False, False),
            decoder_inject_noise=(False, False, False, False, False), upsample_residual=(False, False, False, False),
            upsample_factor=(1, 1, 1, 1), timestep_conditioning=False, patch_size=1, patch_size_t=1,
            encoder_causal=True, decoder_causal=False,
        ),
        transformer=diffusers.LTXVideoTransformer3DModel(
            in_channels=8, out_channels=8, patch_size=1, patch_size_t=1, num_attention_heads=4,
            attention_head_dim=8, cross_attention_dim=32, num_layers=1, caption_channels=32,
        ),
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
    )
    repos = {}
    for name, pipe in (("wan", wan), ("ltx", ltx)):
        path = tmp_path_factory.mktemp(f"tiny-{name}")
        pipe.save_pretrained(path)
        repos[name] = str(path)
    return repos


@pytest.fixture()
def tiny(tiny_repos, monkeypatch):
    """Register tiny-wan / tiny-ltx models and return an Engine factory."""
    from bideo.engine import Engine
    from bideo.models import MODELS, PipeRef

    monkeypatch.setenv("BIDEO_ALLOW_CPU", "1")
    small = dict(fps=8, default_frames=9, max_frames=9, steps={"draft": 2, "standard": 2, "high": 3})
    monkeypatch.setitem(MODELS, "tiny-wan", dataclasses.replace(
        MODELS["wan2.2-5b"], key="tiny-wan", name="Tiny Wan", base_size=(64, 32), size_multiple=16,
        t2v=PipeRef(tiny_repos["wan"], "WanPipeline", guidance=5.0),
        i2v=PipeRef(tiny_repos["wan"], "WanImageToVideoPipeline", guidance=5.0), **small,
    ))
    monkeypatch.setitem(MODELS, "tiny-ltx", dataclasses.replace(
        MODELS["ltx-video"], key="tiny-ltx", name="Tiny LTX", base_size=(64, 32), size_multiple=32,
        t2v=PipeRef(tiny_repos["ltx"], "LTXPipeline", guidance=3.0, extra=MODELS["ltx-video"].t2v.extra),
        i2v=PipeRef(tiny_repos["ltx"], "LTXImageToVideoPipeline", guidance=3.0, extra=MODELS["ltx-video"].i2v.extra),
        **small,
    ))

    def make(low_ram=False):
        monkeypatch.setenv("BIDEO_LOW_RAM", "1" if low_ram else "0")
        return Engine()

    return make


def _run(engine, model, mode, seed=3):
    from bideo.schemas import GenerateParams

    image = Image.new("RGB", (120, 60), (200, 50, 50)) if mode == "i2v" else None
    params = GenerateParams(prompt="a test", model=model, duration=1, seed=seed)
    plan = engine.plan(model, params, "a red ball bouncing", image)
    steps, stages = [], []
    frames = engine.generate(plan, lambda s, t: steps.append((s, t)), threading.Event(), stages.append)
    return frames, steps, stages


@pytest.mark.parametrize("model", ["tiny-wan", "tiny-ltx"])
@pytest.mark.parametrize("mode", ["t2v", "i2v"])
def test_tiny_models_generate(tiny, model, mode):
    engine = tiny()
    frames, steps, stages = _run(engine, model, mode)
    assert frames.shape == (9, 32, 64, 3) and frames.dtype == np.uint8
    assert steps[-1] == (2, 2)
    assert "Generating" in stages
    assert engine.diffusers.loaded() == {"model": model, "mode": mode, "low_ram": False, "offload": "none"}


@pytest.mark.parametrize("model", ["tiny-wan", "tiny-ltx"])
@pytest.mark.parametrize("mode", ["t2v", "i2v"])
def test_low_ram_mode_matches_normal_output(tiny, model, mode):
    normal, _, _ = _run(tiny(low_ram=False), model, mode)
    engine = tiny(low_ram=True)
    low, _, stages = _run(engine, model, mode)
    assert any(s.startswith("Encoding prompt") for s in stages)
    assert engine.diffusers._pipe.text_encoder is None  # the big encoder never stays resident
    np.testing.assert_array_equal(normal, low)
    again, _, _ = _run(engine, model, mode)  # second job reuses the resident pipeline
    np.testing.assert_array_equal(normal, again)


def test_cancel_mid_sampling(tiny):
    from bideo.engine import Cancelled
    from bideo.schemas import GenerateParams

    engine = tiny()
    plan = engine.plan("tiny-wan", GenerateParams(prompt="x", model="tiny-wan", duration=1), "x", None)
    cancel = threading.Event()

    def on_progress(step, total):
        if step >= 1:
            cancel.set()

    with pytest.raises(Cancelled):
        engine.generate(plan, on_progress, cancel, lambda s: None)


def test_tiny_model_through_job_queue(tiny, tmp_path):
    from bideo.jobs import JobManager
    from bideo.schemas import GenerateParams

    jobs = JobManager(tiny(), tmp_path)
    (job,) = jobs.submit(GenerateParams(prompt="a red ball", model="tiny-ltx", duration=1))
    job = jobs.wait(job.id, timeout=300)
    assert job.status == "done", job.error
    assert (tmp_path / job.id / "video.mp4").stat().st_size > 0
