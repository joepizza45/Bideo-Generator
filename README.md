# Bideo: free AI video generator

Bideo is a free, open-source video studio in the spirit of Google Veo. Describe a shot, or drop in a photo,
and it generates a realistic video clip. Everything runs on **your own GPU**, or on a **free cloud GPU**
(Colab or Kaggle). There are no API keys, accounts, credits or watermarks.

![Bideo studio](docs/studio.png)
<sub>The studio UI, shown here in Preview mode on a machine without a GPU. The cards are placeholder renders, not AI output.</sub>

## What it does

- **Text → video**: write a prompt and get a clip of about 5 seconds at up to 720p (longer with Extend).
- **Image → video**: animate a photo. This is the most realistic option, because the first frame is a real photo.
- **Extend**: continue any clip from its last frame with a new prompt to build longer shots.
- **Camera control**: static, push in, pull out, pan, tilt, orbit, tracking, handheld, drone.
- **Looks**: cinematic, documentary, smartphone, nature film, aerial, commercial, vintage film.
- **Prompt enhancer**: expands a short idea into a detailed shot description. *Smart* is instant;
  *AI* uses a small local LLM (Qwen2.5-3B, also free).
- **Variations**: 1–4 takes per prompt with consecutive seeds. **Reuse** reproduces any result exactly.
- **Smooth motion**: optional 2× frame interpolation for silkier movement.
- **Gallery**: every clip is saved as an MP4 with its full settings, kept across restarts.
- **Queue**: line up many generations, watch live progress and ETA, cancel at any time.

### How it's built (and what it isn't)

Training a Veo-class model from scratch takes thousands of GPUs and is out of reach for a free project.
Bideo is built from the ground up as the **studio and generation engine** around the best **open-weight video
models**: [Wan 2.1 / 2.2](https://huggingface.co/Wan-AI) (Alibaba, Apache-2.0) and
[LTX-Video](https://huggingface.co/Lightricks/LTX-Video) (Lightricks). These are free to download and run.
Bideo handles prompt engineering for realism, resolution and frame math, GPU memory management, queueing,
encoding, extension and the UI. Quality is very good for open models, though not identical to Veo.

## Quick start

You need an **NVIDIA GPU with 8 GB+ VRAM** for real AI video. No GPU? Skip to [Free cloud GPU](#no-gpu-use-a-free-cloud-gpu).

**Windows**: install [Python 3.10+](https://www.python.org/downloads/) (tick *Add python.exe to PATH*), then
double-click **`install.bat`**, then **`start.bat`**.

**Linux / macOS**:

```bash
./install.sh   # one time: creates .venv, installs PyTorch (CUDA) + the AI engine
./start.sh     # opens the studio at http://127.0.0.1:7860
```

**Manual install** (any OS):

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-ai.txt
python -m bideo --open
```

The first generation with each model downloads its weights from Hugging Face. That is several GB, and tens of
GB for the biggest models. They are cached in `~/.cache/huggingface`; set `HF_HOME` to use another drive.
To fetch ahead of time: `python -m bideo download wan2.2-5b`.

Without a GPU, the installers set up **Preview mode**: the whole app works, but clips are simple camera moves
over your image instead of AI video. It's handy for trying the interface.

## No GPU? Use a free cloud GPU

Open [`notebooks/Bideo_Free_GPU.ipynb`](notebooks/Bideo_Free_GPU.ipynb) in **Google Colab** or **Kaggle**,
switch the runtime to a GPU, and run the cells. It installs Bideo, starts the studio, and prints a private link
(protected by a random access token) that you open in your browser.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joepizza45/Bideo-Generator/blob/main/notebooks/Bideo_Free_GPU.ipynb)

| | GPU | System RAM | Free allowance | Good for |
|---|---|---|---|---|
| **Kaggle** | T4 ×2 (15 GB each) | ~30 GB | 30 GPU-hours / week | All small/medium models incl. Wan 2.2 5B |
| **Colab** | T4 (15 GB) | ~12 GB | a few hours / day | Wan 2.1 1.3B, LTX-Video (low-RAM mode turns on automatically) |

> The Colab badge works once this repository is public and the notebook is on `main`.
> Otherwise upload the notebook to Colab/Kaggle and set `REPO_URL` in the install cell.

## Which model?

Leave **Model** on **Auto** and Bideo picks the best one that fits your GPU. Or choose one yourself:

| Model | Text→video | Image→video | Output | VRAM: with offload / fully on GPU |
|---|:-:|:-:|---|---|
| **Wan 2.2 · 5B** (best all-rounder) | ✓ | ✓ | 1280×704, 24 fps, 5 s | 12 GB / 40 GB |
| **Wan 2.1 · 1.3B** (low VRAM) | ✓ | | 832×480, 16 fps, 5 s | 6 GB / 20 GB |
| **LTX-Video** (fastest) | ✓ | ✓ | 768×512, 24 fps, up to 6.7 s | 6 GB / 24 GB |
| **Wan 2.1 · 14B I2V** | | ✓ | 832×480, 16 fps, 5 s | 24 GB / 64 GB |
| **Wan 2.2 · A14B** (max quality) | ✓ | ✓ | 1280×720, 16 fps, 5 s | 40 GB / 80 GB |
| **Preview** (no AI) | ✓ | ✓ | any | none (CPU) |

Bideo moves model parts between GPU and system RAM automatically (*CPU offload*) when a model doesn't fully fit
in VRAM. Offloading is slower but lets mid-range cards run bigger models. As a speed reference, the model authors
report about 4 minutes for a 5 s 480p clip with Wan 2.1 1.3B, and under 9 minutes for a 5 s 720p clip with
Wan 2.2 5B, both on an RTX 4090. Expect several times longer on a free T4.

## Tips for realistic results

1. **Describe one continuous shot**: who or what, the action, the setting, the light, and the camera.
   *"An old fisherman mends a net on a wooden dock at dawn while mist drifts across the calm harbor."*
2. **Keep the enhancer on** (*Smart*), or press **Enhance** to see and edit the expanded prompt before generating.
3. **Start from a real photo** (*Image to video*) when realism matters most. Describe the motion, not the picture.
4. **Iterate cheaply**: generate 2–4 **Draft** variations, then **Reuse** the best seed at **High** quality.
5. **Pick a camera move** instead of writing "cinematic". Camera language strongly shapes how real a clip feels.
6. **Extend** good clips to build longer sequences that stay consistent with the previous shot.

## Command line

```bash
python -m bideo generate "Huge waves crash against black volcanic rocks under a moody sky" \
    --duration 5 --quality high --camera push_in --style cinematic --out waves.mp4
python -m bideo generate "She turns toward the camera and smiles" --image portrait.jpg --out smile.mp4
python -m bideo models        # what will run on this machine, and what Auto picks
python -m bideo --help
```

## Settings (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `BIDEO_OUTPUT_DIR` | `./outputs` | Where videos and job data are stored |
| `BIDEO_OFFLOAD` | `auto` | `none` / `model` / `sequential`: how much of the model lives in system RAM |
| `BIDEO_LOW_RAM` | `auto` | `1` loads the text encoder straight to GPU and frees it after encoding (`--low-ram`); auto-on below 14 GB RAM |
| `BIDEO_DTYPE` | auto | Force `bfloat16`, `float16` or `float32` |
| `BIDEO_PROMPT_LLM` | `Qwen/Qwen2.5-3B-Instruct` | Model used by the *AI* prompt enhancer |
| `BIDEO_TOKEN` | off | Require an access token (`--token`), e.g. when sharing through a tunnel |
| `BIDEO_ALLOW_CPU` | off | Allow AI models on CPU (works, but takes hours per clip) |
| `HF_HOME` | `~/.cache/huggingface` | Where model weights are cached |

To use the studio from your phone or another device on your network, run
`python -m bideo --host 0.0.0.0 --token pick-a-secret` and open `http://<your-pc-ip>:7860/?token=pick-a-secret`.

## HTTP API

The studio is a thin client over a small JSON API, so you can script it too. Interactive docs are at `/api/docs`.

| Method & path | Description |
|---|---|
| `GET /api/system` | Hardware, models and what fits, styles, cameras |
| `POST /api/jobs` | Multipart form: `params` (JSON, see `bideo/schemas.py`) and optional `image` |
| `GET /api/jobs`, `GET /api/jobs/{id}` | Job status, progress, ETA, output URLs |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | Cancel or delete |
| `POST /api/enhance` | Preview the enhanced prompt |

## Project layout

```
bideo/
  models.py      model catalog + resolution/frame-count rules
  engine.py      hardware detection, diffusers backend (GPU), preview backend (CPU)
  prompting.py   smart + local-LLM prompt enhancement, styles, camera moves
  jobs.py        persistent queue, progress, cancel, extend, smoothing
  video_io.py    MP4 encode/decode, posters, frame interpolation
  server.py      FastAPI app + API
  cli.py         command line
  web/           the studio UI (plain HTML/CSS/JS, no build step)
notebooks/       free Colab/Kaggle launcher
tests/           pytest suite
```

## Development

```bash
pip install -r requirements-ai.txt pytest httpx   # torch CPU build is fine for tests
pytest
```

The tests exercise the full app in Preview mode. They also run the **real diffusers code path** on tiny,
randomly initialized Wan and LTX models on the CPU, covering text- and image-to-video and low-RAM mode
(which must match normal mode frame for frame). Those tests skip themselves if torch/diffusers aren't installed.

## Responsible use

Don't use Bideo to deceive people, harass anyone, or depict real people without their consent. Model weights are
subject to their own licenses: Wan is Apache-2.0; see the
[LTX-Video model card](https://huggingface.co/Lightricks/LTX-Video) for its terms.
