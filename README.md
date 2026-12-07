# Assignment 5 · From Generation to Reasoning

Jiajun Shen (js6890) · APAN PS5560 · December 2026

The task is to make a GPT-2 question-answering model begin its answer with a Markdown bullet: a hyphen followed by a space (`- `). The default endpoint returns the model's decoded tokens. Both the supervised and reinforcement-learning checkpoints are included.

[Assignment 5 report and worked theory answers](Assignment5_Submission.pdf) · [Training and evaluation code](assignment5/) · [GitHub branch](https://github.com/xiangbuchu77/sps-genai-assignment1/tree/codex/assignment5-rl)

### Run the API

From the extracted submission folder, run the following commands. To obtain the same source from GitHub, clone the linked branch first. The initial build downloads the locked Python environment and the checksum-verified GPT-2 weights (about 548 MB). Subsequent inference runs on CPU with the weights inside the image.

```bash
docker build -t sps-genai-assignment5 .
docker run --rm --name sps-genai-assignment5 -p 127.0.0.1:8765:80 sps-genai-assignment5
```

In a second terminal, run:

```bash
curl -sS http://127.0.0.1:8765/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"What do plants need to grow?","length":40}'
python3 assignment5/check_api.py http://127.0.0.1:8765
```

The existing Module 9 request keys are `start_word` (the entire question) and `length` (maximum new tokens, 1–96). The optional `stage` is `rl` by default. Use `"stage":"sft"` to query the supervised baseline with the same greedy decoder. Each response contains `generated_text` and `stage`. Interactive API documentation is available at <http://127.0.0.1:8765/docs>.

### Training and evaluation

1. **Reconstruct the Module 9 baseline.** Starting from pretrained `openai-community/gpt2`, fit rank-8 LoRA projections in the last four attention blocks on 100 single-turn Nectar questions and their rank-1 answers. Optimize answer-token cross entropy for three epochs. The original classroom checkpoint was unavailable. The [manifest](assignment5/data/nectar_manifest.json) records the exact source rows, revision, and hash.
2. **Post-train the answer format.** On 20 different Nectar prompts, sample actions from the current policy and optimize a REINFORCE objective with a leave-one-out baseline and a KL penalty. First train a vocabulary-wide bias on the initial answer token to learn the hyphen. Then freeze it and train a second-position bias to reward a leading space followed by lexical content. Later positions use the supervised GPT-2 distribution conditioned on the generated prefix. Inference uses the full vocabulary at every position.
3. **Measure the decoded response.** A pass requires the literal characters `- ` at the start of the decoded answer. A separate indicator checks that a letter or digit occurs after the prefix. We used 20 development prompts to investigate missing spaces, then froze the final checkpoint and evaluated both models on 30 separately authored questions. Each condition generates one answer per question, stopping at EOS or 40 new tokens. The sampled decoder draws from the full distribution at temperature 1.

[Supervised training](assignment5/results/sft_training.json) · [First-token update](assignment5/results/rl_v1_training.json) · [Second-token update](assignment5/results/rl_v2_training.json) · [Frozen model and test-set hashes](assignment5/results/freeze.json) · [All blind-test outputs](assignment5/results/heldout.json)

### Results

| Strict bullet prefix on the 30 blind questions | Supervised GPT-2 | RL GPT-2 |
| --- | ---: | ---: |
| Greedy decoding (API default) | 0/30 | 30/30 |
| One random sample per question | 0/30 | 30/30 |

Each of the 30 post-trained answers in each condition included a letter or digit after the bullet. The first-position-only policy had passed 15/20 greedy and 17/20 sampled on development. Learning the second-position distribution raised both development counts to 20/20. These 20 prompts informed model selection and are excluded from the blind counts.

Question 19 asks for the time a quarter hour before noon. The greedy RL response was `- The meeting is scheduled for noon.` It earns the format reward but misses the correct time, 11:45 a.m. The experiment measures format following. The small GPT-2 model can repeat itself or give incorrect answers.

The live HTTP checks queried both checkpoints, verified the default response and three invalid requests, and ran on [Linux ARM64](assignment5/results/docker_http.json) and [Linux AMD64](assignment5/results/docker_http_amd64.json) containers.

### Reproduce the run

From the project root, install Python 3.12 and `uv`. The shipped checkpoints are ready for inference. The first three commands below reproduce the blind evaluation from those checkpoints, including the local base-weight download. The reported evaluation used `--device mps` on Apple Silicon. CPU is also supported. Numerical results may vary across devices.

```bash
base_dir="$HOME/.cache/assignment5/gpt2"
uv run --frozen python assignment5/fetch_base.py "$base_dir"
uv run --frozen python -m assignment5.evaluate --base-dir "$base_dir" --dataset blind
```

To repeat training, use a new copy of the project because the scripts write new checkpoints and metrics to `assignment5/`. The data preparation script downloads the pinned Nectar parquet, extracts the 140 selected examples and verifies their combined hash. The raw corpus is needed only for training and the Nectar development evaluation.

```bash
uv run assignment5/data/prepare_nectar.py
uv run --frozen python -m assignment5.train_sft --base-dir "$base_dir" --device cpu
uv run --frozen python -m assignment5.train_rl --base-dir "$base_dir" --device cpu
uv run --frozen python -m assignment5.train_second --base-dir "$base_dir" --device cpu
uv run --frozen python -m assignment5.evaluate --base-dir "$base_dir" --dataset development
uv run --frozen python -m assignment5.evaluate --base-dir "$base_dir" --dataset blind --retrained-output /tmp/a5-retrained-results.json
```

Model and dataset sources: [OpenAI GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) and [Nectar, Zhu et al. (2023)](https://huggingface.co/datasets/berkeley-nest/Nectar/blob/3c6b4c47fa1cc38869f9f32dce1699f7abad8b06/README.md).

# Assignment 4: Advanced Image Generation

Jiajun Shen | js6890

GitHub: https://github.com/xiangbuchu77/sps-genai-assignment1/tree/assignment4-advanced-images

- [Submission report and nine answers](Assignment4_Submission.pdf)
- [Editable theory answers](Assignment4_Theory.md)
- [Diffusion model](app/diffusion.py) and [training](train_diffusion.py)
- [Energy model and Langevin sampler](app/energy.py) and [training](train_energy.py)
- [API](app/main.py) and [checkpoint-backed image service](app/advanced_generator.py)
- [Diffusion run](models/diffusion_metrics.json), [energy run](models/energy_metrics.json), [Docker HTTP verification](models/advanced_api_verification.json)
- Unfiltered samples: [diffusion](examples/cifar10_diffusion.png), [energy](examples/cifar10_energy.png)
- [Energy artifact comparison](models/energy_optimization.json) and [original energy samples](examples/cifar10_energy_before.png)
- [Before/after preview](examples/cifar10_energy_comparison.png) and [additional-seed sampling validation](models/energy_sampling_validation.json)

## Run the API with Docker

Both trained CIFAR-10 checkpoints and the earlier CNN/GAN checkpoints are included.
CPU inference needs no GPU, dataset, training step, or host model mount.

```bash
git clone --branch assignment4-advanced-images --single-branch https://github.com/xiangbuchu77/sps-genai-assignment1.git
cd sps-genai-assignment1
docker build -t sps-genai-assignment4 .
docker run --rm --name sps-genai-assignment4 -p 127.0.0.1:8764:80 sps-genai-assignment4
```

Open http://127.0.0.1:8764/docs. The first build needs Internet for dependencies
and the existing spaCy English word-vector package. Model weights are embedded.

```bash
curl -X POST http://127.0.0.1:8764/generate-diffusion \
  -H 'Content-Type: application/json' \
  -d '{"num_samples":16,"steps":50,"seed":42}' --output diffusion.png

curl -X POST http://127.0.0.1:8764/generate-energy \
  -H 'Content-Type: application/json' \
  -d '{"num_samples":16,"steps":512,"seed":42}' --output energy.png
```

Both responses are RGB PNG grids of 32 x 32 images. `num_samples` accepts
integers 1-16; `seed` accepts integers 0-4294967295. Diffusion `steps` accepts
1-100 (default 50); energy `steps` accepts 1-1000 (default 512). These are
unconditional models: no class label is requested or selected. More sampling
steps do not guarantee higher semantic image quality.

Headers identify the model, dataset, training epoch/count, sample count, steps,
seed and native image size. Request-local RNGs make repeated requests with the
same arguments reproducible within the same runtime without reseeding global
RNG state. Each model serializes its sampling requests. Pixel equality across
devices or PyTorch versions is not promised.

The earlier `GET /`, `POST /generate`, `POST /embedding`, `POST /classify`, and
`POST /generate-image` routes remain available. The last is the MNIST GAN;
the two new routes generate RGB CIFAR-10 samples.

## Training

Each model runs 10 complete epochs on all 50,000 official CIFAR-10 training
images, batch size 128, including the final partial batch: 391 updates per epoch.
Labels are ignored. Native RGB32 pixels are mapped to [-1,1]. The scripts
download/check the official dataset in `data/`. Test images are excluded from
optimization; final diagnostics use the first 1,000 official test images with
no checkpoint selection on those images.

### Diffusion

- Time-conditioned residual U-Net: widths 32, 64, 96, 128, GroupNorm and skip connections.
- Interleaved sinusoidal timestep embedding, max period 10000.
- 200-step cosine noise schedule and Gaussian-noise prediction with MSE.
- AdamW, learning rate 0.0002, weight decay 0.0001, gradient-norm clip 1.0.
- Random horizontal flips and EMA decay 0.995; inference uses EMA weights.
- DDIM sampling with eta=0; the saved 64-image grid uses 50 sampling steps.
- [Per-epoch history](models/diffusion_training_history.json).

### Energy model

- Four stride-1 convolutions with SiLU, each followed by 2x2 average pooling, and a scalar energy head (77,793 parameters). The alternative `strided` architecture remains supported for the original checkpoint; lower energy represents a more plausible image.
- Persistent replay capacity 8192; 5% uniform-noise restarts.
- 60 Langevin steps per negative training chain: noise standard deviation 0.005, input-gradient clipping to [-0.03,0.03], step size 10, pixel clipping to [-1,1].
- Contrastive loss: mean(E(real)) - mean(E(negative)), plus 0.1 times the sum of mean(E(real)^2) and mean(E(negative)^2).
- Adam, learning rate 0.0001, betas (0,0.999), parameter gradient-norm clip 0.1.
- Sampling freezes model parameters and restores flags/modes afterward. Autograd updates image inputs; no sigmoid is applied to energy scores.
- The optimized sampler starts from uniform noise and uses 512 Langevin steps. Each step evaluates energy at a circular spatial shift drawn independently from [-2,2] pixels per axis, then maps the gradient back to the original image coordinates. The offset RNG uses seed+999 and does not alter the noise RNG sequence.
- Spatial jitter estimates gradients of translation-averaged energy. Together with clipping and finite-step dynamics, it is a sampling heuristic, not exact equilibrium sampling from the original unshifted energy. Circular boundaries are artificial; no output blur or other image filtering is applied.
- The response headers record `X-Sampling-Jitter` and `X-Energy-Architecture`. Setting `sampling_jitter=0` on the Python model restores the original unshifted sampler.
- [Per-epoch history](models/energy_training_history.json).

### Reproduce locally

Python 3.12 is required. Automatic device selection prefers CUDA, then Apple
MPS, then CPU. CPU training can be slower. Inference weights are supplied, so
retraining is optional when testing the API.

```bash
uv sync --frozen
uv run python train_diffusion.py --epochs 10 --device auto
uv run python train_energy.py --epochs 10 --device auto
uv run python tools/configure_energy_sampling.py --jitter 2 --steps 512
uv run uvicorn app.main:app --host 127.0.0.1 --port 8764
```

JSON records include actual data counts, updates, losses, software versions,
checkpoint hashes and diagnostics. The fixed final epoch is submitted.
`--max-batches` is for diagnostics and is not used for the submitted models.
Retraining replaces weights/examples; rebuild Docker afterward. Energy
`--resume` restores weights, optimizer and history but restarts RNG/replay,
so it does not exactly replay an uninterrupted run. Reapply
`tools/configure_energy_sampling.py` after any further training; jitter is an
inference-only setting in this submitted run.

All 64 displayed samples are included without filtering. These small educational
models have limited sample quality. Diffusion images are blurry and suggest
coarse forms. Revised energy samples have much weaker periodic checkerboard
texture and high-frequency grain but remain blurry, with residual artifacts;
CIFAR-10 objects are not reliably recognizable. Noise MSE, contrastive loss and
energy separation do not establish semantic image quality or normalized likelihood. No FID, Inception Score or photorealism claim is made.

The final comparison changes the architecture, trained weights, step count and
jitter together; it does not isolate a single cause. It uses all 64 outputs at
seed 1234, without selection, measured
before grid padding or enlargement. Spatial jitter reduced periodic artifacts
across three tested seeds; lower high-frequency power can also mean blur, so it
does not establish better object recognition. The first 64 official test images
were consulted as a texture reference during optimization. The archived original
checkpoint and run record are in [models/energy_baseline](models/energy_baseline).
The input-gradient mechanism motivating jitter is described by
[Odena et al., Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/).
In the fixed-seed final comparison, high-frequency power changed from 0.3354 to
0.0481 and period-2 axis power from 0.02133 to 0.002110. Low-frequency pairwise
RMS distance changed from 0.3397 to 0.4577; it is a coarse variation diagnostic.
The revised high-frequency fraction is below the real-reference fraction
(0.07887), consistent with the remaining oversmoothing limitation.

Recreate the before/after comparison after configuring the final checkpoint:

```bash
uv run python tools/compare_energy.py \
  --before-checkpoint models/energy_baseline/cifar10_energy.pt \
  --after-checkpoint models/cifar10_energy.pt \
  --before-steps 256 --after-steps 512 --before-jitter 0 --after-jitter 2
```

## Verification

```bash
uv run pytest tests -q
uv run python tools/verify_assignment4_theory.py
uv run python tools/verify_assignment4_api.py \
  --container sps-genai-assignment4 --base-url http://127.0.0.1:8764
```

Tests check diffusion embeddings/noising, parameter updates, EBM input gradients
and energy descent, preservation of model state/global RNG, checkpoint loading,
PNG responses, strict invalid-request rejection, and earlier endpoints. The
Docker verifier checks actual HTTP responses, container health, absence of host
mounts, repeated-request reproducibility, metadata, and checkpoint SHA-256 equality.

[Theory verification](models/theory_verification.json) records numerical answers
and expected error paths. The report distinguishes the assignment's
max-period-10000 encoding from the Week 8 notebook's separate noise-variance
conditioning convention.

Earlier reports: [Assignment 1](Assignment1_Submission.pdf),
[Assignment 2](Assignment2_Submission.pdf), [Assignment 3](Assignment3_Submission.pdf).
