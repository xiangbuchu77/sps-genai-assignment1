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
  -d '{"num_samples":16,"steps":256,"seed":42}' --output energy.png
```

Both responses are RGB PNG grids of 32 x 32 images. `num_samples` accepts
integers 1-16; `seed` accepts integers 0-4294967295. Diffusion `steps` accepts
1-100 (default 50); energy `steps` accepts 1-1000 (default 256). These are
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

- Four stride-2 convolutions with SiLU and a scalar energy head; lower energy represents a more plausible image.
- Persistent replay capacity 8192; 5% uniform-noise restarts.
- 60 Langevin steps per negative training chain: noise standard deviation 0.005, input-gradient clipping to [-0.03,0.03], step size 10, pixel clipping to [-1,1].
- Contrastive loss: mean(E(real)) - mean(E(negative)), plus 0.1 times the sum of mean(E(real)^2) and mean(E(negative)^2).
- Adam, learning rate 0.0001, betas (0,0.999), parameter gradient-norm clip 0.1.
- Sampling freezes model parameters and restores flags/modes afterward. Autograd updates image inputs; no sigmoid is applied to energy scores.
- The saved 64-image grid starts from uniform noise and uses 256 Langevin steps.
- [Per-epoch history](models/energy_training_history.json).

### Reproduce locally

Python 3.12 is required. Automatic device selection prefers CUDA, then Apple
MPS, then CPU. CPU training can be slower. Inference weights are supplied, so
retraining is optional when testing the API.

```bash
uv sync --frozen
uv run python train_diffusion.py --epochs 10 --device auto
uv run python train_energy.py --epochs 10 --device auto
uv run uvicorn app.main:app --host 127.0.0.1 --port 8764
```

JSON records include actual data counts, updates, losses, software versions,
checkpoint hashes and diagnostics. The fixed final epoch is submitted.
`--max-batches` is for diagnostics and is not used for the submitted models.
Retraining replaces weights/examples; rebuild Docker afterward. Energy
`--resume` restores weights, optimizer and history but restarts RNG/replay,
so it does not exactly replay an uninterrupted run.

All 64 displayed samples are included without filtering. These small educational
models have limited sample quality. Diffusion images are blurry and suggest
coarse forms. Energy samples show substantial noise and checkerboard artifacts;
CIFAR-10 objects are not reliably recognizable. Noise MSE, contrastive loss and
energy separation do not establish semantic image quality or normalized likelihood. No FID, Inception Score or photorealism claim is made.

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
