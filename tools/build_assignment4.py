"""Build one black-text Assignment 4 PDF from verified final run records.

Use the bundled Python runtime with ReportLab/Pillow installed. The builder
refuses incomplete training runs and unverified or stale Docker checkpoints.
It creates only Assignment4_Submission.pdf at the repository root.
"""

import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(
    "/Users/gordon/.cache/codex-runtimes/codex-primary-runtime/dependencies/"
    "native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype"
)
GITHUB = "https://github.com/xiangbuchu77/sps-genai-assignment1/tree/assignment4-advanced-images"
OUTPUT = ROOT / "Assignment4_Submission.pdf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), f"Final evidence is missing: {relative}")
    return json.loads(path.read_text())


def final_records():
    diffusion = read_json("models/diffusion_metrics.json")
    energy = read_json("models/energy_metrics.json")
    api = read_json("models/advanced_api_verification.json")
    theory = read_json("models/theory_verification.json")
    histories = {}
    for kind, metrics in (("diffusion", diffusion), ("energy", energy)):
        require(metrics.get("dataset") == "CIFAR-10", f"Wrong {kind} dataset")
        require(metrics.get("full_training") is True,
                f"The {kind} run must explicitly record full_training=true")
        require(metrics.get("epochs") == 10, f"The final {kind} run must have 10 completed epochs")
        require(metrics.get("final_epoch", {}).get("epoch") == 10,
                f"The {kind} final epoch record is incomplete")
        require(metrics.get("training_config", {}).get("max_batches") is None,
                f"The {kind} run is a diagnostic subset")
        history = read_json(f"models/{kind}_training_history.json")
        require([row.get("epoch") for row in history] == list(range(1, 11)),
                f"The {kind} history must contain epochs 1 through 10 exactly once")
        require(all(row.get("examples") == 50000 for row in history),
                f"The {kind} run did not process all 50,000 images in every epoch")
        for row in history:
            require(all(math.isfinite(value) for value in row.values()
                        if isinstance(value, (int, float))), f"Nonfinite {kind} history")
        require(metrics["final_epoch"] == history[-1], f"Stale {kind} final metrics")
        histories[kind] = history
    require(diffusion.get("train_count") == 50000, "Incomplete diffusion training split")
    require(energy.get("train_count_per_epoch") == 50000, "Incomplete energy training split")
    require(diffusion.get("sampling", {}).get("count") == 64
            and diffusion["sampling"].get("filtered") is False,
            "Diffusion figure must contain 64 unfiltered samples")
    require(energy.get("preview_count") == 64, "Energy figure must contain 64 samples")
    require("without filtering" in energy.get("quality_note", ""),
            "Energy sample record must explicitly state no filtering")
    require(api.get("status") == "passed", "Docker API verification has not passed")
    require(api.get("health") == "healthy" and api.get("host_mounts") == [],
            "Verification must use a healthy container with embedded checkpoints")
    require(all(row.get("expected_status") == row.get("actual_status")
                for row in api.get("http_checks", [])), "An HTTP check did not pass")
    require(theory.get("all_checks_passed") is True, "Theory verification has not passed")
    require(theory.get("submitted_implementation_check", {}).get("q2_embedding_matches") is True,
            "The implementation's timestep embedding must match Question 2")
    for kind, metrics in (("diffusion", diffusion), ("energy", energy)):
        generation = api.get("generations", {}).get(kind, {})
        require(generation.get("checkpoint_matches_local_sha256") is True,
                f"Docker {kind} checkpoint was not verified")
        require(generation.get("same_seed_reproducible_within_container") is True,
                f"Same-seed {kind} HTTP inference was not verified")
        checkpoint = generation.get("checkpoint", {})
        require(checkpoint.get("epoch") == 10 and checkpoint.get("train_count") == 50000,
                f"Docker {kind} checkpoint metadata is incomplete")
        digest = hashlib.sha256((ROOT / f"models/cifar10_{kind}.pt").read_bytes()).hexdigest()
        require(digest == metrics.get("checkpoint_sha256") == checkpoint.get("sha256"),
                f"Stale {kind} evidence: the checkpoint hashes do not agree")
        with PILImage.open(ROOT / f"examples/cifar10_{kind}.png") as image:
            require(image.mode == "RGB" and min(image.size) >= 250,
                    f"The {kind} sample grid is invalid")
    return diffusion, energy, api, theory, histories


def final_sampling_jitter(energy, api):
    generation = api["generations"]["energy"]
    config = generation["checkpoint"]["model_config"]
    value = energy.get("inference_sampling_jitter", config.get("sampling_jitter", 0))
    require(type(value) is int and 0 <= value <= 4, "Invalid final energy sampling jitter")
    header = generation.get("response_headers", {}).get("x-sampling-jitter")
    if header is not None:
        require(str(header) == str(value), "Docker sampling-jitter header and metrics disagree")
    return value


def optimization_record(energy, api):
    """Optional, hash-bound before/after evidence; never infer missing results."""
    if not (ROOT / "models/energy_optimization.json").is_file():
        return None
    record = read_json("models/energy_optimization.json")
    require(record.get("status") == "passed", "Energy optimization diagnostics are incomplete")
    sampling = record.get("sampling", {})
    require(sampling.get("count") == 64 and sampling.get("seed") == 1234
            and sampling.get("filtered") is False,
            "Compare all 64 unfiltered EBM samples at seed 1234")
    for phase in ("before", "after"):
        require(isinstance(record.get(phase), dict), f"Missing {phase} comparison metadata")
        phase_sampling = {**sampling, **record.get(phase, {}).get("sampling", {})}
        phase_sampling.setdefault("sampling_jitter", 0)
        require(phase_sampling.get("count") == 64 and phase_sampling.get("seed") == 1234
                and phase_sampling.get("filtered") is False,
                "Each comparison grid must contain the same 64 unfiltered seed-1234 outputs")
        require(phase_sampling.get("steps") in {256, 512},
                "Record the actual 256- or 512-step EBM comparison settings")
        require(type(phase_sampling["sampling_jitter"]) is int
                and 0 <= phase_sampling["sampling_jitter"] <= 4,
                "Record spatial sampling jitter as an integer from zero to four")
        record[phase]["resolved_sampling"] = phase_sampling
    before_sampling = record["before"]["resolved_sampling"]
    after_sampling = record["after"]["resolved_sampling"]
    require(energy.get("preview_count") == after_sampling["count"]
            and energy.get("preview_seed") == after_sampling["seed"]
            and energy.get("inference_langevin_steps") == after_sampling["steps"],
            "The final EBM figure does not use the recorded comparison configuration")
    paths = {
        "before": ("models/energy_baseline/cifar10_energy.pt",
                   "examples/cifar10_energy_before.png"),
        "after": ("models/cifar10_energy.pt", "examples/cifar10_energy.png"),
    }
    for phase, (checkpoint_path, grid_path) in paths.items():
        values = record.get(phase, {})
        for key, path in (("checkpoint_sha256", checkpoint_path), ("grid_sha256", grid_path)):
            require((ROOT / path).is_file(), f"Missing {phase} optimization evidence: {path}")
            actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            require(actual == values.get(key), f"Stale {phase} optimization {key}")
    baseline = read_json("models/energy_baseline/energy_metrics.json")
    require(baseline.get("full_training") is True and baseline.get("epochs") == 10
            and baseline.get("train_count_per_epoch") == 50000,
            "The comparison baseline must also be a complete 10-epoch run")
    require(baseline.get("preview_count") == before_sampling["count"]
            and baseline.get("preview_seed") == before_sampling["seed"]
            and baseline.get("inference_langevin_steps") == before_sampling["steps"]
            and baseline.get("inference_sampling_jitter", 0) == before_sampling["sampling_jitter"],
            "The original EBM figure does not use the comparison sampling configuration")
    require(baseline.get("checkpoint_sha256") == record["before"]["checkpoint_sha256"],
            "The original EBM checkpoint and its archived training record disagree")
    after_hash = record["after"]["checkpoint_sha256"]
    require(after_hash == energy["checkpoint_sha256"]
            == api["generations"]["energy"]["checkpoint"]["sha256"],
            "The optimized EBM is not the final Docker-verified checkpoint")
    final_config = api["generations"]["energy"]["checkpoint"]["model_config"]
    final_jitter = final_sampling_jitter(energy, api)
    require(final_jitter == after_sampling["sampling_jitter"],
            "The final EBM jitter setting disagrees with the comparison record")
    record["before"]["resolved_architecture"] = baseline["training_config"].get("architecture", "strided")
    record["after"]["resolved_architecture"] = final_config.get("architecture", "strided")
    for phase in ("before", "after"):
        if "architecture" in record[phase]:
            require(record[phase]["architecture"] == record[phase]["resolved_architecture"],
                    f"The {phase} comparison architecture is mislabeled")
    reference = record.get("reference", record.get("real_reference", {}))
    require(reference.get("dataset") == "CIFAR-10" and reference.get("count", 0) > 0
            and isinstance(reference.get("split"), str), "Missing real CIFAR-10 reference details")
    record["reference"] = reference
    rows = record.get("metric_rows", [])
    require(2 <= len(rows) <= 5, "Use two to five clearly defined optimization metrics")
    for row in rows:
        require(isinstance(row.get("name"), str) and isinstance(row.get("definition"), str),
                "Each optimization metric needs a name and definition")
        require(all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                    for key in ("before", "after", "real_reference")),
                "Optimization metrics must contain finite observed values")
    require(all(isinstance(record.get(key), str) and record[key].strip()
                for key in ("observed_changes", "remaining_limitations")),
            "Optimization evidence must include actual observations and remaining limitations")
    return record


def build():
    diffusion, energy, api, theory, histories = final_records()
    optimization = optimization_record(energy, api)
    for name, filename, fallback in (("DV", "DejaVuSans.ttf", "Helvetica"),
                                     ("DV-Bold", "DejaVuSans-Bold.ttf", "Helvetica-Bold")):
        if (FONT_DIR / filename).is_file():
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
        else:
            pdfmetrics.registerFont(pdfmetrics.Font(name, fallback, "WinAnsiEncoding"))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-Bold", italic="DV", boldItalic="DV-Bold")
    body = ParagraphStyle("body", fontName="DV", fontSize=9.5, leading=13.2,
                          textColor=colors.black, spaceAfter=6)
    title = ParagraphStyle("title", parent=body, fontName="DV-Bold", fontSize=17,
                           leading=22, spaceAfter=8)
    heading = ParagraphStyle("heading", parent=body, fontName="DV-Bold", fontSize=11.5,
                             leading=15, spaceBefore=8, spaceAfter=7, keepWithNext=True)
    subhead = ParagraphStyle("subhead", parent=body, fontName="DV-Bold", fontSize=9.5,
                             leading=13.2, spaceBefore=6, spaceAfter=4, keepWithNext=True)
    mono = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=8.4,
                          leading=11, spaceAfter=7)
    link_style = ParagraphStyle("link", parent=body, fontSize=9.5, leading=12.6,
                                splitLongWords=True)
    story = []

    def para(text, style=body, raw=False):
        story.append(Paragraph(text if raw else escape(text), style))

    def h(text):
        para(text, heading)

    def sub(text):
        para(text, subhead)

    def pre(text):
        require(all(len(line) <= 101 for line in text.splitlines()),
                "A code line is too long for readable PDF layout")
        story.append(Preformatted(text, mono))

    def table(rows, widths):
        cells = [[Paragraph(escape(str(cell)), body) for cell in row] for row in rows]
        item = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        item.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.black),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(item)
        story.append(Spacer(1, 7))

    def page():
        story.append(PageBreak())

    dt = diffusion["training_config"]
    et = energy["training_config"]
    dh, eh = histories["diffusion"], histories["energy"]
    de = diffusion["evaluation"]
    ef = energy["final_epoch"]
    energy_architecture = et.get("architecture", api["generations"]["energy"]["checkpoint"]["model_config"].get("architecture", "strided"))
    require(energy_architecture in {"strided", "avgpool"}, "Unknown EBM architecture")
    inference_jitter = final_sampling_jitter(energy, api)
    dcount = sum(row["examples"] for row in dh)
    ecount = sum(row["examples"] for row in eh)

    # Page 1: concrete final training and deployment evidence.
    para("Assignment 4: Advanced Image Generation", title)
    para("Jiajun Shen | js6890")
    para(f'GitHub: <link href="{GITHUB}" color="#000000">{GITHUB}</link>', link_style, raw=True)
    h("Part 1. CIFAR-10 models and deployment")
    para("I trained an unconditional diffusion model and an energy-based model on the complete official "
         "CIFAR-10 training split. Both use RGB images at 32 x 32, normalized to [-1,1]; class labels "
         "are not used. Each final checkpoint follows 10 full epochs over all 50,000 training images.")
    table([
        ["Recorded result", "Diffusion", "Energy model"],
        ["Trainable parameters", f"{diffusion['parameter_count']:,}", f"{energy['model_parameters']:,}"],
        ["Epochs / examples processed", f"10 / {dcount:,}", f"10 / {ecount:,}"],
        ["Optimizer updates", f"{sum(row['updates'] for row in dh):,}", f"{sum(row['updates'] for row in eh):,}"],
        ["Batch size / device", f"{dt['batch_size']} / {diffusion['device']}", f"{et['batch_size']} / {energy['device']}"],
        ["First to final epoch loss", f"MSE {dh[0]['noise_mse']:.6f} to {dh[-1]['noise_mse']:.6f}",
         f"Objective {eh[0]['loss']:.6f} to {eh[-1]['loss']:.6f}"],
    ], [166, 175, 175])
    sub("Diffusion configuration and diagnostic")
    para(f"The time-conditioned U-Net has base width {diffusion['model_config']['base_channels']}, "
         f"32 sinusoidal embedding features and {diffusion['model_config']['timesteps']} cosine-schedule "
         f"diffusion timesteps. AdamW uses learning rate {dt['learning_rate']:g}, weight decay "
         f"{dt['weight_decay']:g}, and EMA decay {dt['ema_decay']}; images receive random horizontal flips. "
         f"Training minimizes Gaussian-noise MSE. On the first 1,000 official test images using fixed "
         f"noise seed {de['fixed_noise_seed']}, MSE is {de['untrained_noise_mse']:.6f} for an untrained "
         f"network and {de['trained_ema_noise_mse']:.6f} for the final EMA checkpoint. This is a "
         "denoising diagnostic, not a generative image-quality score; the test probe did not select a checkpoint.")
    sub("Energy-model configuration and diagnostic")
    architecture_description = (
        "The revised avgpool architecture uses four stride-1 convolutions, each followed by "
        "2 x 2 average pooling, to target periodic input-gradient artifacts. "
        if energy_architecture == "avgpool" else
        "The strided architecture uses four learned stride-2 convolutions. "
    )
    para(architecture_description +
         f"The energy network returns one scalar per image; lower energy represents greater "
         f"model preference. Adam uses learning rate {et['learning_rate']:g}, betas {tuple(et['betas'])}, "
         f"and gradient-norm clipping {et['gradient_norm_clip']}. Each update uses {et['langevin_steps']} "
         f"Langevin steps, step size {et['step_size']:g}, noise standard deviation {et['noise_std']:g}, "
         f"a replay capacity of {et['replay_capacity']:,}, and restart probability {et['restart_probability']:g}.")
    pre("L = mean(E(real)) - mean(E(negative))\n"
        f"    + {et['energy_regularization_alpha']:g} * [mean(E(real)^2) + mean(E(negative)^2)]")
    para(f"Final epoch: real energy {ef['real_energy']:.6f}, negative energy {ef['negative_energy']:.6f}. "
         f"A separate 1,000-image test probe has mean energy {energy['diagnostic_mean_test_energy']:.6f}; "
         f"uniform-noise images have mean energy {energy['diagnostic_mean_uniform_noise_energy']:.6f}. "
         "Energy values and the signed contrastive objective are training diagnostics, not normalized "
         "likelihood, classification accuracy, FID, or proof of image realism.")

    # Page 2: unfiltered examples plus exact API behavior and startup instructions.
    page()
    h("Generated samples and API verification")
    images = [Image(str(ROOT / f"examples/cifar10_{kind}.png"), width=235, height=235)
              for kind in ("diffusion", "energy")]
    grid_table = Table([images], colWidths=[258, 258])
    grid_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(grid_table)
    para(f"Left: all 64 diffusion samples from final EMA weights, seed {diffusion['sampling']['seed']}, "
         f"{diffusion['sampling']['steps']} DDIM steps (eta=0). Right: all 64 energy-model samples, "
         f"seed {energy['preview_seed']}, {energy['inference_langevin_steps']} Langevin steps. The grids "
         "show every generated sample without filtering or selection. They are examples of the models' "
         "outputs; no FID, Inception Score, convergence, or semantic quality claim is made.")
    final_energy_review = energy.get("sample_visual_review") or (
        optimization["remaining_limitations"] if optimization else
        "Samples have substantial noise and checkerboard artifacts; CIFAR-10 objects are not reliably recognizable."
    )
    para("Diffusion samples are blurry and only suggest coarse forms. Energy model: " + final_energy_review)
    if optimization:
        para("The final page records the original and selected energy-model sampling settings "
             "and compares their descriptive texture diagnostics.")
    sub("FastAPI and Docker")
    para("POST /generate-diffusion and POST /generate-energy return RGB PNG grids from the trained "
         "checkpoints. Both accept strict integers: num_samples 1-16 and seed 0-4294967295. "
         "Diffusion accepts steps 1-100 (default 50); energy accepts steps 1-1000 (default 512). "
         "Seeds use request-local random generators. "
         "The energy sampler differentiates energy with respect to image pixels while freezing model weights.")
    pre("docker build -t sps-genai-assignment4 .\n"
        "docker run --rm -p 127.0.0.1:8764:80 sps-genai-assignment4\n\n"
        "curl -X POST http://127.0.0.1:8764/generate-diffusion \\\n"
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"num_samples":16,"seed":42,"steps":50}\' -o diffusion.png\n\n'
        "curl -X POST http://127.0.0.1:8764/generate-energy \\\n"
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"num_samples":16,"seed":42,"steps":512}\' -o energy.png')
    para(f"Actual Docker verification passed {len(api['http_checks'])} HTTP checks in a healthy container "
         "without host mounts. Both embedded checkpoint hashes matched the packaged weights; each "
         "checkpoint reports epoch 10 and 50,000 training images. Repeated requests with the same seed "
         "returned identical PNG bytes in that exact container. Invalid inputs returned HTTP 422. The "
         "existing text, embedding, classification and GAN endpoints also passed their checks. "
         "Pixel equality across different hardware or runtimes is not assumed.")

    # Page 3: full requested frequency calculation.
    page()
    h("Part 2. Building blocks of a diffusion model")
    h("Question 1. Sinusoidal timestep embedding")
    para("Let the even embedding dimension be d, maximum-period parameter be M, and dimensions "
         "be indexed from zero. A pair index k selects a geometric frequency. Interleaved sine and "
         "cosine dimensions are defined as follows, using radians:")
    pre("k = 0, ..., d/2 - 1\n"
        "omega_k = M^(-2k/d)\n"
        "e_(2k)(t)   = sin(t * omega_k) = sin(t / M^(2k/d))\n"
        "e_(2k+1)(t) = cos(t * omega_k) = cos(t / M^(2k/d))")
    para("For dimension i, set k=floor(i/2); choose sine for even i and cosine for odd i. Multiple "
         "frequencies encode the same timestep at different scales. This applies the sinusoidal "
         "Transformer position-encoding construction to diffusion time [1].")
    h("Question 2. d = 8, t = 1, M = 10000")
    pre("2k/d         = [0, 1/4, 1/2, 3/4]\n"
        "M^(2k/d)     = [1, 10, 100, 1000]\n"
        "t / M^(2k/d) = [1, 0.1, 0.01, 0.001]\n\n"
        "e(1) = [sin(1), cos(1), sin(0.1), cos(0.1),\n"
        "        sin(0.01), cos(0.01), sin(0.001), cos(0.001)]\n\n"
        "     = [0.8414709848, 0.5403023059,\n"
        "        0.0998334166, 0.9950041653,\n"
        "        0.0099998333, 0.9999500004,\n"
        "        0.0009999998, 0.9999995000]")
    pre("import math\n"
        "import torch\n"
        "d, max_period = 8, 10000.0\n"
        "k = torch.arange(d // 2, dtype=torch.float64)\n"
        "frequencies = torch.exp(-math.log(max_period) * k / (d // 2))\n"
        "angles = 1.0 * frequencies\n"
        "embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten()\n"
        "print(embedding)")
    para("The submitted app/diffusion.py uses this exact interleaved convention and the verification "
         "script checks it against these values. A sine-then-cosine layout is an equivalent permutation. "
         "The supplied course notebook instead embeds noise variance with 2*pi times frequencies "
         "from 1 to 1000; that is a separate conditioning design. The values above follow this "
         "question's explicit maximum-period-10000 assumption.")

    # Page 4: Q3-Q5, including noising and denoising equations.
    page()
    h("Question 3. Transformer positions and diffusion time")
    para("Both transform a scalar into multiple sine/cosine features. In the original Transformer, "
         "the scalar is a token's position and its encoding is added to token embeddings to provide "
         "sequence-order information [1]. In diffusion, the scalar is a timestep or noise level; its "
         "embedding conditions the denoising network, for example through projected features in "
         "residual blocks. It specifies the corruption level to remove. One image normally has one "
         "timestep shared across its pixels. The key difference is token location versus image noise stage.")
    h("Question 4. Bottleneck spatial resolution")
    pre("64 x 64 -> 32 x 32 -> 16 x 16 -> 8 x 8\n"
        "64 / 2^3 = 8")
    para("Thus the bottleneck is 8 x 8, assuming each stride-2 block halves each spatial dimension. "
         "The channel count is an independent architecture choice. More generally:")
    pre("H_out = floor((H_in + 2p - dilation*(kernel - 1) - 1) / stride + 1)")
    para("For example, kernel=3, padding=1, dilation=1, stride=2 produces this halving sequence. "
         "Three explicit convolutions verified an 8 x 8 output.")
    h("Question 5. U-Net output and loss")
    para("In the noise-prediction model, the U-Net outputs predicted Gaussian noise epsilon_theta(x_t,t). "
         "Its output has the same tensor shape as x_t: an RGB batch [B,3,H,W] produces noise estimates "
         "[B,3,H,W]. It does not output a class label. Training constructs a noisy image using a known "
         "sample of Gaussian noise:")
    pre("epsilon ~ Normal(0, I)\n"
        "alpha_t = 1 - beta_t;  alpha_bar_t = product_(s=1 to t) alpha_s\n"
        "x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*epsilon\n"
        "predicted_noise = epsilon_theta(x_t, t)")
    para("The supplied course practical uses nn.L1Loss(): mean absolute error (MAE) between "
         "predicted noise and sampled noise. Standard DDPM [2] and the submitted CIFAR-10 "
         "implementation instead use mean squared error (MSE), averaging over batch, channels and pixels:")
    pre("L_course = mean(|epsilon - predicted_noise|)\n"
        "L_simple = E_[x_0,t,epsilon] [||epsilon - epsilon_theta(x_t,t)||^2]")
    pre("predicted_noise = unet(noisy_images, timesteps)\n"
        "loss = torch.nn.functional.mse_loss(predicted_noise, sampled_noise)\n"
        "optimizer.zero_grad(set_to_none=True)\n"
        "loss.backward()\n"
        "optimizer.step()\n\n"
        "estimated_x0 = (x_t - sqrt(1-alpha_bar_t)*predicted_noise)\n"
        "               / sqrt(alpha_bar_t)")
    para("For the course version, use functional.l1_loss instead of mse_loss. Both compare predicted "
         "noise with sampled noise. For target [-1,0,1,2] and zero predictions, MAE=(1+0+1+2)/4=1.0 "
         "and MSE=(1+0+1+4)/4=1.5; both were verified. The clean-image estimate is used during "
         "sampling. Code indices 0,...,T-1 are zero-based; index zero is the first noising step.")

    # Page 5: Q6 and Q7 subparts, with their full executable examples.
    page()
    h("Part 3. Building blocks of an energy model")
    h("Question 6. Basic gradient calculations")
    sub("(a) Expected gradient")
    pre("y = x^2 + 3x\n"
        "dy/dx = 2x + 3\n"
        "At x=2: dy/dx = 2*2 + 3 = 7\n\n"
        "import torch\n"
        "x = torch.tensor([2.0], requires_grad=True)\n"
        "y = x**2 + 3*x\n"
        "y.backward()\n"
        'print("x.grad =", x.grad)\n'
        "# x.grad = tensor([7.])")
    sub("(b) Setting requires_grad=False")
    para("For this expression no input then requires gradients, so y has no recorded gradient "
         "history. y.backward() raises RuntimeError: 'element 0 of tensors does not require grad "
         "and does not have a grad_fn'. x.grad remains None; PyTorch has not calculated a zero "
         "derivative. If another input requires gradients, that input can still be differentiated "
         "while x is treated as constant.")
    sub("(c) Default requires_grad flag")
    para("torch.tensor defaults to requires_grad=False [3]. For a new floating-point tensor, "
         "explicitly set requires_grad=True when its gradient is needed.")
    h("Question 7. Gradients with respect to weights")
    sub("(a) Result for the original weights")
    para("The original w=torch.tensor([1.0,3.0]) does not request gradients. The original code "
         "prints x.grad=tensor([7.]) and w.grad=None. These constant weights affect the derivative "
         "with respect to x, but autograd does not accumulate gradients into w.grad.")
    sub("(b) Modified code and derivatives")
    pre("x = torch.tensor([2.0], requires_grad=True)\n"
        "w = torch.tensor([1.0, 3.0], requires_grad=True)\n"
        "y = w[0]*x**2 + w[1]*x\n"
        "y.backward()\n"
        'print("x.grad =", x.grad)  # tensor([7.])\n'
        'print("w.grad =", w.grad)  # tensor([4., 2.])\n\n'
        "dy/dx   = 2*w[0]*x + w[1] = 2*1*2 + 3 = 7\n"
        "dy/dw[0] = x^2 = 4;  dy/dw[1] = x = 2")
    sub("(c) Default behavior for an independent tensor")
    para("The constructor default is still False [3]. Enabling gradients on x does not "
         "automatically enable them on an independently created w.")

    # Page 6: preserve the graph, distinguish new leaves, and reset gradients.
    page()
    h("Question 8. Breaking the graph")
    para("y=x*3 has an autograd connection to x. z=y.detach() disconnects z from that history "
         "and sets z.requires_grad=False [4]. Thus w=z*2 also has no gradient history, and "
         "w.backward() raises the no-grad_fn RuntimeError.")
    para("Keep z, but preserve its connection by writing z=y or z=y.clone():")
    pre("import torch\n"
        "x = torch.tensor([1.0], requires_grad=True)\n"
        "y = x * 3\n"
        "z = y.clone()\n"
        "w = z * 2\n"
        "w.backward()\n"
        'print("x.grad =", x.grad)  # tensor([6.])\n\n'
        "dw/dx = (dw/dz)*(dz/dy)*(dy/dx) = 2*1*3 = 6")
    para("clone() copies values while preserving the gradient connection. In contrast, "
         "y.detach().requires_grad_(True) creates a new leaf: z.grad becomes tensor([2.]), "
         "but x.grad stays None. Enabling gradients on a detached tensor does not restore "
         "its previous connection.")
    h("Question 9. Gradient accumulation")
    pre("First:  d(2x)/dx = 2  -> x.grad = tensor([2.])\n"
        "Second: d(3x)/dx = 3 -> x.grad = tensor([5.])  # 2 + 3")
    para("backward() adds gradients to the existing .grad of a leaf tensor [5]. The result "
         "5 is normal accumulation, not the derivative of y2 alone. This is useful when "
         "deliberately accumulating minibatches; otherwise reset the stored gradient:")
    pre("x = torch.tensor([1.0], requires_grad=True)\n"
        "y1 = x * 2\n"
        "y1.backward()\n"
        'print("After first backward:", x.grad)  # tensor([2.])\n\n'
        "x.grad = None  # Alternatively: x.grad.zero_()\n"
        "y2 = x * 3\n"
        "y2.backward()\n"
        'print("After reset and second backward:", x.grad)  # tensor([3.])')
    para("In model training, normally call optimizer.zero_grad(set_to_none=True) before "
         "loss.backward() for each intended update. These expressions create separate forward "
         "graphs, so retain_graph=True is unnecessary and would not clear accumulated gradients.")
    sub("Executed verification")
    para(f"The numerical and autograd examples were executed on CPU with Python {theory['python_version']} "
         f"and PyTorch {theory['pytorch_version']}. All assertions passed, including the expected "
         "errors, the corrected gradients, the embedding values, and the submitted U-Net's "
         "noising equation and output shape. These structural tests use random weights; "
         "the training and Docker evidence on pages 1-2 concerns the actual final checkpoints.")

    # Page 7: sources and concrete evidence locations, with black clickable links.
    page()
    h("References")
    refs = [
        ("[1] Vaswani et al. Attention Is All You Need, Section 3.5.",
         "https://arxiv.org/html/1706.03762v7#S3.SS5"),
        ("[2] Ho et al. Denoising Diffusion Probabilistic Models, Section 3.4.",
         "https://arxiv.org/html/2006.11239v2#S3.SS4"),
        ("[3] PyTorch 2.14: torch.tensor (requires_grad default).",
         "https://docs.pytorch.org/docs/2.14/generated/torch.tensor.html"),
        ("[4] PyTorch 2.14: Tensor.detach.",
         "https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.detach.html"),
        ("[5] PyTorch: Automatic Differentiation with torch.autograd (accumulation).",
         "https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html"),
    ]
    for label, url in refs:
        para(label)
        para(f'<link href="{url}" color="#000000">{url}</link>', link_style, raw=True)
        story.append(Spacer(1, 4))
    h("Included implementation and evidence")
    para("The assignment PDF supplies the questions. The course's Week 8 diffusion and energy "
         "notebooks informed the implementation. The submitted branch includes the following "
         "code, trained weights and execution records:")
    pre("app/diffusion.py             app/energy.py\n"
        "app/advanced_generator.py    app/main.py\n"
        "train_diffusion.py           train_energy.py\n"
        "Dockerfile                   README.md\n\n"
        "models/cifar10_diffusion.pt   models/cifar10_energy.pt\n"
        "models/diffusion_metrics.json\n"
        "models/energy_metrics.json\n"
        "models/diffusion_training_history.json\n"
        "models/energy_training_history.json\n"
        "models/advanced_api_verification.json\n"
        "models/theory_verification.json\n\n"
        "examples/cifar10_diffusion.png\n"
        "examples/cifar10_energy.png\n"
        "tools/verify_assignment4_api.py\n"
        "tools/verify_assignment4_theory.py\n"
        "Assignment4_Theory.md")
    para("The metrics describe the exact final checkpoint hashes verified inside Docker. "
         "Training histories retain every full epoch. Generated-image grids preserve all 64 "
         "fixed-seed examples; API response grids and request payloads provide additional "
         "inference evidence.")

    if optimization:
        page()
        h("Energy-model artifact comparison")
        comparison_images = [
            Image(str(ROOT / "examples/cifar10_energy_before.png"), width=210, height=210),
            Image(str(ROOT / "examples/cifar10_energy.png"), width=210, height=210),
        ]
        images_table = Table([comparison_images], colWidths=[258, 258])
        images_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                         ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(images_table)
        before = optimization["before"]
        after = optimization["after"]
        bs, ats = before["resolved_sampling"], after["resolved_sampling"]
        para(f"Left: baseline {before['resolved_architecture']} model, {bs['steps']} steps, "
             f"jitter {bs['sampling_jitter']}. Right: selected {after['resolved_architecture']} model, "
             f"{ats['steps']} steps, jitter {ats['sampling_jitter']}. Each grid contains all 64 outputs "
             "at seed 1234, without filtering or smoothing. The model weights follow 10 full training epochs.")
        if optimization.get("method_description"):
            para(optimization["method_description"])
        metric_table = [["Texture diagnostic", "Original", "Revised", "Real CIFAR-10"]]
        metric_table.extend([[row["name"], f"{row['before']:.4g}", f"{row['after']:.4g}",
                              f"{row['real_reference']:.4g}"] for row in optimization["metric_rows"]])
        table(metric_table, [225, 97, 97, 97])
        para("Definitions: " + "; ".join(f"{row['name']}: {row['definition']}"
                                         for row in optimization["metric_rows"]) + ".")
        reference = optimization["reference"]
        para(f"Metrics use individual raw 32 x 32 RGB tensors before grid padding or resizing. "
             f"The real reference is {reference['count']} {reference['split']} images. "
             "It informed comparison and is not an untouched final test.")
        para(optimization["remaining_limitations"])
        changes = sum((bs["steps"] != ats["steps"],
                       bs["sampling_jitter"] != ats["sampling_jitter"],
                       before["resolved_architecture"] != after["resolved_architecture"]))
        if changes > 1:
            para("More than one setting changed, so this comparison does not isolate a single cause.")
        if inference_jitter:
            para(f"Spatial jitter applies circular shifts of up to {inference_jitter} pixels per axis "
                 "during energy-gradient updates, without smoothing completed images. It approximates "
                 "a translation-averaged energy and introduces wrap boundaries; it is not exact "
                 "sampling from the original unshifted energy.")
        para('The changes target a possible source of periodic pixel gradients '
             '(<link href="https://distill.pub/2016/deconv-checkerboard/" color="#000000">'
             'Odena et al., 2016</link>). Average pooling does not guarantee alias-free sampling '
             '(<link href="https://proceedings.mlr.press/v97/zhang19a.html" color="#000000">'
             'Zhang, 2019</link>).', raw=True)

    def footer(canvas, doc):
        canvas.setFillColor(colors.black)
        canvas.setFont("DV", 9.5)
        canvas.drawCentredString(letter[0]/2, 25, str(doc.page))

    SimpleDocTemplate(
        str(OUTPUT), pagesize=letter, leftMargin=48, rightMargin=48,
        topMargin=38, bottomMargin=42, title="Assignment 4: Advanced Image Generation",
        author="Jiajun Shen",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    build()
