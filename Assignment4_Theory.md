# Assignment 4 - Theory Answers

These answers follow the numbering in the assignment. All numerical examples and PyTorch gradient examples were executed on CPU with Python 3.12.13 and PyTorch 2.14.0. The companion `tools/verify_assignment4_theory.py` reproduces the calculations and writes `models/theory_verification.json`.

## Question 1 - Sinusoidal timestep embedding

A sinusoidal embedding converts a scalar timestep into a vector of sine and cosine values at several frequencies. For even embedding dimension $d$, let $M$ be the maximum-period parameter, and index dimensions from zero. For pair index $k=0,\ldots,d/2-1$, define

$$
\omega_k=M^{-2k/d}.
$$

Using interleaved sine and cosine dimensions, the embedding is

$$
e_{2k}(t)=\sin(t\omega_k)
=\sin\left(\frac{t}{M^{2k/d}}\right),
\qquad
e_{2k+1}(t)=\cos(t\omega_k)
=\cos\left(\frac{t}{M^{2k/d}}\right).
$$

Equivalently, for the requested $i$-th dimension, set $k=\lfloor i/2\rfloor$ and choose sine for even $i$, cosine for odd $i$. Trigonometric arguments are in radians. The frequencies form a geometric progression. This is the standard sinusoidal position-encoding construction, with timestep taking the place of token position. [1]

I use this interleaved convention consistently in Questions 1 and 2. Some implementations concatenate all sine components and then all cosine components; that changes the vector's ordering but does not change its information.

## Question 2 - Eight-dimensional embedding at t = 1

For $d=8$ and $M=10000$, the four exponents are

$$
\frac{2k}{d}\in\{0,\tfrac14,\tfrac12,\tfrac34\}.
$$

Therefore the denominators are

$$
10000^{2k/8}\in\{1,10,100,1000\},
$$

and the four angles at $t=1$ are $1,0.1,0.01,0.001$. Substituting into Question 1 gives

$$
e(1)=\big[
\sin(1),\cos(1),
\sin(0.1),\cos(0.1),
\sin(0.01),\cos(0.01),
\sin(0.001),\cos(0.001)
\big].
$$

Numerically, rounded to ten decimal places,

```text
[0.8414709848, 0.5403023059,
 0.0998334166, 0.9950041653,
 0.0099998333, 0.9999500004,
 0.0009999998, 0.9999995000]
```

The following code reproduces the calculation:

```python
import math
import torch

d, max_period = 8, 10000.0
t = torch.tensor(1.0, dtype=torch.float64)
k = torch.arange(d // 2, dtype=torch.float64)
frequencies = torch.exp(-math.log(max_period) * k / (d // 2))
angles = t * frequencies
embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten()
print(embedding)
```

If using the all-sines-then-all-cosines layout, the same components instead appear as

```text
[0.8414709848, 0.0998334166, 0.0099998333, 0.0009999998,
 0.5403023059, 0.9950041653, 0.9999500004, 0.9999995000]
```

**Implementation note.** The submitted `app/diffusion.py` uses exactly the interleaved maximum-period-10000 convention above, verified numerically against Question 2. The supplied Week 8 notebook uses a different frequency scale: $\sin(2\pi f_k v)$ and $\cos(2\pi f_k v)$, with frequencies geometrically spaced from 1 to 1000, a sine-then-cosine layout, and noise variance $v$ as input. That is a valid alternative conditioning design; it does not change the explicit calculation requested here.

## Question 3 - Relationship to Transformer positional encoding

Both encodings turn a scalar into a fixed-dimensional vector using multiple sinusoidal frequencies. In the original Transformer, the scalar is a token's sequence position; the encoding is added to token embeddings to provide order information. [1]

In a diffusion model, the scalar represents diffusion time or an equivalent noise level. Its embedding conditions the denoising network, often through projected features added to residual blocks or through feature modulation. It tells the model how much corruption it should remove. A single image normally has one timestep shared across all of its pixels during a training example.

The key difference is the meaning and use of the scalar: Transformer positional encoding describes **where a token occurs**, while diffusion time embedding describes **the noise stage of the image**.

## Question 4 - Bottleneck spatial resolution

Assuming each stride-2 block halves the spatial dimensions,

$$
64\times64\longrightarrow32\times32
\longrightarrow16\times16\longrightarrow8\times8.
$$

Thus the bottleneck resolution is **8 x 8**. Each dimension is divided by $2^3=8$, so $64/8=8$. The number of channels is an independent architecture choice and cannot be inferred from spatial downsampling alone.

Strictly, a convolution's output size also depends on its kernel size, padding, and dilation:

$$
H_{\mathrm{out}}=
\left\lfloor\frac{H_{\mathrm{in}}+2p-\delta(k-1)-1}{s}+1\right\rfloor.
$$

For the usual size-halving choice $k=3,p=1,\delta=1,s=2$, this produces the sequence above. Three such convolutions were executed to verify an 8 x 8 output.

## Question 5 - U-Net output and training loss

For the noise-prediction diffusion model, the U-Net outputs an estimate of the Gaussian noise added to the clean image:

$$
\widehat\epsilon=\epsilon_\theta(x_t,t).
$$

It outputs a tensor with the same batch, channel, height, and width dimensions as $x_t$, rather than a class label or a scalar. For example, noisy RGB images of shape $[B,3,64,64]$ give predicted noise of shape $[B,3,64,64]$.

During training, sample a clean image $x_0$, timestep $t$, and noise $\epsilon\sim\mathcal N(0,I)$. Define $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. Construct

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon.
$$

The known sampled noise is the training target. The **supplied course practical uses `nn.L1Loss()`**, so its loss is mean absolute error between predicted noise and sampled noise:

$$
\mathcal L_{\mathrm{course}}=
\frac{1}{BCHW}\sum_{b,c,h,w}
\left|\epsilon_{bchw}-\widehat\epsilon_{bchw}\right|.
$$

The standard DDPM simplified objective and the **submitted CIFAR-10 implementation** instead use mean squared error: [2]

$$
\mathcal L_{\mathrm{simple}}(\theta)=
\mathbb E_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\right].
$$

In code, a minibatch estimate averages over the batch and image elements:

```python
predicted_noise = unet(noisy_images, timesteps)
loss = torch.nn.functional.mse_loss(predicted_noise, sampled_noise)
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

For the course practical's loss, the corresponding line is `loss = torch.nn.functional.l1_loss(predicted_noise, sampled_noise)`. Both losses compare noise predictions with the sampled-noise target. As a numerical check, for true noise `[-1, 0, 1, 2]` and all-zero predictions, MAE is `(1+0+1+2)/4 = 1.0`, while MSE is `(1+0+1+4)/4 = 1.5`; both values were verified.

The clean image can also be estimated as

$$
\widehat x_0=
\frac{x_t-\sqrt{1-\bar\alpha_t}\,\widehat\epsilon}
{\sqrt{\bar\alpha_t}}.
$$

This reconstruction is useful in sampling, but the noise-prediction loss compares $\widehat\epsilon$ with $\epsilon$, not directly with $x_0$. The submitted code uses zero-based timestep indices `0,...,T-1`; index zero refers to the first noising step. The supplied course notebook expresses the same noising equation using `signal_rates` and `noise_rates`, and passes squared noise rate to the U-Net as its conditioning scalar.

## Question 6 - Basic gradient calculations

### (a) Expected gradient

For $y=x^2+3x$,

$$
\frac{dy}{dx}=2x+3.
$$

At $x=2$, this is $2(2)+3=7$. Executing the supplied code prints

```text
x.grad = tensor([7.])
```

### (b) Setting requires_grad=False

In this specific example, no input requires a gradient, so `y` has no recorded autograd history. Calling `y.backward()` raises

```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

`x.grad` remains `None`. This is an error on the backward call, not a computed zero derivative. If another input required gradients, PyTorch could still differentiate with respect to that other input while treating this `x` as a constant.

### (c) Default behavior

For a newly constructed `torch.tensor`, `requires_grad` defaults to **False**. To differentiate with respect to a new floating-point tensor, explicitly request `requires_grad=True`. The official constructor documentation confirms this default. [3]

## Question 7 - Gradients with respect to weights

### (a) Original code

The code defines

$$
y=w_0x^2+w_1x,
\quad x=2,\quad (w_0,w_1)=(1,3).
$$

Because `w` was created without `requires_grad=True`, adding the requested print statement produces

```text
x.grad = tensor([7.])
w.grad = None
```

`w` is treated as a constant for autograd. Its values still affect the derivative with respect to `x`, but PyTorch does not accumulate a gradient into `w.grad`.

### (b) Modified code and derivation

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)
y = w[0] * x**2 + w[1] * x
y.backward()
print("x.grad =", x.grad)
print("w.grad =", w.grad)
```

The derivatives are

$$
\frac{\partial y}{\partial x}=2w_0x+w_1=2(1)(2)+3=7,
$$

$$
\frac{\partial y}{\partial w_0}=x^2=4,
\qquad
\frac{\partial y}{\partial w_1}=x=2.
$$

The verified output is

```text
x.grad = tensor([7.])
w.grad = tensor([4., 2.])
```

### (c) Constructor default

The default remains `requires_grad=False`; setting it on `x` does not automatically set it on an independently created `w`. [3]

## Question 8 - Breaking and preserving the graph

`y = x * 3` is connected to `x` by autograd. Calling `z = y.detach()` returns a tensor disconnected from that history, with `z.requires_grad == False`. [4] Consequently, `w = z * 2` also has no gradient history, and `w.backward()` raises the same no-`grad_fn` error as in Question 6.

To keep the variable `z` while preserving the path back to `x`, remove the detachment. Either `z = y` or `z = y.clone()` works:

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.clone()  # Copies values while preserving the autograd connection.
w = z * 2
w.backward()
print("x.grad =", x.grad)
```

The chain rule gives

$$
\frac{dw}{dx}=
\frac{dw}{dz}\frac{dz}{dy}\frac{dy}{dx}
=2\cdot1\cdot3=6.
$$

Verified output:

```text
x.grad = tensor([6.])
```

Calling `z = y.detach().requires_grad_(True)` would instead create a new differentiable leaf. It would produce `z.grad = tensor([2.])`, but `x.grad` would remain `None`, because enabling gradients on a detached tensor does not reconnect its old history.

## Question 9 - Gradient accumulation

The first backward call computes

$$
\frac{d(2x)}{dx}=2,
$$

so it prints `tensor([2.])`. The second call computes $d(3x)/dx=3$ and **adds** it to the existing leaf gradient. Therefore it prints `tensor([5.])`, since $2+3=5$.

This is PyTorch's normal gradient accumulation behavior. It can be useful when deliberately accumulating gradients across minibatches. To obtain an independent gradient for the second expression, clear the stored gradient first: [5]

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
y1 = x * 2
y1.backward()
print("After first backward: x.grad =", x.grad)

x.grad = None  # Alternatively: x.grad.zero_()
y2 = x * 3
y2.backward()
print("After reset and second backward: x.grad =", x.grad)
```

Verified output:

```text
After first backward: x.grad = tensor([2.])
After reset and second backward: x.grad = tensor([3.])
```

In model training, normally call `optimizer.zero_grad(set_to_none=True)` before `loss.backward()` for each intended parameter update. These two example expressions have separate forward graphs, so `retain_graph=True` is not needed and would not clear accumulated gradients.

## References and execution evidence

1. Vaswani et al., *Attention Is All You Need*, Section 3.5 (sinusoidal positional encoding): https://arxiv.org/html/1706.03762v7#S3.SS5
2. Ho et al., *Denoising Diffusion Probabilistic Models*, Section 3.4 (simplified noise-prediction objective): https://arxiv.org/html/2006.11239v2#S3.SS4
3. PyTorch 2.14, `torch.tensor` API: https://docs.pytorch.org/docs/2.14/generated/torch.tensor.html
4. PyTorch 2.14, `Tensor.detach` API: https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.detach.html
5. PyTorch, *Automatic Differentiation with torch.autograd*, gradient accumulation: https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html#optional-reading-tensor-gradients-and-jacobian-products

The assignment PDF supplies the questions. The Week 8 source notebook, `Module_7_Practical_2_DiffusionMethods.ipynb` (zero-based cells 16, 23 and 26), and the existing `helper_lib/diffusion.py` were inspected for the course implementation notes. The theory code reproduces the numbers in Questions 2 and 6-9, verifies Question 4 with explicit stride-2 convolutions, and checks known noise MAE and MSE examples. It also verifies the submitted `app/diffusion.py` embedding, positive decreasing alpha-bar schedule, noising equation, exact-noise reconstruction, and finite U-Net output of shape `[2, 3, 32, 32]`. These structural checks use random weights and do not establish training or image quality.

All assertions in `tools/verify_assignment4_theory.py` passed. Detailed numerical values and expected exceptions are recorded in `models/theory_verification.json`.

Observed final sample limitation: Diffusion samples are blurry and only suggest coarse forms. Energy samples have substantial noise and checkerboard artifacts; CIFAR-10 objects are not reliably recognizable. The full 64-sample grids are included without filtering. These observations do not change the structural or API verification results and do not establish generative image quality.
