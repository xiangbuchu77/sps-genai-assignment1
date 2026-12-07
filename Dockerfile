FROM python:3.12-slim-bookworm AS gpt2-base
COPY assignment5/fetch_base.py /tmp/fetch_base.py
RUN python /tmp/fetch_base.py /opt/gpt2

FROM python:3.12-slim-bookworm AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /usr/local/bin/uv

WORKDIR /code
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/code/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache

FROM dependencies AS runtime
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
COPY app ./app
COPY models/cifar10_cnn.pt ./models/cifar10_cnn.pt
COPY models/mnist_gan.pt ./models/mnist_gan.pt
COPY models/cifar10_diffusion.pt ./models/cifar10_diffusion.pt
COPY models/cifar10_energy.pt ./models/cifar10_energy.pt
COPY --from=gpt2-base /opt/gpt2 /opt/gpt2
ENV GPT2_BASE_DIR=/opt/gpt2 HF_HUB_OFFLINE=1
COPY assignment5 ./assignment5
EXPOSE 80
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:80/', timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
