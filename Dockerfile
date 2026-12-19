FROM python:3.14-slim-trixie
# cu130 (NVIDIA), rocm7.14 (AMD) or cpu
ARG TORCH_BUILD=cu130

# PyTorch compiles small helpers on the GPU and needs a C compiler for that.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch torchvision \
      --index-url https://download.pytorch.org/whl/${TORCH_BUILD}
COPY . /app
RUN pip install --no-cache-dir /app

# Everything heretic reads and writes is in /data: config.toml, checkpoints,
# downloaded models and saved models.
ENV HF_HOME=/data/huggingface HOME=/tmp USER=heretic PYTHONUNBUFFERED=1
WORKDIR /data
ENTRYPOINT ["heretic"]
