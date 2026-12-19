# Running Heretic with Docker

With Docker, you don't have to set up Python or find the right PyTorch build
for your hardware. You need [Docker](https://docs.docker.com/engine/install/) with
Docker Compose, and a copy of this repository:

```sh
git clone https://github.com/Vinay-Umrethe/heretic.git
cd heretic
```

Then choose the service for your hardware:

| Service | For | Image size |
|---|---|---|
| [`nvidia`](#nvidia-gpus-cuda) | NVIDIA GPUs (CUDA) | 7 GB |
| [`amd`](#amd-gpus-rocm) | AMD GPUs (ROCm) | 20 GB |
| [`cpu`](#cpu) | Systems without a GPU | 2.4 GB |
| [`test`](#running-the-tests) | Running the test suite | |

The image is built when you use a service for the first time, which can take several
minutes. Everything after the name of the service is passed on to Heretic. If you use
other options, put the name of the model at the end, or write `--model` before it.


## NVIDIA GPUs (CUDA)

The host needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```sh
# Process a model
docker compose run --rm nvidia Qwen/Qwen3-4B-Instruct-2507

# Load the model in 4-bit, if it doesn't fit into the GPU's memory otherwise
docker compose run --rm nvidia --quantization bnb_4bit Qwen/Qwen3-4B-Instruct-2507

# Use only the second GPU
docker compose run --rm -e CUDA_VISIBLE_DEVICES=1 nvidia Qwen/Qwen3-4B-Instruct-2507
```

This was tested on RTX 3090 GPUs. The image should also build on ARM64 machines
like the DGX Spark, but that has not been tested yet.

If Heretic says "No GPU or other accelerator detected", check that Docker can use
your GPU at all. If this fails, the Container Toolkit is missing or not set up:

```sh
docker run --rm --gpus all ubuntu nvidia-smi
```


## AMD GPUs (ROCm)

The host needs the `amdgpu` driver, which is part of the Linux kernel, and a GPU that
ROCm supports. ROCm itself doesn't have to be installed, because it is in the image.

The container needs the IDs of the groups that may use the GPU, which depend on your
system. Set them once per terminal, or put them into a file named `.env`
(see [Settings](#settings)):

```sh
export VIDEO_GID=$(getent group video | cut -d: -f3)
export RENDER_GID=$(getent group render | cut -d: -f3)
```

```sh
# Process a model
docker compose run --rm amd Qwen/Qwen3-4B-Instruct-2507

# Load the model in 4-bit, if it doesn't fit into the GPU's memory otherwise
docker compose run --rm amd --quantization bnb_4bit Qwen/Qwen3-4B-Instruct-2507

# Use only the second GPU
docker compose run --rm -e HIP_VISIBLE_DEVICES=1 amd Qwen/Qwen3-4B-Instruct-2507
```

> [!NOTE]
>
> This image has not been tested on a real AMD GPU yet. Reports are welcome!

If Heretic says "No GPU or other accelerator detected", check that the devices exist
on the host, and that the group IDs are right:

```sh
ls -l /dev/kfd /dev/dri
```


## CPU

This works without a GPU, but it is very slow. It is mostly useful for trying
Heretic with a small model and a few trials:

```sh
docker compose run --rm cpu --n-trials 10 --n-startup-trials 5 Qwen/Qwen3-0.6B
```


## Running the tests

The `test` service runs the tests of your checkout, including your changes. Unlike the
other services, it uses the exact package versions from `uv.lock`, like CI does. It
doesn't use a GPU.

```sh
# Unit tests
docker compose run --rm test

# Reproducibility tests
docker compose run --rm test uv run tests/run_tests.py

# Unit tests with another version of Python
PYTHON=3.11 docker compose run --rm test
```

See the [test guide](/tests/README.md) for details.


## Where your files are

Heretic runs in the `data` folder of the repository. Everything it reads or writes
is there, and Git ignores all of it:

| In `data/` | Contents |
|---|---|
| `config.toml` | Your configuration, if you have one |
| `checkpoints/` | The progress of your runs |
| `huggingface/` | Downloaded models and datasets |

If you save a model as `my-model`, you find it in `data/my-model`. A model that is
already on your computer has to be in `data` as well. For `data/my-model`, the name to
pass to Heretic is `my-model`.

To use one of the included configuration files, copy it there:

```sh
cp config.noslop.toml data/config.toml
```

To use another folder instead of `data`, create it first, then set `DATA_DIR`:

```sh
mkdir -p /mnt/big-disk/heretic
export DATA_DIR=/mnt/big-disk/heretic
```

If you have already downloaded models with Hugging Face tools, you can use them
without downloading them again:

```sh
docker compose run --rm -v ~/.cache/huggingface:/data/huggingface nvidia Qwen/Qwen3-4B-Instruct-2507
```


## Settings

These environment variables are used by `compose.yaml`. You can also put them
into a file named `.env` next to it, which Git ignores.

| Variable | Meaning |
|---|---|
| `HF_TOKEN` | Your Hugging Face access token, for gated models and uploads |
| `DATA_DIR` | The folder to use instead of `data` |
| `UID_GID` | The owner of the files that Heretic creates. The default is `1000:1000`. If `id -u` shows another number, set it with `export UID_GID=$(id -u):$(id -g)` |
| `VIDEO_GID`, `RENDER_GID` | Only for `amd`, [see above](#amd-gpus-rocm) |
| `PYTHON` | Only for `test`: the version of Python. The default is `3.14` |


## Updating

The image isn't updated by itself. To get the latest version of Heretic
and of the packages it uses:

```sh
git pull
docker compose build --pull --no-cache nvidia   # or amd, cpu
```

The versions of CUDA and ROCm are set in `compose.yaml`. The comments there explain
what to check before changing them.


## Troubleshooting

If you get "Permission denied" errors for files in `/data`, set `UID_GID` as described
in [Settings](#settings). If Docker created the folder itself, it belongs to `root`,
and you have to change its owner.
