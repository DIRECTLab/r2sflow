#!/usr/bin/env bash
# Builds the `r2sflow` conda env on the Go2's Jetson (Orin Nano, JetPack 6.2, CUDA 12.6),
# for running tools/real2sim_node.py on the robot. Needs miniforge in ~/miniforge3.
#
#     bash scripts/setup_go2_env.sh            # from the repo root
#
# Re-running is safe: an existing env is reused, and the natten build resumes from
# its cmake directory. The natten build takes about an hour on the Orin Nano.
#
# Choices that differ from setup_conda_env.sh, and why:
# - Python 3.10, matching ROS 2 Humble, so `source /opt/ros/humble/setup.bash`
#   on top of this env gives rclpy and torch in one interpreter.
# - torch comes from the Jetson AI Lab index. PyPI's aarch64 wheels have no CUDA.
# - PYTHONNOUSERSITE=1 on the env. ~/.local already has a system torch and other
#   packages, and without it pip treats them as installed and skips the env's own.
# - numpy<2: scipy 1.11 and ROS Humble's compiled modules are built against numpy 1.
# - natten has no aarch64 wheel, so it is built from source for sm_87 only.
#   Two compile workers keep the build inside the Orin's 8 GB.
set -euo pipefail

ENV_NAME=${ENV_NAME:-r2sflow}
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniforge3}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
JETSON_INDEX=${JETSON_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}
NATTEN_VERSION=${NATTEN_VERSION:-0.21.7}
BUILD_ROOT=${BUILD_ROOT:-$HOME/build}
NATTEN_N_WORKERS=${NATTEN_N_WORKERS:-2}

# `conda activate` only works in a shell where conda's hook is loaded
source "$CONDA_ROOT/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" python=3.10 pip
fi
conda env config vars set -n "$ENV_NAME" PYTHONNOUSERSITE=1 >/dev/null
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1  # `env config vars` only applies from the next activation

pip install torch==2.11.0 torchvision==0.26.0 --index-url "$JETSON_INDEX"
pip install "numpy<2" einops==0.6.1 ema-pytorch==0.7.7 torchdiffeq==0.2.4 simple-parsing==0.1.5 \
    accelerate==0.31.0 scipy==1.11.1 kornia==0.7.0 timm==1.0.27 rosbags==0.11.11 \
    pydantic==2.6.3 rich==13.5.1 tqdm easydict matplotlib pyyaml lark charset-normalizer cmake ninja
# Not installed: datasets, numba, torchsparse and torchcfm. Only the dataset loaders,
# metrics and training import them, and the robot only runs inference.

python - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch has no CUDA: check that it came from the Jetson index"
assert "envs" in torch.__file__, f"torch resolved outside the env: {torch.__file__}"
print("torch", torch.__version__, "on", torch.cuda.get_device_name(0))
EOF

if ! python -c "import natten, sys; sys.exit(0 if natten.HAS_LIBNATTEN else 1)" 2>/dev/null; then
    mkdir -p "$BUILD_ROOT"
    src="$BUILD_ROOT/natten-$NATTEN_VERSION"
    if [ ! -d "$src" ]; then
        pip download --no-deps --no-binary :all: -d "$BUILD_ROOT" "natten==$NATTEN_VERSION"
        tar xzf "$BUILD_ROOT/natten-$NATTEN_VERSION.tar.gz" -C "$BUILD_ROOT"
    fi
    export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
    export NATTEN_CUDA_ARCH=8.7 NATTEN_N_WORKERS NATTEN_BUILD_DIR="$BUILD_ROOT/natten_cmake"
    mkdir -p "$NATTEN_BUILD_DIR"
    (cd "$src" && pip install -v --no-build-isolation .)
fi

# natten silently falls back to a slow, memory-hungry path if its kernels don't
# match the installed torch; this should print True
python -c "import natten; print('natten kernels loaded:', natten.HAS_LIBNATTEN)"
