#!/usr/bin/env bash
# Usage : ./validate.sh [bits]   (par défaut 8)
# Rapports et modèles intermédiaires : build/mnist_int<bits>/
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BITS="${1:-8}"
IMAGE="nn2fpga-container-image"
NAME="mnist_int$BITS"
BUILD="$ROOT/build/$NAME"
CONFIG="/workspace/build/$NAME/config.toml"
"$ROOT/.venv/bin/python" "$ROOT/src/export_onnx.py" --bits "$BITS"

# Le .toml est écrit pour l'INT8 : on l'adapte au nombre de bits demandé.
mkdir -p "$BUILD"
sed "s/mnist_int8/$NAME/g" "$ROOT/config/mnist_zcu102_check.toml" > "$BUILD/config.toml"
echo "Rapports : $BUILD"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Construction de l'image $IMAGE..."
    docker build --file "$ROOT/NN2FPGA/docker/Dockerfile" \
        --build-arg NN2FPGA_ROOT_DIR=/workspace/NN2FPGA \
        -t "$IMAGE" "$ROOT/NN2FPGA"
fi

docker run --rm \
    --entrypoint "" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e XILINX_VERSION=2024.2 \
    -e NN2FPGA_ROOT_DIR=/workspace/NN2FPGA \
    -v "$ROOT:/workspace" \
    -w /workspace/NN2FPGA \
    "$IMAGE" \
    python3 -m nn2fpga.compiler.cli --config "$CONFIG"
