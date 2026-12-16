#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
VENV_DIR="${1:-$REPO_ROOT/.venv-quantum-hpc}"
LOCKFILE="$SCRIPT_DIR/requirements.lock.txt"

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is not installed or not on PATH." >&2
    echo "Install it via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

echo "Creating Python 3.14 environment at: $VENV_DIR"
uv venv --clear --python 3.14 --prompt quantum-hpc "$VENV_DIR"

# PySCF 2.15.1 has prebuilt Linux wheels, but builds from sdist on macOS ARM64
# where its tarball omits libxcfun.patch. Disabling xcfun keeps libcint + libxc intact.
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    export CMAKE_CONFIGURE_ARGS="${CMAKE_CONFIGURE_ARGS:--DENABLE_XCFUN=OFF -DBUILD_XCFUN=OFF}"
fi

echo "Syncing locked dependencies from: $LOCKFILE"
uv pip sync --python "$VENV_DIR/bin/python" "$LOCKFILE"

echo "Registering Jupyter kernelspec 'quantum-hpc'..."
"$VENV_DIR/bin/python" -m ipykernel install --user \
    --name quantum-hpc \
    --display-name "quantum-hpc (Python 3.14)"

echo "Done. Activate with:"
echo "  source \"$VENV_DIR/bin/activate\""
