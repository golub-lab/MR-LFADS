#!/usr/bin/env bash
set -euo pipefail

# Optional: point torch.compile at gcc/g++ inside a conda env on Linux.
# Skipped outside conda or on other platforms (e.g. macOS, which uses clang).
if [[ -n "${CONDA_PREFIX:-}" && "$(uname -s)" == "Linux" ]]; then
    ACTIVATE_DIR="$CONDA_PREFIX/etc/conda/activate.d"
    DEACTIVATE_DIR="$CONDA_PREFIX/etc/conda/deactivate.d"
    mkdir -p "$ACTIVATE_DIR" "$DEACTIVATE_DIR"

    cat > "$ACTIVATE_DIR/compiler_vars.sh" <<'EOS'
#!/usr/bin/env bash
export CC=gcc
export CXX=g++
EOS

    cat > "$DEACTIVATE_DIR/compiler_vars.sh" <<'EOS'
#!/usr/bin/env bash
unset CC
unset CXX
EOS

    chmod +x "$ACTIVATE_DIR/compiler_vars.sh" "$DEACTIVATE_DIR/compiler_vars.sh"
else
    echo "Skipping compiler setup (needs an active conda env on Linux)."
fi

python -m pip install -r requirements.txt
python -m pip install -e ".[hpsearch,notebooks]"
