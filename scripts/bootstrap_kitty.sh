#!/bin/bash
# Run from the project root. Clones the authors' Kitty code at the pinned revision.
# Never resets or modifies an existing checkout. Only src/kitty_sim (pure PyTorch)
# is used; nothing is installed and no kernels are built.
set -euo pipefail
kitty_revision=dfd2c07b407d6b407179359207c612ab631f3ed1
if [[ ! -d upstream-kitty/Kitty ]]; then
    mkdir -p upstream-kitty
    git clone --no-checkout https://github.com/Summer-Summer/Kitty.git upstream-kitty/Kitty
    git -C upstream-kitty/Kitty checkout --detach "$kitty_revision"
fi
actual_revision="$(git -C upstream-kitty/Kitty rev-parse HEAD)"
if [[ "$actual_revision" != "$kitty_revision" ]]; then
    echo "Existing Kitty checkout has a different revision; refusing to change it." >&2
    exit 1
fi
git -C upstream-kitty/Kitty diff --exit-code HEAD --
sha256sum upstream-kitty/Kitty/src/kitty_sim/utils_quant.py upstream-kitty/Kitty/src/kitty_sim/kitty_simulate.py
