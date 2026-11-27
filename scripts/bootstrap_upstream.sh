#!/bin/bash
# Run from the project root. Never reset or modify an existing upstream checkout.
set -euo pipefail
quarot_revision=5008669b08c1f11f9b64d52d16fddd47ca754c5a
if [[ ! -d upstream/QuaRot ]]; then
    mkdir -p upstream
    git clone --no-checkout https://github.com/spcl/QuaRot.git upstream/QuaRot
    git -C upstream/QuaRot checkout --detach "$quarot_revision"
fi
actual_revision="$(git -C upstream/QuaRot rev-parse HEAD)"
if [[ "$actual_revision" != "$quarot_revision" ]]; then
    echo "Existing upstream checkout has a different revision; refusing to change it." >&2
    exit 1
fi
git -C upstream/QuaRot diff --exit-code HEAD --
git -C upstream/QuaRot submodule update --init third-party/fast-hadamard-transform
git -C upstream/QuaRot submodule status third-party/fast-hadamard-transform
