#!/usr/bin/env sh
# Install the repository's local Git hooks. Run once after cloning.
set -eu
root=$(git rev-parse --show-toplevel)
chmod +x "$root/.githooks/pre-commit"
git -C "$root" config --local core.hooksPath .githooks
echo "core.hooksPath=.githooks configured in $root"
