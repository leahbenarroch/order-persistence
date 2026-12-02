#!/usr/bin/env bash
# Run exactly the checks that GitHub Actions runs (.github/workflows/tests.yml calls this script).
#
# For each Python version: create a fresh virtual environment, install only what the
# requirements files declare, and run the full test suite. A clean environment catches
# dependencies that work locally but are missing from requirements*.txt.
#
# Usage:  scripts/ci.sh              # all supported versions
#         scripts/ci.sh 3.12         # one version
set -euo pipefail
cd "$(dirname "$0")/.."

# Use uv's own Python builds only (downloaded on first use): identical on macOS and in CI,
# and independent of whatever system Pythons happen to be installed.
export UV_PYTHON_PREFERENCE=only-managed
export UV_PYTHON_DOWNLOADS=automatic

VERSIONS=("$@")
if [ ${#VERSIONS[@]} -eq 0 ]; then
  VERSIONS=(3.9 3.12)
fi

for v in "${VERSIONS[@]}"; do
  env_dir=".ci/py${v}"
  echo "==> Python ${v}: fresh environment in ${env_dir}"
  uv venv --quiet --clear --python "${v}" "${env_dir}"
  uv pip install --quiet --python "${env_dir}/bin/python" -r requirements.txt -r requirements-dev.txt
  "${env_dir}/bin/python" --version
  "${env_dir}/bin/python" -m pytest -q
done
echo "==> All checks passed on Python ${VERSIONS[*]}"
