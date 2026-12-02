#!/usr/bin/env bash
# Install a git pre-push hook that runs the same checks as CI and blocks the push if they fail.
set -euo pipefail
cd "$(dirname "$0")/.."
cat > .git/hooks/pre-push <<'HOOK'
#!/usr/bin/env bash
# Installed by scripts/install-hooks.sh: run the CI checks before every push.
echo "pre-push: running scripts/ci.sh (same checks as GitHub Actions)..."
if ! scripts/ci.sh; then
  echo "pre-push: checks FAILED, push aborted." >&2
  exit 1
fi
HOOK
chmod +x .git/hooks/pre-push
echo "Installed .git/hooks/pre-push"
