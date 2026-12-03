#!/bin/sh
# One-time setup for each clone: enable the repo's git hooks.
set -e
cd "$(git rev-parse --show-toplevel)"
chmod +x .githooks/*
git config core.hooksPath .githooks
git config pull.rebase true
echo "Git hooks enabled (.githooks). Commits/pushes to main are now blocked locally."
