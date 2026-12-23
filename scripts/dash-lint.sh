#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The dash linter of ground rule 0.3. This is the entry point; the rules live
# in dash_lint.py next to it, because the verbatim exemption needs a state
# machine and a brace matcher, and writing those in shell would make the one
# thing that has to be exactly right the hardest thing in the repository to
# read. Ported from v2 at e1a94d3 (docs/adr/0017).
#
#   bash scripts/dash-lint.sh              lint every tracked file
#   bash scripts/dash-lint.sh --self-test  check the linter against its fixture
#   bash scripts/dash-lint.sh FILE...      lint the named files
#
# Exits nonzero on any violation, which is what pre-commit and CI read. Runs
# under Git Bash on Windows as well as bash on Linux.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"

# Prefer the project venv when it is there, so the linter runs on the same
# interpreter as everything else, but do not require it: this script has no
# third party dependencies and CI may call it before any venv exists. The venv
# layout differs between Windows (Scripts/python.exe) and Linux (bin/python).
#
# Each fallback is test run rather than merely found, because on Windows
# `python3` on PATH is often the Microsoft Store stub, which exists, prints an
# advertisement and exits nonzero.
python=""
for candidate in "$root/.venv/Scripts/python.exe" "$root/.venv/bin/python"; do
  if [ -x "$candidate" ]; then
    python="$candidate"
    break
  fi
done
if [ -z "$python" ]; then
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 \
        && "$candidate" -c "import sys" >/dev/null 2>&1; then
      python="$candidate"
      break
    fi
  done
fi
if [ -z "$python" ]; then
  echo "dash-lint: no working python3 or python on PATH" >&2
  exit 127
fi

exec "$python" "$here/dash_lint.py" "$@"
