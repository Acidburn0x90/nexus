#!/usr/bin/env bash
# Fast deterministic verification for a Nexus workspace.
# Usage: verify_quick.sh [target-dir] [quick|full]
set -euo pipefail

target="${1:-.}"
mode="${2:-quick}"

if [[ ! -d "$target" ]]; then
  echo "verify_quick: not a directory: $target" >&2
  exit 2
fi

cd "$target"

shopt -s nullglob globstar
py_files=(**/*.py)
shopt -u nullglob globstar

# 1. Compile every Python source outside caches and virtualenvs.
filtered=()
for f in "${py_files[@]:-}"; do
  [[ -z "$f" ]] && continue
  [[ "$f" == .git/* || "$f" == */.git/* ]] && continue
  [[ "$f" == *__pycache__* ]] && continue
  [[ "$f" == .venv/* || "$f" == */.venv/* ]] && continue
  filtered+=("$f")
done

if (( ${#filtered[@]} )); then
  python3 -m py_compile "${filtered[@]}"
  echo "verify_quick: py_compile ok (${#filtered[@]} files)"
fi

# 2. Every harness JSON document must parse.
if [[ -d config/harness ]]; then
  while IFS= read -r -d '' doc; do
    python3 -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$doc"
  done < <(find config/harness -name '*.json' -print0)
  echo "verify_quick: json ok"
fi

# 3. Tests: the harness tree suite by default, the whole suite with `full`.
if [[ "$mode" == "full" || "$mode" == "--full" ]]; then
  python3 -m pytest -q
elif [[ -f tests/test_harness_tree.py ]]; then
  python3 -m pytest -q tests/test_harness_tree.py
fi

echo "verify_quick: PASS"
