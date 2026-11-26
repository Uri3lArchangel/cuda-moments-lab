#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
"${CXX:-c++}" -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
  cpu_check.cpp -o "$tmp/cpu_check"
"$tmp/cpu_check"
