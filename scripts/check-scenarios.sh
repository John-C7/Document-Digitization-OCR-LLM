#!/usr/bin/env bash
# Every automated scenario must be named by a test. Every specs/*/spec.md is checked. A backend scenario needs a
# pytest test_SC_NNN_NN_...; a scenario whose heading says "(studio, `lib/…`)" is a pure client function
# and needs a vitest file in client/src that names the id (const SCENARIO = 'SC-NNN-NN').
# Scenarios marked "(manual)", and specs 006 and 007, are checked by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
missing=0
for line in $(grep -h '^### SC-[0-9][0-9][0-9]-[0-9][0-9]' specs/*/spec.md | grep -v '^### SC-00[67]-' | grep -v '(manual)' | tr ' ' '~'); do
  id=$(echo "$line" | awk -F'~' '{print $2}')
  if echo "$line" | grep -q '(studio,'; then
    grep -rqs --include='*.test.ts' "$id" client/src || { echo "missing vitest for $id"; missing=$((missing + 1)); }
  else
    t="test_${id//-/_}"
    grep -rqE "def ${t}(_|\b)" backend/tests || { echo "missing test for $id"; missing=$((missing + 1)); }
  fi
done
[ "$missing" -eq 0 ] && echo "✓ every automated scenario has a test" || { echo "$missing scenario(s) without tests"; exit 1; }
