#!/bin/sh
# Reproduce the vendored Boost header subset. SHAS.txt records each component's
# full commit ID and the SHA-256 of its codeload archive, verified 2026-10-25.
set -eu
cd "$(dirname "$0")"
temp_dir=$(mktemp -d)
trap 'rm -rf "$temp_dir"' 0
trap 'exit 1' HUP INT TERM
mkdir -p "$temp_dir/include/boost"
while read -r component commit checksum; do
  archive="$temp_dir/$component.tar.gz"
  curl --fail --show-error --location \
    "https://codeload.github.com/boostorg/$component/tar.gz/$commit" \
    --output "$archive"
  printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status
  tar -xzf "$archive" -C "$temp_dir/include/boost" --strip-components=3 \
    "$component-$commit/include/boost"
done < SHAS.txt
mkdir -p include
cp -R "$temp_dir/include/." include/
