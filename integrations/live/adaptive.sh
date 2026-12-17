#!/bin/sh
set -eu
rustup run stable rustc --remap-path-prefix="$(rustup run stable rustc --print sysroot)=/rust" --remap-path-prefix="$HOME=/build" --cfg fast --edition=2021 --target wasm32-unknown-unknown --crate-type cdylib -O -C link-arg=--max-memory=3145728 -C link-arg=-zstack-size=131072 -C target-feature=+simd128 -C panic=abort -C strip=symbols -C overflow-checks=yes integrations/live/adaptive.rs -o docs/adaptive.wasm
