#!/bin/sh
set -eu
rustup run stable rustc --remap-path-prefix="$(rustup run stable rustc --print sysroot)=/rust" --remap-path-prefix="$HOME=/build" --edition=2021 --target wasm32-unknown-unknown --crate-type cdylib -O -C target-feature=+simd128 -C panic=abort -C strip=symbols -C overflow-checks=yes integrations/live/lib.rs -o docs/expert-pair.wasm
