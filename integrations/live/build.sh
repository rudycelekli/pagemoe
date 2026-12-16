#!/bin/sh
set -eu
rustup run stable rustc --edition=2021 --target wasm32-unknown-unknown --crate-type cdylib -O -C panic=abort -C strip=symbols -C overflow-checks=yes integrations/live/lib.rs -o docs/expert-live.wasm
