#!/bin/sh
set -eu
case "${1-default}" in
  default) set -- -o docs/codec.wasm ;;
  half) set -- --cfg half_scale -o "${2:?supply an output file for the control}" ;;
  *) exit 2 ;;
esac
rustup run stable rustc --remap-path-prefix="$(rustup run stable rustc --print sysroot)=/rust" --remap-path-prefix="$HOME=/build" --edition=2021 --target wasm32-unknown-unknown --crate-type cdylib -O -C panic=abort -C strip=symbols -C overflow-checks=yes integrations/codec/lib.rs "$@"
