#!/bin/sh
# Usage: sh integrations/llama/build.sh NEW_DIRECTORY
set -eu
root=${1:?provide a new build directory}
mkdir "$root"
src="$root/src"
mkdir "$src"
curl --retry 3 -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/88405c1afe4557e6e90e078650d94d61a3a568aa -o "$root/source.tgz"
printf '%s  %s\n' 6d0d668d61d3fd223a78890ed6685cd412f3c118df8092ec5f45b9fea9c11759 "$root/source.tgz" | shasum -a 256 -c -
tar -xzf "$root/source.tgz" --strip-components=1 -C "$src"
if [ "${2:-}" != "--pair" ]; then
  python3 "$(dirname "$0")/install.py" "$src"
fi
if [ "${2:-}" = "--pair" ]; then
  link=-DBUILD_SHARED_LIBS=OFF
else
  link=
fi
isa=
if [ "${3:-}" = "--avx2" ]; then
  isa="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
fi
cmake -S "$src" -B "$src/out" -G Ninja $isa $link -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$src/out" -j 4 --target llama-server
if [ "${2:-}" = "--pair" ]; then
  cp "$src/out/bin/llama-server" "$root/upstream"
  python3 "$(dirname "$0")/install.py" "$src"
  cmake --build "$src/out" -j 4 --target llama-server
  cp "$src/out/bin/llama-server" "$root/metered"
  if cmp -s "$root/upstream" "$root/metered"; then exit 1; fi
  (cd "$root" && shasum -a 256 upstream metered)
fi
