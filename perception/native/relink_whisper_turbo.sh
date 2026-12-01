#!/bin/sh
# Replace the worker while retaining the installed WSLR-enabled CUDA runtime.
set -eu

native_dir=$(CDPATH="" cd -- "$(dirname -- "$0")" && pwd)
headers="$native_dir/vendor/whisper-v1.8.3"
install_root=${1:-/opt/whisper-turbo}
worker="$install_root/bin/whisper_turbo_worker"
temporary="$worker.new"
trap 'rm -f "$temporary"' EXIT

"${CXX:-c++}" -O3 -std=c++17 -I"$headers" "$native_dir/whisper_turbo_worker.cc" \
    -L"$install_root/lib" -lwhisper -Wl,--allow-shlib-undefined \
    -Wl,-rpath,'$ORIGIN/../lib' -o "$temporary"
mv -f "$temporary" "$worker"
