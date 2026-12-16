#!/bin/zsh
set -eu
cd ${0:A:h}
if ! xcrun metal --version >/dev/null 2>&1; then
  bins=(/var/run/com.apple.security.cryptexd/mnt/*Metal*/Metal.xctoolchain/usr/bin(N))
  (( ${#bins} == 1 )) || { echo "Set METAL_BIN to installed toolchain and run build.sh"; exit 1; }
  export METAL_BIN=$bins[1]
  export SDKROOT=$(xcrun --sdk macosx --show-sdk-path) MACOSX_DEPLOYMENT_TARGET=27.2
fi
exec ./build.sh
