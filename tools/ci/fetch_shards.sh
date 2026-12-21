#!/bin/bash
# the tests' model shards: each first shard is its model's metadata and tokenizer (DeepSeek's 5.8 MB, Qwen's 10.9 MB),
# pinned to their commits and verified by SHA-256 directly here (both packs were deprecated in v0.34.3 while engine and
# kernel tests keep running against them). where the tests look by default:
#   ud-iq1_m-1      -> ~/Models/ds1017/UD-IQ1_M/      (tests' MODEL, OSMOS_TEST_SHARD)
#   qwen38-iq3xxs-1 -> ~/Models/qwen38/UD-IQ3_XXS/    (tests' QWEN, OSMOS_TEST_QWEN)
set -eu
fetch() {
  local name="$1" repo="$2" rev="$3" path="$4" sha="$5" dir="$6"
  local dst="$dir/$(basename "$path")"
  mkdir -p "$dir"
  if [ -f "$dst" ] && echo "$sha  $dst" | sha256sum -c --status; then
    echo "$name: there already"
    return
  fi
  curl -fsSL -o "$dst" "https://huggingface.co/$repo/resolve/$rev/$path"
  echo "$sha  $dst" | sha256sum -c
}
fetch ud-iq1_m-1 \
  "unsloth/DeepSeek-V4.1-Flash-1017-GGUF" \
  "2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba" \
  "UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf" \
  "5197c309479c7be06e3612dc696d7f18e13e5942cfe52e70c3c586b7e585a5ac" \
  "$HOME/Models/ds1017/UD-IQ1_M"
fetch qwen38-iq3xxs-1 \
  "unsloth/Qwen3.8-Flash-Next-GGUF" \
  "d96201194f103c906994f283f504209dc8d2a10c" \
  "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf" \
  "9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915" \
  "$HOME/Models/qwen38/UD-IQ3_XXS"
