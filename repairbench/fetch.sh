#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p model
rev=c1899de289a04d12100db370d81485cdf75e47ca
for f in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors; do
 if ! [ -s model/$f ]; then
 curl -fsSL --http1.1 -C - --retry 5 --retry-all-errors --speed-time 40 --speed-limit 50000 "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$rev/$f" -o model/$f.tmp
 mv model/$f.tmp model/$f
 fi
done
echo "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  model/model.safetensors" | sha256sum -c -
sha256sum model/* > runs/model.sha256
