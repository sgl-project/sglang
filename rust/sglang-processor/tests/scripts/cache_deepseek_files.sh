#!/usr/bin/env bash
# Cache the files of the DeepSeek checkpoints the openai_parity fixtures pin, as
# a pinned commit's snapshot in the HF cache, where `resolve_model_file` finds
# them: the tokenizer the DeepSeek tests decode with, and the config that
# selects the checkpoint's renderer.
set -euo pipefail

fixtures="$(dirname "$0")/../fixtures/openai_parity"
cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

curl_auth=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    curl_auth=(-H "Authorization: Bearer $HF_TOKEN")
fi

for fixture in "$fixtures"/deepseek-*.json; do
    model=$(jq -er .model "$fixture")
    revision=$(jq -er .revision "$fixture")
    if [[ "$model" == /* || "$model" == *..* || "$revision" == */* || "$revision" == *..* ]]; then
        echo "Refusing unsafe model/revision in $fixture: $model@$revision" >&2
        exit 1
    fi
    dir="$cache/models--${model//\//--}/snapshots/$revision"
    mkdir -p "$dir"
    for file in tokenizer.json config.json; do
        target="$dir/$file"
        [[ -s "$target" ]] && continue
        tmp="$(mktemp "$dir/.cache.XXXXXX")"
        if ! curl -fsSL --proto '=https' --connect-timeout 15 --max-time 120 --retry 3 \
            ${curl_auth[@]+"${curl_auth[@]}"} -o "$tmp" \
            "https://huggingface.co/$model/resolve/$revision/$file"; then
            rm -f "$tmp"
            exit 1
        fi
        mv -f "$tmp" "$target"
    done
done
