#!/usr/bin/env bash
# Populate the HF snapshots used by processor, server and router parity tests.
set -euo pipefail
fixtures="$(dirname "$0")/../fixtures/parity"
cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

verify_sha256() {
    local path="$1" expected="$2"
    if [[ -z "$expected" ]]; then
        echo "Missing pinned SHA-256 for $path" >&2
        return 1
    fi
    local actual
    actual="$(sha256_of "$path")"
    if [[ "$actual" != "$expected" ]]; then
        echo "SHA-256 mismatch for $path: expected $expected, got $actual" >&2
        return 1
    fi
}

curl_auth=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    curl_auth=(-H "Authorization: Bearer $HF_TOKEN")
fi

for fixture in "$fixtures"/*.json; do
    has_files=$(jq -r '((.tokenizer_files // []) | length) > 0' "$fixture")
    [[ "$has_files" == "true" ]] || continue
    model=$(jq -er .model "$fixture")
    revision=$(jq -er .revision "$fixture")
    if [[ "$model" == /* || "$model" == *..* || "$revision" == */* || "$revision" == *..* ]]; then
        echo "Refusing unsafe model/revision in $fixture: $model@$revision" >&2
        exit 1
    fi
    dir="$cache/models--${model//\//--}/snapshots/$revision"
    mkdir -p "$dir"
    while IFS= read -r file; do
        if [[ -z "$file" || "$file" == /* || "$file" == *..* ]]; then
            echo "Refusing unsafe tokenizer file path in $fixture: $file" >&2
            exit 1
        fi
        expected_sha=$(jq -r --arg f "$file" '.tokenizer_file_sha256[$f] // empty' "$fixture")
        target="$dir/$file"
        mkdir -p "$(dirname "$target")"
        if [[ -s "$target" ]]; then
            if verify_sha256 "$target" "$expected_sha"; then
                continue
            fi
            rm -f "$target"
        fi
        tmp="$(mktemp "$dir/.cache.XXXXXX")"
        if ! curl -fsSL --proto '=https' --connect-timeout 15 --max-time 120 --retry 3 \
            ${curl_auth[@]+"${curl_auth[@]}"} -o "$tmp" \
            "https://huggingface.co/$model/resolve/$revision/$file"; then
            rm -f "$tmp"
            exit 1
        fi
        if ! verify_sha256 "$tmp" "$expected_sha"; then
            rm -f "$tmp"
            exit 1
        fi
        mv -f "$tmp" "$target"
    done < <(jq -r '.tokenizer_files[]' "$fixture")
done
