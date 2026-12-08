#!/bin/bash
# Optional Hugging Face caching proxy for the AMD CI container.
#
# hf_proxy_env bridge|host
#   Fills the HF_PROXY_ENV array with `docker run -e` args. With HF_ENDPOINT unset or
#   the proxy unusable it holds only a runner-set HF_HUB_DISABLE_XET, so the container
#   downloads from huggingface.co exactly as before. Pass the container's network mode:
#   a loopback endpoint is unreachable from a bridge-networked container.
#
# The proxy must answer GET /healthz with 200, forward Authorization upstream, and pass
# ETag, X-Linked-Etag, X-Linked-Size, X-Repo-Commit and Range through unchanged. It
# should run on the node itself, since HF_TOKEN is sent to it in every request.
#
# HF_HUB_DISABLE_XET defaults to 1 behind the proxy: hf_xet fetches blobs from the CAS
# host named in the response headers, so they would skip the proxy entirely.

hf_proxy_env() {
  local network="${1:-bridge}"
  HF_PROXY_ENV=()
  if [[ -n "${HF_HUB_DISABLE_XET:-}" ]]; then
    HF_PROXY_ENV+=(-e "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}")
  fi
  [[ -n "${HF_ENDPOINT:-}" ]] || return 0

  local endpoint="${HF_ENDPOINT}"
  while [[ "${endpoint}" == */ ]]; do
    endpoint="${endpoint%/}"
  done
  if [[ ! "${endpoint}" =~ ^https?://[^/]+ ]]; then
    echo "::warning::HF_ENDPOINT '${HF_ENDPOINT}' has no http:// or https:// scheme; downloading from huggingface.co directly" >&2
    return 0
  fi
  if [[ "${network}" != "host" && "${endpoint}" =~ ^https?://(localhost|127\.|\[::1\]) ]]; then
    echo "::warning::HF_ENDPOINT '${HF_ENDPOINT}' is a loopback address, which the container cannot reach; downloading from huggingface.co directly" >&2
    return 0
  fi

  local code rc=0
  code=$(curl -sS -L --noproxy '*' --max-time 5 \
    --retry 3 --retry-delay 2 --retry-connrefused --retry-all-errors \
    -o /dev/null -w '%{http_code}' "${endpoint}/healthz") || rc=$?
  if [[ "${rc}" -ne 0 || "${code}" != "200" ]]; then
    echo "::warning::HF proxy ${endpoint} is not healthy (curl rc=${rc}, http=${code:-none}); downloading from huggingface.co directly" >&2
    return 0
  fi

  echo "Using HF proxy: ${endpoint}"
  HF_PROXY_ENV+=(-e "HF_ENDPOINT=${endpoint}")
  if [[ -z "${HF_HUB_DISABLE_XET:-}" ]]; then
    HF_PROXY_ENV+=(-e "HF_HUB_DISABLE_XET=1")
  fi
}
