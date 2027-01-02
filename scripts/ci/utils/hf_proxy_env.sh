#!/bin/bash
# Optional Hugging Face caching proxy for the AMD CI container.
#
# hf_proxy_env bridge|host IMAGE
#   Fills the HF_PROXY_ENV array with `docker run -e` args. With HF_ENDPOINT unset or
#   the proxy unusable it holds only a runner-set HF_HUB_DISABLE_XET, so the container
#   downloads from huggingface.co exactly as before. Pass the job container's network
#   mode and image: the proxy is probed from a throwaway container started the same way,
#   so docker0 firewall rules and Docker-injected proxy settings are caught here.
#
# The check runs once, at container start. If the proxy goes away mid-job, downloads
# fail rather than fall back to huggingface.co.
#
# The proxy must answer GET /healthz with 200, forward Authorization upstream, and pass
# ETag, X-Linked-Etag, X-Linked-Size, X-Repo-Commit and Range through unchanged. HF_TOKEN
# is sent with every request, so plain http is only accepted for an address of this node
# (`hostname -I`, or NODE_IP, which Kubernetes runners should set from status.hostIP);
# any other host needs https.
#
# HF_HUB_DISABLE_XET defaults to 1 behind the proxy: hf_xet fetches blobs from the CAS
# host named in the response headers, so they would skip the proxy entirely.

# Prints "<scheme> <class> <host>" for an endpoint URL, class being loopback, local or
# remote; prints nothing for a malformed URL.
_hf_proxy_classify() {
  python3 - "$1" "$(hostname -I 2>/dev/null) ${NODE_IP:-}" <<'EOF'
import ipaddress, sys, urllib.parse

def ip(value):
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return None
    return getattr(addr, "ipv4_mapped", None) or addr

url, local = sys.argv[1], {str(a) for a in map(ip, sys.argv[2].split()) if a}
try:
    parts = urllib.parse.urlsplit(url)
    parts.port
except ValueError:
    sys.exit()
host = (parts.hostname or "").lower()
if parts.scheme not in ("http", "https") or not host:
    sys.exit()
addr = ip(host)
if host == "localhost" or host.endswith(".localhost") or (addr and (addr.is_loopback or addr.is_unspecified)):
    kind = "loopback"
elif addr and str(addr) in local:
    kind = "local"
else:
    kind = "remote"
print(parts.scheme, kind, host)
EOF
}

hf_proxy_env() {
  local network="${1:-bridge}" image="${2:?hf_proxy_env: image required}"
  HF_PROXY_ENV=()
  if [[ -n "${HF_HUB_DISABLE_XET:-}" ]]; then
    HF_PROXY_ENV+=(-e "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}")
  fi
  [[ -n "${HF_ENDPOINT:-}" ]] || return 0

  local endpoint="${HF_ENDPOINT}"
  while [[ "${endpoint}" == */ ]]; do
    endpoint="${endpoint%/}"
  done
  local scheme="" kind="" host=""
  read -r scheme kind host < <(_hf_proxy_classify "${endpoint}") || true
  if [[ -z "${kind}" ]]; then
    echo "::warning::HF_ENDPOINT '${HF_ENDPOINT}' is not an http:// or https:// URL; downloading from huggingface.co directly" >&2
    return 0
  fi
  if [[ "${kind}" == "loopback" && "${network}" != "host" ]]; then
    echo "::warning::HF_ENDPOINT '${HF_ENDPOINT}' is a loopback address, which the container cannot reach; downloading from huggingface.co directly" >&2
    return 0
  fi
  if [[ "${scheme}" == "http" && "${kind}" == "remote" ]]; then
    echo "::warning::HF_ENDPOINT '${HF_ENDPOINT}' is plain http to a host that is not this node, which would send HF_TOKEN in cleartext; use https or a node address; downloading from huggingface.co directly" >&2
    return 0
  fi

  local no_proxy_list="${host}${NO_PROXY:+,${NO_PROXY}}"
  local probe_env=(-e "NO_PROXY=${no_proxy_list}" -e "no_proxy=${no_proxy_list}")
  local attempt out rc=1
  for attempt in 1 2 3; do
    out=$(docker run --rm --network "${network}" "${probe_env[@]}" --entrypoint python3 "${image}" -c '
import sys, urllib.request
print(urllib.request.urlopen(sys.argv[1], timeout=5).status)
' "${endpoint}/healthz" 2>&1) && [[ "${out##*$'\n'}" == "200" ]] && rc=0 && break
    if (( attempt < 3 )); then
      sleep 2
    fi
  done
  if [[ "${rc}" -ne 0 ]]; then
    echo "::warning::HF proxy ${endpoint} is not reachable from a ${network}-network container (last result: ${out##*$'\n'}); downloading from huggingface.co directly" >&2
    return 0
  fi

  echo "Using HF proxy: ${endpoint}"
  HF_PROXY_ENV+=(-e "HF_ENDPOINT=${endpoint}" "${probe_env[@]}")
  if [[ -z "${HF_HUB_DISABLE_XET:-}" ]]; then
    HF_PROXY_ENV+=(-e "HF_HUB_DISABLE_XET=1")
  fi
}
