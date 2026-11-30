# syntax=docker/dockerfile:1
# Kimi-K3.1-Pro GB300 AgentX reproduction image: seq1603-c104 (measured run seq1603).
# How to build: docker/k31pro-agentx.README.md. Python only; nothing is compiled.
#
# Base image digest pin: lmsysorg/sglang:nightly-dev-20261122-e96e9675, OCI index
# sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6
# (linux/arm64 manifest sha256:e5f39e93375cda37592c093fff705dc689b55845578aab4a1664f02b79d97c97).
# It ships SGLang e96e96757018 at /sgl-workspace/sglang and sgl-nvidia-mega
# e9e01fe05670 at /sgl-workspace/sgl-nvidia-mega, both editable installs.
ARG BASE_IMAGE=lmsysorg/sglang:nightly-dev-20261122-e96e9675@sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6
FROM ${BASE_IMAGE}

ARG K31PRO_RUN=seq1603-c104
ARG SGLANG_REPO=https://github.com/nvpohanh/sglang.git
ARG SGLANG_BRANCH=k31pro-agentx/seq1603-c104
# The code commit: this branch's de-vendored commit (the parent of the commit that added this file).
ARG SGLANG_COMMIT=393b94ed88d73fb9e09795a874301af06046bfa7
ARG MEGA_REPO=https://github.com/nvpohanh/sgl-nvidia-mega.git
ARG MEGA_BRANCH=k31pro-agentx/seq1603-c104
ARG MEGA_COMMIT=5566d64a219808d24532b41fc39318ce5056aa48
# ai-dynamo's dynamo/sglang/register.py as installed in the base image (= ai-dynamo/dynamo 17d644fe)
# and after the late-bind patch (= da2eed82, the measured image v3's register.py).
ARG DYNAMO_REGISTER_SHA256_BEFORE=0d003d7793df95b4075cc1c3adc1995c9374be46435f5fd4e04f33dee05fc5b3
ARG DYNAMO_REGISTER_SHA256_AFTER=9098eb64021e6565e246782abeb4e5555e020ea10457d3ae5aab672a676da251

COPY docker/k31pro-agentx-dynamo-latebind.patch /opt/k31pro-agentx/dynamo-latebind.patch

# 1) SGLang: check out the de-vendored branch commit in the existing editable checkout.
# 2) sgl-nvidia-mega: check out the matching mega commit in the existing editable checkout.
RUN set -eux; \
    cd /sgl-workspace/sglang; \
    git fetch --no-tags --depth=1 "${SGLANG_REPO}" "${SGLANG_COMMIT}"; \
    git -c advice.detachedHead=false checkout --force --detach "${SGLANG_COMMIT}"; \
    test "$(git rev-parse HEAD)" = "${SGLANG_COMMIT}"; \
    test ! -e python/sglang/srt/_vendor; \
    cd /sgl-workspace/sgl-nvidia-mega; \
    git fetch --no-tags --depth=1 "${MEGA_REPO}" "${MEGA_COMMIT}"; \
    git -c advice.detachedHead=false checkout --force --detach "${MEGA_COMMIT}"; \
    test "$(git rev-parse HEAD)" = "${MEGA_COMMIT}"; \
    git rev-parse HEAD > /sgl-workspace/sgl-nvidia-mega.commit

# 3) ai-dynamo: the late-bind patch (DYN_SGLANG_LATE_BIND_DECODE) on the installed package.
RUN set -eux; \
    REG="$(python3 -c 'import importlib.util, pathlib; s = importlib.util.find_spec("dynamo"); print(pathlib.Path(list(s.submodule_search_locations)[0]) / "sglang" / "register.py")')"; \
    echo "${DYNAMO_REGISTER_SHA256_BEFORE}  ${REG}" | sha256sum -c -; \
    cd "$(dirname "$(dirname "$(dirname "${REG}")")")"; \
    git apply --verbose /opt/k31pro-agentx/dynamo-latebind.patch; \
    echo "${DYNAMO_REGISTER_SHA256_AFTER}  ${REG}" | sha256sum -c -; \
    echo "${REG}" > /opt/k31pro-agentx/dynamo-register-path

# 4) Checks (no GPU needed) and the provenance file.
RUN set -eux; \
    cd /; \
    python3 -c 'import importlib.util as u; s = u.find_spec("sglang").origin; m = u.find_spec("sgl_nvidia_mega").origin; print(s, m); assert s.startswith("/sgl-workspace/sglang/"), s; assert m.startswith("/sgl-workspace/sgl-nvidia-mega/"), m'; \
    python3 -c "from importlib.metadata import entry_points; assert any(e.name == 'nvidia_megakernel' for e in entry_points(group='sglang.srt.plugins')), 'sgl-nvidia-mega plugin not registered'"; \
    K31PRO_RUN="${K31PRO_RUN}" BASE_IMAGE="${BASE_IMAGE}" \
    SGLANG_REPO="${SGLANG_REPO}" SGLANG_BRANCH="${SGLANG_BRANCH}" SGLANG_COMMIT="${SGLANG_COMMIT}" \
    MEGA_REPO="${MEGA_REPO}" MEGA_BRANCH="${MEGA_BRANCH}" MEGA_COMMIT="${MEGA_COMMIT}" \
    DYN_BEFORE="${DYNAMO_REGISTER_SHA256_BEFORE}" DYN_AFTER="${DYNAMO_REGISTER_SHA256_AFTER}" \
    python3 -c 'import datetime, hashlib, json, os, subprocess; e = os.environ; reg = open("/opt/k31pro-agentx/dynamo-register-path").read().strip(); head = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); json.dump({"run": e["K31PRO_RUN"], "status": "measured run seq1603", "measured_overlay_commit": "09f0f37f57bd707d3ceea3eac0c302ce76a1358e", "base_image": e["BASE_IMAGE"], "sglang": {"repo": e["SGLANG_REPO"], "branch": e["SGLANG_BRANCH"], "commit": e["SGLANG_COMMIT"], "head_in_image": head("/sgl-workspace/sglang")}, "sgl_nvidia_mega": {"repo": e["MEGA_REPO"], "branch": e["MEGA_BRANCH"], "commit": e["MEGA_COMMIT"], "head_in_image": head("/sgl-workspace/sgl-nvidia-mega")}, "ai_dynamo_latebind": {"upstream_commit": "da2eed82ace2033b19775d092de6ba3831011b72", "parent": "17d644feb3edf590506b345dc8ed81ce9bb29306", "patch_sha256": sha("/opt/k31pro-agentx/dynamo-latebind.patch"), "register_py": reg, "register_py_sha256_before": e["DYN_BEFORE"], "register_py_sha256_after": sha(reg)}, "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, open("/sgl-workspace/K31PRO_AGENTX_PROVENANCE.json", "w"), indent=1)'; \
    cat /sgl-workspace/K31PRO_AGENTX_PROVENANCE.json

ENV K31PRO_AGENTX_RUN=seq1603-c104
LABEL ai.k31pro-agentx.run="seq1603-c104" \
      ai.k31pro-agentx.sglang.commit="393b94ed88d73fb9e09795a874301af06046bfa7" \
      ai.k31pro-agentx.mega.commit="5566d64a219808d24532b41fc39318ce5056aa48" \
      ai.k31pro-agentx.dynamo.latebind="da2eed82ace2033b19775d092de6ba3831011b72"
WORKDIR /sgl-workspace/sglang
