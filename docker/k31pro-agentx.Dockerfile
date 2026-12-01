# syntax=docker/dockerfile:1
# Kimi-K3.1-Pro GB300 AgentX image: consolidated (high-tput + mid-curve + min-latency lines; UNMEASURED until the jhb curve).
# How to build: docker/k31pro-agentx.README.md. Python only; nothing is compiled.
#
# Base image digest pin: lmsysorg/sglang:nightly-dev-20261130-f28309ee, OCI index
# sha256:2153d0a7d7984af622186b07fdf686b9176f02381332fcb2772602c66812c94c
# (linux/arm64 manifest sha256:6faa8bd89fcd0e634a0c18db023b720dbcac47e0c70e9f2e5113df26d487fe16).
# Its SGLang (f28309ee) is one commit past this branch's main 972a1ae0e8 with the same Rust sources and
# pyproject, so the compiled extensions (e.g. the Rust radix tree core) match this branch's Python.
# SGLang and sgl-nvidia-mega are editable installs at /sgl-workspace/{sglang,sgl-nvidia-mega}.
ARG BASE_IMAGE=lmsysorg/sglang:nightly-dev-20261130-f28309ee@sha256:2153d0a7d7984af622186b07fdf686b9176f02381332fcb2772602c66812c94c
FROM ${BASE_IMAGE}

ARG K31PRO_RUN=consolidated
ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG SGLANG_BRANCH=k31pro-agentx/consolidated
# The code commit: this branch's code commit (the parent of the commit that last set these pins).
ARG SGLANG_COMMIT=94cf5c9ed0c62b4dc17d5a1b838eae0aced8748b
ARG MEGA_REPO=https://github.com/sgl-project/sgl-nvidia-mega.git
ARG MEGA_BRANCH=k31pro-agentx/consolidated
ARG MEGA_COMMIT=2439cee03076ed8a78390ed0c879c12c5d2f15d1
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

# 3) ai-dynamo: pinned to 1.8.0.dev20261121 (as docker/Dockerfile) and given the late-bind patch
#    (DYN_SGLANG_LATE_BIND_DECODE) on the installed package.
ARG AI_DYNAMO_VERSION=1.8.0.dev20261121
RUN set -eux; \
    python3 -m pip install --no-deps --force-reinstall --pre --extra-index-url https://pypi.nvidia.com/ \
        "ai-dynamo==${AI_DYNAMO_VERSION}" "ai-dynamo-runtime==${AI_DYNAMO_VERSION}"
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
    python3 -c 'import datetime, hashlib, json, os, subprocess; e = os.environ; reg = open("/opt/k31pro-agentx/dynamo-register-path").read().strip(); head = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); json.dump({"run": e["K31PRO_RUN"], "status": "consolidated", "measured_overlay_commit": "none", "base_image": e["BASE_IMAGE"], "sglang": {"repo": e["SGLANG_REPO"], "branch": e["SGLANG_BRANCH"], "commit": e["SGLANG_COMMIT"], "head_in_image": head("/sgl-workspace/sglang")}, "sgl_nvidia_mega": {"repo": e["MEGA_REPO"], "branch": e["MEGA_BRANCH"], "commit": e["MEGA_COMMIT"], "head_in_image": head("/sgl-workspace/sgl-nvidia-mega")}, "ai_dynamo_latebind": {"upstream_commit": "da2eed82ace2033b19775d092de6ba3831011b72", "parent": "17d644feb3edf590506b345dc8ed81ce9bb29306", "patch_sha256": sha("/opt/k31pro-agentx/dynamo-latebind.patch"), "register_py": reg, "register_py_sha256_before": e["DYN_BEFORE"], "register_py_sha256_after": sha(reg)}, "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, open("/sgl-workspace/K31PRO_AGENTX_PROVENANCE.json", "w"), indent=1)'; \
    cat /sgl-workspace/K31PRO_AGENTX_PROVENANCE.json

ENV K31PRO_AGENTX_RUN=consolidated
LABEL ai.k31pro-agentx.run="consolidated" \
      ai.k31pro-agentx.sglang.commit="94cf5c9ed0c62b4dc17d5a1b838eae0aced8748b" \
      ai.k31pro-agentx.mega.commit="2439cee03076ed8a78390ed0c879c12c5d2f15d1" \
      ai.k31pro-agentx.dynamo.latebind="da2eed82ace2033b19775d092de6ba3831011b72"
WORKDIR /sgl-workspace/sglang
