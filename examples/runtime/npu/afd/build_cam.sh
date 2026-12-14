#!/usr/bin/env bash
# Run in the same Python / CANN environment as SGLang on a 910C host.
set -eu
dst=${1:?Provide a new build directory}
pin=cc1d341b6840f327d08cd43b07e778630de38292
mkdir "$dst"
cd "$dst"
git init -q
git -c core.autocrlf=false fetch --depth 1 https://github.com/vllm-project/afd-plugin.git "$pin"
git -c core.autocrlf=false checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=910c MAX_JOBS=8 AFD_BUILD_JOBS=12 \
    python setup.py build_ext --inplace
test -f afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libcust_opapi.so
printf 'export SGLANG_NPU_AFD_OPS=%q\n' "$PWD/afd_plugin"
