#!/usr/bin/env bash
# Build libhsa-runtime64 from ROCm 7.2.4 with the ROCr AsyncEventsLoop polling
# backoff (rocm-systems#7898).  Without it, every process that opens the GPU
# under WSL2 busy-spins two ROCr threads (~2 CPU cores) forever, even when the
# inference server is idle.
#
# Usage:
#   bash scripts/amd/strix_halo/build_hsa_idle_runtime.sh [PREFIX]
#
# PREFIX defaults to this script's directory (scripts/amd/strix_halo); the
# result is installed under PREFIX/lib/ and ignored by the repo's **/lib/ rule.
# The result is a drop-in runtime used through LD_PRELOAD; see
# scripts/amd/strix_halo/README.md.
#
# This machine has no host g++/cmake/ninja and no root.  The script therefore:
#   - uses the venv's uv to fetch cmake/ninja wheels when they are missing;
#   - extracts the needed -dev headers from .deb files into a private sysroot;
#   - uses /opt/rocm/llvm/bin/clang++ as the compiler;
#   - provides tiny Clang/LLVM CMake config files for the trap-handler build.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${1:-${PREFIX:-$HERE}}"

ROCM="${ROCM:-/opt/rocm}"
TAG="${TAG:-rocm-7.2.4}"

WORK="${WORK:-/tmp/hsa-idle-build}"

JOBS="${JOBS:-$(nproc)}"

PATCH_FILE="${PATCH_FILE:-$HERE/patches/hsa-async-events-poll-backoff.patch}"

DEBS="$WORK/debs"
SYSROOT="$WORK/sysroot"
LIBDIR="$SYSROOT/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || echo x86_64-linux-gnu)"
SRC="$WORK/rocm-systems"
BUILD="$WORK/build"
TOOLS="$WORK/tools"

die() { echo "error: $*" >&2; exit 1; }

[ -x "$ROCM/llvm/bin/clang++" ] || die "missing $ROCM/llvm/bin/clang++"
mkdir -p "$DEBS" "$SYSROOT" "$LIBDIR" "$BUILD" "$TOOLS" "$PREFIX/lib"

if ! command -v cmake >/dev/null 2>&1; then
    command -v uv >/dev/null 2>&1 || die "cmake missing and uv unavailable"
    echo "[hsa-idle] installing cmake/ninja wheels into $TOOLS"
    uv pip install --target "$TOOLS" cmake ninja >/dev/null
fi
if [ -x "$TOOLS/cmake/data/bin/cmake" ]; then
    CMAKE="$TOOLS/cmake/data/bin/cmake"
else
    CMAKE="$(command -v cmake)"
fi
if [ -x "$TOOLS/bin/ninja" ]; then
    NINJA="$TOOLS/bin/ninja"
else
    NINJA="$(command -v ninja)"
fi

fetch_deb() {
    local pkg="$1" deb
    (cd "$DEBS" && apt-get download "$pkg" >/dev/null 2>&1) || die "apt-get download $pkg"
    deb="$(ls -t "$DEBS/${pkg}"_*.deb 2>/dev/null | head -1)"
    [ -n "$deb" ] || die "downloaded deb not found for $pkg"
    dpkg-deb -x "$deb" "$SYSROOT"
}

if [ ! -e "$SYSROOT/usr/include/libelf.h" ]; then
    echo "[hsa-idle] fetching private -dev headers (libelf/libnuma/libdrm/pciaccess)"
    fetch_deb libelf-dev
    fetch_deb libnuma-dev
    fetch_deb libdrm-dev
    fetch_deb libpciaccess-dev
    fetch_deb pkgconf-bin
    fetch_deb libpkgconf7
fi

# The dev debs install symlinks whose targets come from the runtime packages.
# Copy the host runtime libraries into the sysroot so the linker can resolve
# those symlinks.  Runtime loading still uses the normal system paths.
copy_sys_lib() {
    local soname="$1" target="$2" path
    path="$(ldconfig -p | awk -v n="$soname" '$1 == n {print $NF; exit}')"
    [ -n "$path" ] || die "host library $soname not found"
    cp -L "$path" "$LIBDIR/$target"
}

copy_sys_lib libelf.so.1 libelf.so.1
copy_sys_lib libnuma.so.1 libnuma.so.1.0.0
copy_sys_lib libdrm.so.2 libdrm.so.2
copy_sys_lib libdrm_amdgpu.so.1 libdrm_amdgpu.so.1
copy_sys_lib libpciaccess.so.0 libpciaccess.so.0
find "$LIBDIR" -maxdepth 1 -name '*.a' -delete

mkdir -p "$WORK/fake-cmake/Clang" "$WORK/fake-cmake/LLVM"
cat >"$WORK/fake-cmake/Clang/ClangConfig.cmake" <<EOF
if(NOT TARGET clang)
  add_executable(clang IMPORTED)
  set_target_properties(clang PROPERTIES IMPORTED_LOCATION "$ROCM/llvm/bin/clang")
endif()
EOF
cat >"$WORK/fake-cmake/LLVM/LLVMConfig.cmake" <<EOF
if(NOT TARGET llvm-objcopy)
  add_executable(llvm-objcopy IMPORTED)
  set_target_properties(llvm-objcopy PROPERTIES IMPORTED_LOCATION "$ROCM/llvm/bin/llvm-objcopy")
endif()
EOF

# source
if [ ! -d "$SRC/.git" ]; then
    echo "[hsa-idle] cloning rocm-systems $TAG"
    git clone --depth 1 --branch "$TAG" --filter=blob:none --sparse \
        https://github.com/ROCm/rocm-systems.git "$SRC"
    git -C "$SRC" sparse-checkout set projects/rocr-runtime
fi
if git -C "$SRC" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
    echo "[hsa-idle] backoff patch already present"
else
    # AIPC needs to apply this patch and rebuild
    git -C "$SRC" apply "$PATCH_FILE"
fi

# configure and build
echo "[hsa-idle] configuring"
PATH="$TOOLS/bin:$ROCM/llvm/bin:$PATH" \
LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
PKG_CONFIG_PATH="$LIBDIR/pkgconfig" \
PKG_CONFIG_SYSROOT_DIR="$SYSROOT" \
"$CMAKE" -S "$SRC/projects/rocr-runtime" -B "$BUILD" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$ROCM/llvm/bin/clang" \
    -DCMAKE_CXX_COMPILER="$ROCM/llvm/bin/clang++" \
    -DCMAKE_PREFIX_PATH="$ROCM" \
    -DCMAKE_LIBRARY_PATH="$LIBDIR" \
    -DCMAKE_INCLUDE_PATH="$SYSROOT/usr/include" \
    -DPKG_CONFIG_EXECUTABLE="$SYSROOT/usr/bin/pkgconf" \
    -DClang_DIR="$WORK/fake-cmake/Clang" \
    -DLLVM_DIR="$WORK/fake-cmake/LLVM" \
    -DLIBELF_INCLUDE_DIRS="$SYSROOT/usr/include" \
    -DLIBELF_LIBRARIES="$LIBDIR/libelf.so"

echo "[hsa-idle] building hsa-runtime64 (-j $JOBS)"
PATH="$ROCM/llvm/bin:$PATH" \
LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
"$NINJA" -C "$BUILD" -j "$JOBS" hsa-runtime64

BUILT="$(find "$BUILD/rocr/lib" -maxdepth 1 -name 'libhsa-runtime64.so.1.*' -type f | head -1)"
[ -n "$BUILT" ] || die "build produced no libhsa-runtime64.so.1.*"

BASE="$(basename "$BUILT")"
install -m 0755 "$BUILT" "$PREFIX/lib/$BASE"
ln -sf "$BASE" "$PREFIX/lib/libhsa-runtime64.so.1"
ln -sf "$BASE" "$PREFIX/lib/libhsa-runtime64.so"
{
    echo "source: ROCm/rocm-systems $TAG"
    echo "commit: $(git -C "$SRC" rev-parse HEAD)"
    echo "patch:  $(basename "$PATCH_FILE")"
    echo "built:  $(date -Is)"
} >"$PREFIX/lib/BUILD_INFO.txt"

echo
echo "installed: $PREFIX/lib/$BASE"
echo "use:"
echo "  export HSA_ENABLE_DXG_DETECTION=1"
echo "  export LD_PRELOAD=$PREFIX/lib/libhsa-runtime64.so.1"
echo "or simply: bash start_yue2.sh   (uses scripts/amd/strix_halo/lib by default)"
