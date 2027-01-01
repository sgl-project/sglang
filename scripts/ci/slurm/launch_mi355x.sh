#!/usr/bin/env bash
# Launch a 2-node 1P1D disaggregation benchmark on the AMD MI355X `amd-sglang`
# Slurm cluster, then emit per-concurrency result JSONs that
# scripts/ci/slurm/process_result.py aggregates.
#
# salloc's (prefill_workers + decode_workers) nodes -- one server per node --
# and runs the Docker harness: prefill server(s) on the first nodes, decode
# server(s) on the rest, a standalone load balancer on the prefill node, then an
# sglang.benchmark.server_traffic concurrency sweep over MORI. Default recipe is 1P1D (2
# nodes); see the drive.sh note on reserving 2P2D / 1P3D / 3P1D.
#
# Required environment variables (set by the GitHub Actions workflow):
#   MODEL              - HF repo id of the checkpoint to load
#   HF_CACHE           - HF hub cache root on every compute node (same path on
#                        each, holding models--<org>--<name>); mounted read-only
#                        into the containers at the same path
#   IMAGE              - ROCm SGLang Docker image for every container
#   PRECISION          - fp8 / fp4
#   ISL, OSL           - input / output sequence lengths for the sweep
#   CONFIG_FILE        - path to the recipe YAML (relative to repo root)
#   RESULT_FILENAME    - prefix for the emitted result JSONs
#   MATRIX_CONFIG_NAME - matrix entry name (used in filenames/tags)
#   GITHUB_WORKSPACE   - set by GitHub Actions; where result JSONs are written
# Optional:
#   SLURM_PARTITION    - default: amd-sglang
#   SLURM_NODELIST     - optional explicit node pin (else scheduler chooses)
#   SLURM_EXCLUDE      - optional comma-separated nodes to keep the scheduler
#                        off (e.g. hosts with a broken RDMA driver)
#   SGLANG_USE_CHECKOUT_RUNTIME
#                      - default 1. Reinstall this workflow checkout's Python
#                        sglang package inside each runtime container, and build
#                        the checkout's sgl-router inside the bench container,
#                        before launching servers/bench. Set 0 to use the
#                        image's sglang and /usr/local/bin/sgl-router.
#   RUNNER_NAME        - GitHub runner name (a built-in default env var)
#   GITHUB_RUN_ID      - GitHub Actions run id (a built-in default env var)
#                        The allocation is named
#                          mi355x-ci-<RUNNER_NAME>-<GITHUB_RUN_ID>-<config>
#                        so workflow cleanup can scancel exactly this leg's job
#                        (full name) or this runner's stale jobs (RUNNER_NAME
#                        prefix) -- never a blanket `squeue --me`. The run id +
#                        config make the name unique per matrix leg even if two
#                        runners happen to share a name.
#   SLURM_EXCLUSIVE    - request whole nodes (default 1); set 0 to disable
#   TIME_LIMIT         - salloc time limit, default 02:30:00 (covers server
#                        load + perf sweep + full GSM8K, under the 180m step cap)

set -euo pipefail
set -x

: "${MODEL:?}"
: "${HF_CACHE:?}"
: "${IMAGE:?}"
: "${PRECISION:?}"
: "${ISL:?}"
: "${OSL:?}"
: "${CONFIG_FILE:?}"
: "${RESULT_FILENAME:?}"
: "${MATRIX_CONFIG_NAME:?}"
: "${GITHUB_WORKSPACE:?}"

SLURM_PARTITION="${SLURM_PARTITION:-amd-sglang}"
TIME_LIMIT="${TIME_LIMIT:-02:30:00}"

# Scheduler profile. `slurm` (default) is the amd-sglang MI355X cluster and is
# the original code path, unchanged. `spur` is the TW PIT cluster, which runs
# Spur -- a Slurm-compatible scheduler that differs in three ways that matter
# here: salloc takes no trailing command, `scontrol show hostnames` does not
# exist (its nodelist env var is already comma-expanded), and `srun --overlap`
# requires an explicit --jobid instead of inheriting one from the environment.
CLUSTER="${CLUSTER:-slurm}"
case "$CLUSTER" in
    slurm|spur) ;;
    *) echo "ERROR: CLUSTER must be 'slurm' or 'spur', got '$CLUSTER'" >&2; exit 1 ;;
esac

# Spur reads a two-field time limit as HH:MM where Slurm reads MM:SS, so "30:00"
# silently becomes 30 HOURS. Require the unambiguous HH:MM:SS / D-HH:MM:SS form
# there rather than let a typo book a node for a day.
if [[ "$CLUSTER" == "spur" && ! "$TIME_LIMIT" =~ ^([0-9]+-)?[0-9]+:[0-9]{2}:[0-9]{2}$ ]]; then
    echo "ERROR: on spur TIME_LIMIT must be HH:MM:SS or D-HH:MM:SS (got '$TIME_LIMIT');" >&2
    echo "       a two-field value like '30:00' is parsed as 30 hours, not 30 minutes." >&2
    exit 1
fi

# Optional account / QoS. Empty on the mi355x cluster (which gates on partition
# alone); required on spur, where every job must name an account and its QoS.
# Both flags are spelled the same in real Slurm, so passing them is portable.
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
SLURM_QOS="${SLURM_QOS:-}"

# A checkpoint is named by its HF repo id and lives in the HF hub layout under
# $HF_CACHE. drive.sh resolves the snapshot from refs/main on the compute nodes,
# which are the only hosts that can read a node-local cache.
hf_cache_dir() { printf '%s/models--%s\n' "$HF_CACHE" "${1//\//--}"; }
MODEL_DIR="$(hf_cache_dir "$MODEL")"
DRAFT_DIR=""

SGLANG_USE_CHECKOUT_RUNTIME="${SGLANG_USE_CHECKOUT_RUNTIME:-1}"
case "${SGLANG_USE_CHECKOUT_RUNTIME,,}" in
    0|false|no|off) SGLANG_USE_CHECKOUT_RUNTIME=0 ;;
    *) SGLANG_USE_CHECKOUT_RUNTIME=1 ;;
esac

# ---------------------------------------------------------------------------
# Parse the recipe (runtime + bench + topology) into shell vars.
# ---------------------------------------------------------------------------

# Emit KEY=value lines and eval them (robust single-level command substitution;
# avoids a nested read<<EOF/$(<<PY) heredoc that misparses on some shells).
RECIPE_VARS="$(python3 - "$CONFIG_FILE" <<'PY'
import sys, yaml, shlex
r = yaml.safe_load(open(sys.argv[1]))
rt = r["runtime"]; b = r["backend"]["sglang_config"]; bn = r["bench"]
res = r.get("resources", {})
def emit(k, v): print(f"{k}={v}")
# Quoted emit for values that may contain spaces (per-role wide-EP flag/env
# strings). eval treats the RHS as a single shell word. Existing emits stay
# space-free so the EP<=8 recipes are byte-identical.
def emitq(k, v): print(f"{k}={shlex.quote(str(v))}")
# Attention backend: single (`attention_backend`) or split
# (`prefill_attention_backend`/`decode_attention_backend`). Empty when absent so
# the flag is dropped for a model that omits it.
emit("ATTN", rt.get("attention_backend", ""))
emit("PATTN", rt.get("prefill_attention_backend", ""))
emit("DATTN", rt.get("decode_attention_backend", ""))
emit("IB", rt["ib_devices"])
# Wide-EP (EP > GPUs/node) options; empty for the single-node EP<=8 recipes so
# the flags/env below are dropped and their argv stays byte-identical.
#   moe_a2a_backend    -> --moe-a2a-backend <x> --deepep-mode normal (MoE all-to-all)
#   dist_socket_ifname -> NCCL_/GLOO_SOCKET_IFNAME for cross-node torch-dist init
emit("A2A", rt.get("moe_a2a_backend", ""))
emit("DIST_SOCK", rt.get("dist_socket_ifname", ""))
# KV transfer backend for the P->D handoff. Defaults to mori (the pre-wide
# hardcoded value) so EP<=8 recipes stay byte-identical; wide-EP spur recipes
# set mooncake, which is the validated cross-node KV path there.
emit("XFER", rt.get("kv_transfer_backend", "mori"))
emit("MC_DISABLE_HIP", rt.get("mc_disable_hip", 0))
# --disable-radix-cache is added by default. A HiCache recipe MUST set
# disable_radix_cache: false, else server_args _handle_cache_compatibility
# raises on enable-hierarchical-cache + disable-radix-cache.
emit("NORADIX", 1 if rt.get("disable_radix_cache", True) else 0)
# SGLANG_USE_ROCM700A toggles the ROCm-7.0.0-alpha codepath. Default 1 (the
# pre-wide hardcoded value) keeps EP<=8 recipes byte-identical; the validated
# wide-EP run on the rocm720 0715 image needs 0, set via runtime.rocm700a.
emit("ROCM700A", rt.get("rocm700a", 1))
emit("PPORT", rt["prefill_port"])
emit("DPORT", rt["decode_port"])
emit("PBOOT", rt["prefill_bootstrap_port"])
emit("DBOOT", rt["decode_bootstrap_port"])
emit("LBPORT", rt["lb_port"])
emit("MEMFRAC", rt["mem_fraction_static"])
emit("PAGE", rt["page_size"])
emit("MAXREQ", rt["max_running_requests"])
emit("MAXTOK", rt.get("max_total_tokens", ""))
emit("CHUNK", rt["chunked_prefill_size"])
# swa is DSV4-specific; emit empty when a model omits it so the flag is dropped.
emit("SWA", rt.get("swa_full_tokens_ratio", ""))
# --disable-radix-cache used to be hardcoded into both role strings. The default
# reproduces that, so every recipe that omits the key keeps its argv byte-identical.
# A HiCache recipe MUST set `disable_radix_cache: false`: server_args
# _handle_cache_compatibility raises on enable-hierarchical-cache + disable-radix-cache.
# Only the prefill role is affected in practice -- the PD hook force-disables the
# radix cache on a decode server anyway unless --disaggregation-decode-enable-radix-cache.
emit("NORADIX", 1 if rt.get("disable_radix_cache", True) else 0)
# 1 when the recipe carries a `model:` block (env + server_args written to
# model_flags.sh); 0 for the DSV4 recipes, which keep the hardcoded DSV4 path.
emit("HAS_MODEL", 1 if r.get("model") else 0)
emit("PTP", b["prefill"]["tensor-parallel-size"])
emit("DTP", b["decode"]["tensor-parallel-size"])
emit("PEP", b["prefill"].get("expert-parallel-size", 1))
emit("PDP", b["prefill"].get("data-parallel-size", 1))
# Decode-side EP/DP: default to the prefill values so a recipe that omits them
# (every EP<=8 recipe today, where both roles are identical) is byte-identical.
# Oren's wide-EP recipes set decode EP/DP=16 while prefill stays EP8.
emit("DEP", b["decode"].get("expert-parallel-size", b["prefill"].get("expert-parallel-size", 1)))
emit("DDP", b["decode"].get("data-parallel-size", b["prefill"].get("data-parallel-size", 1)))
# Wide-EP per-role overrides (optional `runtime.wide_ep` block). Absent for
# EP<=8 recipes -> all defaults collapse to the existing single-value knobs, so
# the generated prefill/decode argv is unchanged. Present only in the asymmetric
# narrow-prefill/wide-decode (Oren) EP16 recipes.
we = rt.get("wide_ep", {}) or {}
emit("KVDTYPE", we.get("kv_cache_dtype", ""))
emit("PMEMFRAC", we.get("prefill_mem_fraction_static", rt["mem_fraction_static"]))
emit("DMEMFRAC", we.get("decode_mem_fraction_static", rt["mem_fraction_static"]))
emit("PCHUNK", we.get("prefill_chunked_prefill_size", rt["chunked_prefill_size"]))
emit("PMAXREQ", we.get("prefill_max_running_requests", rt["max_running_requests"]))
emit("DMAXREQ", we.get("decode_max_running_requests", rt["max_running_requests"]))
emitq("PEXTRA", we.get("prefill_extra_flags", ""))
emitq("DEXTRA", we.get("decode_extra_flags", ""))
emitq("WECOMMON", we.get("common_extra_flags", ""))
def render_env(d):
    return " ".join(f"-e {k}={v}" for k, v in (d or {}).items())
emitq("PENV", render_env(we.get("prefill_extra_env")))
emitq("DENV", render_env(we.get("decode_extra_env")))
m = r.get("mtp", {}) or {}
emit("MTP_ENABLED", 1 if m.get("enabled") else 0)
emit("MTP_ALGO", m.get("algorithm", "EAGLE"))
emit("MTP_STEPS", m.get("num_steps", 3))
emit("MTP_TOPK", m.get("eagle_topk", 1))
emit("MTP_DRAFT", m.get("num_draft_tokens", 4))
# External draft checkpoint as an HF repo id (EAGLE3 etc.); empty for DSV4's
# built-in EAGLE head.
emit("MTP_DRAFT_MODEL", m.get("draft_model", ""))
# Worker counts double as node counts here: one server per node (TP == GPUs/node).
# 1P1D today; bumping these reserves 2P2D / 1P3D / 3P1D. Multi-node-per-worker
# (TP > GPUs/node, needs --dist-init-addr/--nnodes/--node-rank) is out of scope.
emit("PW", res.get("prefill_workers", 1))
emit("DW", res.get("decode_workers", 1))
emit("CONCS", ",".join(str(c) for c in bn["concurrencies"]))
emit("NPF", bn["num_prompts_factor"])
emit("RRR", bn["random_range_ratio"])
acc = bn.get("accuracy", {}) or {}
emit("ACC_ENABLED", 1 if acc.get("enabled") else 0)
emit("ACC_SHOTS", acc.get("num_shots", 8))
emit("ACC_NQ", acc.get("num_questions", 1319))
emit("ACC_THR", acc.get("threshold", 0.91))
PY
)"
if [[ -z "$RECIPE_VARS" ]]; then
    echo "ERROR: failed to parse recipe $CONFIG_FILE (empty output from python3/yaml)" >&2
    exit 1
fi
eval "$RECIPE_VARS"

# Nodes per engine: an engine whose TP exceeds one node's GPU count spans
# ceil(TP/GPUS_PER_NODE) nodes and needs torch-dist multi-node init. EP<=8
# recipes give 1 (single node) so all downstream multi-node logic no-ops.
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
PN_PER=$(( (PTP + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
DN_PER=$(( (DTP + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
# torch-dist rendezvous port for a multi-node engine. Default 29500 (torch's
# conventional MASTER_PORT); avoids :5000, which a node-local daemon holds on
# some clusters (spur). Overridable per environment.
DIST_PORT="${DIST_PORT:-29500}"
# A role may have multiple single-node engines (PW>1, each PN_PER=1: the router
# fans out over them) OR one multi-node wide engine (PN_PER>1, workers==1). What
# is NOT wired is *multiple copies of a multi-node engine* (a wide engine with
# workers>1), because the drive split assumes one contiguous node block per wide
# engine and the router only knows one endpoint per wide engine.
if (( (PN_PER > 1 && PW > 1) || (DN_PER > 1 && DW > 1) )); then
    echo "ERROR: a wide engine (nodes/engine>1) cannot have >1 worker of that role (got PW=$PW PN_PER=$PN_PER DW=$DW DN_PER=$DN_PER)" >&2
    exit 1
fi
echo "recipe: xfer=$XFER image=$IMAGE attn=${ATTN:-$PATTN/$DATTN} ib=$IB ptp=$PTP dtp=$DTP pn_per=$PN_PER dn_per=$DN_PER a2a=${A2A:-<none>} concs=$CONCS isl=$ISL osl=$OSL"

# ---------------------------------------------------------------------------
# Shared NFS scratch (visible to login node + compute nodes). Raw bench output
# lands here; the launcher normalizes it into GITHUB_WORKSPACE afterwards.
# ---------------------------------------------------------------------------
WORKDIR="$HOME/.mi355x_ci/${MATRIX_CONFIG_NAME}"
if [[ "$CLUSTER" == "spur" ]]; then
  # `rm -rf "$WORKDIR"` is not safe to gate a leg on over NFS: if anything still
  # holds a descriptor inside (an orphaned `tail -F` on bench.log), the server
  # renames the file to .nfsXXXX rather than unlinking it, so rm sees a
  # non-empty directory and exits non-zero. Clear the contents instead, retry,
  # and fall back to moving the directory aside. Housekeeping must not fail a
  # leg.
  for _try in 1 2 3; do
    rm -rf "$WORKDIR"/* "$WORKDIR"/.[!.]* 2>/dev/null || true
    # Anything left is a silent .nfsXXXX handle; give the server a moment.
    [[ -z "$(ls -A "$WORKDIR" 2>/dev/null)" ]] && break
    sleep 5
  done
  mkdir -p "$WORKDIR"
  if [[ -n "$(ls -A "$WORKDIR" 2>/dev/null)" ]]; then
    _stale="$WORKDIR.stale.$$"
    if mv "$WORKDIR" "$_stale" 2>/dev/null; then
      echo "WARN: $WORKDIR would not clear (open handles); moved to $_stale" >&2
    else
      WORKDIR="$WORKDIR.$$"
      echo "WARN: could not clear or move workdir; using fresh $WORKDIR" >&2
    fi
    mkdir -p "$WORKDIR"
  fi
else
rm -rf "$WORKDIR"; mkdir -p "$WORKDIR"
fi
# Lets runner_disk_preflight.py reclaim this dir if the leg dies before the
# workflow's cleanup step runs.
printf '%s\n' "${RUNNER_NAME:-}" > "$WORKDIR/.runner_name"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Stage the workflow checkout on shared NFS so Slurm compute-node containers can
# reinstall the same code SHA the workflow checked out. The container gets a
# read-only mount and copies it to /tmp before mutating pyproject.toml.
CHECKOUT_DOCKER_ARGS="-e SGLANG_USE_CHECKOUT_RUNTIME=$SGLANG_USE_CHECKOUT_RUNTIME"
if [[ "$SGLANG_USE_CHECKOUT_RUNTIME" == "1" ]]; then
    CHECKOUT_STAGE="$WORKDIR/checkout"
    CHECKOUT_SHA="$(git -C "$GITHUB_WORKSPACE" rev-parse HEAD)"
    echo "Staging checkout runtime: sha=$CHECKOUT_SHA -> $CHECKOUT_STAGE"
    rm -rf "$CHECKOUT_STAGE"
    mkdir -p "$CHECKOUT_STAGE"
    # See install_checkout_sglang.sh: tar exit 1 is a warning ("file changed as
    # we read it", raised spuriously by NFS attribute caching), 2+ is an error.
    # .git is ~2 GB of the ~2.2 GB tree and $HOME has a per-user quota. When the
    # workspace is under $HOME, containers already see it via /host_home, so they
    # copy .git from there instead of from the stage (setuptools-scm needs tags).
    CHECKOUT_GIT_EXCLUDE='./.git/config'
    CHECKOUT_GIT=""
    if [[ "$GITHUB_WORKSPACE" == "$HOME"/* && -d "$GITHUB_WORKSPACE/.git" ]]; then
        CHECKOUT_GIT_EXCLUDE='./.git'
        CHECKOUT_GIT="/host_home/${GITHUB_WORKSPACE#"$HOME"/}/.git"
    fi
    set +e
    tar --exclude='__pycache__' --exclude='*.pyc' --exclude="$CHECKOUT_GIT_EXCLUDE" \
        -C "$GITHUB_WORKSPACE" -cf - . | tar -C "$CHECKOUT_STAGE" -xf -
    STAGE_TAR_RC=("${PIPESTATUS[@]}")
    set -e
    if (( STAGE_TAR_RC[0] > 1 || STAGE_TAR_RC[1] != 0 )); then
        echo "ERROR: staging tar failed (create=${STAGE_TAR_RC[0]} extract=${STAGE_TAR_RC[1]})" >&2
        exit 1
    fi
    # Tolerating create-rc=1 above means a warning cannot abort the copy -- but a
    # TRUNCATED copy must still not reach a container, where it only surfaces
    # ~15 minutes later as "invalid checkout mount". Assert the same file the
    # in-container installer checks, right where the copy was made.
    if [[ ! -f "$CHECKOUT_STAGE/python/sglang/version.py" ]]; then
        echo "ERROR: staged checkout is incomplete (no python/sglang/version.py in $CHECKOUT_STAGE);" >&2
        echo "       tar rc were create=${STAGE_TAR_RC[0]} extract=${STAGE_TAR_RC[1]}" >&2
        exit 1
    fi
    CHECKOUT_DOCKER_ARGS="$CHECKOUT_DOCKER_ARGS -e SGLANG_CHECKOUT_SHA=$CHECKOUT_SHA -e SGLANG_CHECKOUT_GIT=$CHECKOUT_GIT -v $CHECKOUT_STAGE:/sglang-checkout:ro"
else
    echo "SGLANG_USE_CHECKOUT_RUNTIME=0; using sglang package baked into image."
fi

# Accuracy-gate helpers (written when enabled). Pre-stage the GSM8K test set on
# shared NFS from the login node (which has internet) so the in-container eval
# doesn't depend on compute-node connectivity; fall back to in-container
# download if the pre-fetch fails.
if [[ "$ACC_ENABLED" == "1" ]]; then
    GSM8K_URL="https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    curl -fsSL "$GSM8K_URL" -o "$WORKDIR/gsm8k_test.jsonl" 2>/dev/null \
        && echo "gsm8k dataset staged at $WORKDIR/gsm8k_test.jsonl" \
        || echo "WARN: gsm8k pre-stage failed; in-container download will be attempted"
    cat > "$WORKDIR/check_acc.py" <<'PY'
import sys
acc, thr = float(sys.argv[1]), float(sys.argv[2])
print(f"[gsm8k] accuracy={acc:.3f} threshold={thr}")
sys.exit(0 if acc > thr else 1)
PY
fi

# DSV4 load-bearing env (see test/registered/amd/test_deepseek_v4_flash_fp8.py).
# SGLANG_DSV4_FP4_EXPERTS is precision-driven: true for fp4 weights, false for fp8.
if [[ "$PRECISION" == "fp4" ]]; then
    FP4_EXPERTS=true
else
    FP4_EXPERTS=false
fi
DSV4_ENV=(
  -e SGLANG_DEFAULT_THINKING=1 -e SGLANG_DSV4_REASONING_EFFORT=max
  -e SGLANG_OPT_DEEPGEMM_HC_PRENORM=false -e SGLANG_USE_AITER=1
  -e SGLANG_USE_ROCM700A=$ROCM700A
  -e SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton
  -e SGLANG_OPT_FP8_WO_A_GEMM=false -e SGLANG_OPT_USE_JIT_INDEXER_METADATA=false
  -e SGLANG_OPT_USE_TILELANG_INDEXER=false -e SGLANG_OPT_USE_TILELANG_MHC_PRE=false
  -e SGLANG_OPT_USE_TILELANG_MHC_POST=false -e SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=1
  -e SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=false -e SGLANG_ROCM_USE_MULTI_STREAM=false
  -e AITER_BF16_FP8_MOE_BOUND=0 -e SGLANG_DSV4_FP4_EXPERTS=$FP4_EXPERTS
)
DSV4_ENV_STR="${DSV4_ENV[*]}"
# A recipe carrying a `model:` block supplies its OWN docker env (below), so the
# DSV4 env must not leak into it; the DSV4 recipes keep the string above.
[[ "$HAS_MODEL" == "1" ]] && DSV4_ENV_STR=""
# NCCL_IB_HCA must name real devices. "ionic" is the mi355x cluster's spelling;
# on pit2 the HCAs are rdma0..7 (the recipe's $IB) and "ionic" matches nothing,
# which fails TP group init outright with
#   RuntimeError: NCCL error: remote process exited or there was a network error
# from ncclCommInitRank. The wide-EP block below already overrides this for
# EP>8; EP<=8 recipes need it too.
MORI_NCCL_HCA=ionic
[[ "$CLUSTER" == "spur" ]] && MORI_NCCL_HCA="$IB"
MORI_ENV="-e MORI_DISABLE_AUTO_XGMI=1 -e NCCL_IB_HCA=$MORI_NCCL_HCA -e NCCL_IB_GID_INDEX=1 -e NCCL_CROSS_NIC=1"
# Whether NCCL may use IB depends on the role, not on the recipe. A single-node
# engine does all its NCCL traffic intra-node (cross-node KV goes over mori),
# and on pit2 letting it reach for IB hangs ncclCommInitRank. Gating on the
# whole recipe is wrong for 2P1D-EP16 (PN_PER=1, DN_PER=2), whose prefill
# engines are single-node TP8 but whose recipe-wide test left IB on for both
# roles.
#
# Both cases still need a socket interface: NCCL uses one for its bootstrap
# handshake even on an intra-node data path, and pit2 exposes eight tw-eth* /31
# links that auto-selection picks and hangs on. Wide recipes set it in the block
# below; pin it here for any role that block does not cover.
SPUR_PNCCL=""
SPUR_DNCCL=""
if [[ "$CLUSTER" == "spur" ]]; then
    SPUR_SOCK="${DIST_SOCK:-${ADDR_NIC_OVERRIDE:-eno0}}"
    if (( PN_PER == 1 )); then
        SPUR_PNCCL=" -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=$SPUR_SOCK -e GLOO_SOCKET_IFNAME=$SPUR_SOCK"
    fi
    if (( DN_PER == 1 )); then
        SPUR_DNCCL=" -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=$SPUR_SOCK -e GLOO_SOCKET_IFNAME=$SPUR_SOCK"
    fi
fi
# Wide-EP (engine spans >1 node) adds mori all-to-all MoE tuning + the cross-node
# torch-dist socket NIC. Gated on nodes-per-engine>1 so EP<=8 recipes are untouched.
if (( PN_PER > 1 || DN_PER > 1 )); then
    # TC=104 (SL=3) = the ionic lossless RoCE queue (DSCP26/pri3); TC=96 is the
    # lossy pri0 queue (~1% BW) and wedges cross-node a2a under load. bf16
    # dispatch/combine matches the validated wide-EP run (job 13196).
    # The base MORI_ENV sets NCCL_IB_HCA=ionic (a spur-ism); on this fabric the
    # IB device names are the recipe's $IB (rdma0..7), and a wide engine's
    # cross-node TP/attention collectives ride NCCL, so point NCCL at the real
    # HCAs. Docker last-wins => this overrides the base value for wide recipes.
    MORI_ENV="$MORI_ENV \
-e NCCL_IB_HCA=$IB \
-e MORI_IB_GID_INDEX=1 \
-e SGLANG_MORI_DISPATCH_DTYPE=bf16 -e SGLANG_MORI_COMBINE_DTYPE=bf16 \
-e SGLANG_MORI_QP_PER_TRANSFER=4 -e SGLANG_MORI_NUM_WORKERS=4 \
-e MORI_IO_SQ_BACKOFF_TIMEOUT_US=50000 -e MORI_IO_QP_MAX_SEND_WR=16384 \
-e MORI_IO_QP_MAX_CQE=32768 -e MORI_IO_QP_MAX_SGE=4 \
-e MORI_SHMEM_MODE=ISOLATION -e MORI_EP_LAUNCH_CONFIG_MODE=AUTO -e MORI_APP_LOG_LEVEL=INFO \
-e MORI_RDMA_SL=3 -e MORI_RDMA_TC=104 -e MORI_IO_SL=3 -e MORI_IO_TC=104 -e MORI_IO_TC_DISABLE=0 \
-e SGLANG_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD=4096 \
-e SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 -e SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600 \
-e SGLANG_EAGER_INPUT_NO_COPY=true \
-e MORI_BOOTSTRAP_TIMEOUT=300"
    # The overlap plan stream is a wide-EP perf knob, but it makes
    # EAGLEWorkerV2.verify call attn_backend.update_verify_buffers_to_fill_after_draft,
    # which the DSV4 MLA backend does not implement (NotImplementedError). Only
    # enable it for non-MTP wide-EP; MTP wide-EP uses the plain verify path (as EP8 does).
    if [[ "$MTP_ENABLED" != "1" ]]; then
        MORI_ENV="$MORI_ENV -e SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1"
    fi
    if [[ -n "$DIST_SOCK" ]]; then
        MORI_ENV="$MORI_ENV -e GLOO_SOCKET_IFNAME=$DIST_SOCK -e NCCL_SOCKET_IFNAME=$DIST_SOCK -e MORI_SOCKET_IFNAME=$DIST_SOCK"
    fi
    # sglang hands --disaggregation-ib-device to mori only for the KV transfer
    # engine; the MoE all-to-all picks its own NICs. On spur drive.sh may drop
    # dead ports from $IB, so name the list here too or the a2a can still land
    # on a port that never linked.
    if [[ "$CLUSTER" == "spur" ]]; then
        MORI_ENV="$MORI_ENV -e MORI_RDMA_DEVICES=$IB"
    fi
fi

# Mooncake KV transfer: it moves KV over its own RDMA engine, so the mori env above
# is irrelevant to it. MC_GID_INDEX=1 picks the routable RoCEv2 IPv4 GID on the
# routed L3 fabric; MC_DISABLE_HIP (when the recipe sets runtime.mc_disable_hip=1)
# keeps cross-node requests off the intra-node-only hip transport.
if [[ "$XFER" == "mooncake" ]]; then
    MORI_ENV="$MORI_ENV -e MC_GID_INDEX=1"
    [[ "$MC_DISABLE_HIP" == "1" ]] && MORI_ENV="$MORI_ENV -e MC_DISABLE_HIP=1"
fi

# Model-specific docker `-e` env + sglang server args from the recipe's optional
# `model:` block, written as bash arrays to model_flags.sh (sourced by
# prefill.sh/decode.sh). DSV4 recipes have no `model:` block -> empty arrays, so
# their generated docker argv is unchanged. Each server arg + its value MUST be a
# separate YAML list item so shlex.quote keeps "--foo" and "bar" as two tokens.
python3 - "$CONFIG_FILE" "$WORKDIR/model_flags.sh" <<'PY'
import shlex, sys, yaml
r = yaml.safe_load(open(sys.argv[1]))
model = r.get("model", {}) or {}
env = model.get("env", {}) or {}
server_args = model.get("server_args", []) or []
# YAML true/false parse to Python bool; render lowercase so env values stay
# byte-identical to shell (`=false`, not `=False`) -- SGLang parsing is
# case-sensitive for some of these.
def fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)
env_args = []
for k, v in env.items():
    env_args += ["-e", f"{k}={fmt(v)}"]
def q(items):
    return " ".join(shlex.quote(fmt(x)) for x in items)
with open(sys.argv[2], "w") as f:
    f.write(f"MODEL_ENV_ARGS=({q(env_args)})\n")
    f.write(f"MODEL_SERVER_ARGS=({q(server_args)})\n")
PY

# Resolve host ionic userspace mounts on each compute node. This keeps server,
# benchmark, and wide-EP containers compatible with the host RDMA ABI.
cat > "$WORKDIR/ionic_mounts.sh" <<'IONIC_EOF'
IONIC_MOUNTS=()
_ionic_provider="/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so"
_ionic_soname="/usr/lib/x86_64-linux-gnu/libionic.so.1"
if [ ! -e "$_ionic_provider" ]; then
    _ionic_provider=$(find /usr/lib/x86_64-linux-gnu -maxdepth 1 \
        -name "libionic.so.*" -print -quit 2>/dev/null)
fi
if [ -n "$_ionic_provider" ] && [ -e "$_ionic_provider" ]; then
    _ionic_real=$(readlink -f "$_ionic_provider" 2>/dev/null)
    _ionic_soname_real=$(readlink -f "$_ionic_soname" 2>/dev/null)
    [ -f "$_ionic_real" ] && IONIC_MOUNTS+=( -v "$_ionic_real:$_ionic_real:ro" )
    [ -f "$_ionic_soname_real" ] && \
        IONIC_MOUNTS+=( -v "$_ionic_soname_real:$_ionic_soname:ro" )
    [ -d /usr/lib/x86_64-linux-gnu/libibverbs ] && \
        IONIC_MOUNTS+=( -v /usr/lib/x86_64-linux-gnu/libibverbs:/usr/lib/x86_64-linux-gnu/libibverbs:ro )
    [ -d /etc/libibverbs.d ] && \
        IONIC_MOUNTS+=( -v /etc/libibverbs.d:/etc/libibverbs.d:ro )
    for _pattern in "libnl-3.so*" "libnl-route-3.so*" "libmnl.so*"; do
        _lib=$(find /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu /lib64 /usr/lib64 \
            -maxdepth 1 -name "$_pattern" -print -quit 2>/dev/null)
        [ -n "$_lib" ] && IONIC_MOUNTS+=( -v "$_lib:$_lib:ro" )
    done
fi
IONIC_EOF

# drive.sh is a quoted heredoc and expands nothing, so it gets the cache dirs of
# the checkpoints to resolve through a file, as model_flags.sh does.
if [[ "$MTP_ENABLED" == "1" && -n "$MTP_DRAFT_MODEL" ]]; then
    DRAFT_DIR="$(hf_cache_dir "$MTP_DRAFT_MODEL")"
fi
{
    printf 'MODEL_DIR=%q\n' "$MODEL_DIR"
    printf 'DRAFT_DIR=%q\n' "$DRAFT_DIR"
} > "$WORKDIR/model_dirs.sh"
# Same channel for the recipe's RDMA device list, which drive.sh narrows on spur
# to the ports that are actually up (see the PORT_ACTIVE check there). That
# check rewrites the list in place with sed, using it as the pattern, so a stray
# "/" or regex character from a recipe typo would break the edit halfway
# through the generated scripts. Reject it here, before anything is allocated.
if [[ -n "$IB" && ! "$IB" =~ ^[A-Za-z0-9_,]+$ ]]; then
    echo "ERROR: runtime.ib_devices '$IB' must be a comma-separated list of device names" >&2
    exit 1
fi
printf 'IB_RECIPE=%q\n' "$IB" > "$WORKDIR/ib_check.sh"

# Optional topology / speculative-decode flags driven by the recipe. Base recipes
# (EP1/DP1, no mtp) leave the extra strings empty, preserving prior behavior.
#
# EP/DP are now PER ROLE: the DP-attention + ep-size flags come from PDP/PEP for
# prefill and DDP/DEP for decode. For every EP<=8 recipe DDP==PDP and DEP==PEP
# (decode inherits prefill), so both role strings equal the old single EXTRA_FLAGS
# and the generated argv is byte-identical. Oren's wide-EP recipes set decode
# EP/DP=16 while prefill stays EP8.
PREFILL_DPEP=""
(( PDP > 1 )) && PREFILL_DPEP="$PREFILL_DPEP --attn-dp-size $PDP"
(( PEP > 1 )) && PREFILL_DPEP="$PREFILL_DPEP --ep-size $PEP"
DECODE_DPEP=""
(( DDP > 1 )) && DECODE_DPEP="$DECODE_DPEP --attn-dp-size $DDP"
(( DEP > 1 )) && DECODE_DPEP="$DECODE_DPEP --ep-size $DEP"
# Flags shared by both roles (a2a backend, mtp). --max-total-tokens stays here for
# non-wide recipes; wide recipes carry a per-role prefill_max_total via wide_ep.
EXTRA_COMMON=""
[[ -n "$A2A" ]] && EXTRA_COMMON="$EXTRA_COMMON --moe-a2a-backend $A2A --deepep-mode normal"
[[ -n "$MAXTOK" ]] && EXTRA_COMMON="$EXTRA_COMMON --max-total-tokens $MAXTOK"
if [[ "$MTP_ENABLED" == "1" ]]; then
    EXTRA_COMMON="$EXTRA_COMMON --speculative-algorithm $MTP_ALGO \
--speculative-num-steps $MTP_STEPS --speculative-eagle-topk $MTP_TOPK \
--speculative-num-draft-tokens $MTP_DRAFT"
    # EAGLE3 (and other draft-model algos) need an external draft checkpoint;
    # built-in EAGLE (DSV4) has none. Single-quoted so it stays literal in the
    # generated scripts: model_paths.sh, written by drive.sh, sets it at runtime.
    if [[ -n "$DRAFT_DIR" ]]; then
        EXTRA_COMMON="$EXTRA_COMMON --speculative-draft-model-path "'$DRAFT_MODEL_PATH'
    fi
fi
# Prefix a leading space only when the arg is non-empty (keeps EP<=8 argv byte-
# identical: the wide-only strings are empty and contribute nothing).
sp() { [[ -n "$1" ]] && printf ' %s' "$1"; return 0; }
# --kv-cache-dtype is emitted only when the recipe sets wide_ep.kv_cache_dtype;
# the pre-wide DSV4 path had no such flag, so EP<=8 recipes omit it.
KV_FLAG=""
[[ -n "$KVDTYPE" ]] && KV_FLAG=" --kv-cache-dtype $KVDTYPE"
# Assemble the per-role tail: role DP/EP + shared + wide common + role-specific
# wide extras. All wide pieces (WECOMMON/PEXTRA/DEXTRA) are empty for EP<=8.
PREFILL_TAIL="$PREFILL_DPEP$EXTRA_COMMON$(sp "$WECOMMON")$(sp "$PEXTRA")"
DECODE_TAIL="$DECODE_DPEP$EXTRA_COMMON$(sp "$WECOMMON")$(sp "$DEXTRA")"
echo "prefill tail:${PREFILL_TAIL:-<none>} | decode tail:${DECODE_TAIL:-<none>} (pep=$PEP pdp=$PDP dep=$DEP ddp=$DDP mtp=$MTP_ENABLED)"
# Carries its own leading space so that with the default (NORADIX=1) the role
# strings below render exactly as the previous hardcoded text.
RADIX_FLAG=""
[[ "$NORADIX" == "1" ]] && RADIX_FLAG=" --disable-radix-cache"

# --disable-radix-cache is applied unless a recipe sets disable_radix_cache: false
# (required for HiCache). Defined before the role-flag if/else so both branches see it.
RADIX_FLAG=""
[[ "$NORADIX" == "1" ]] && RADIX_FLAG=" --disable-radix-cache"
if [[ "$HAS_MODEL" == "1" ]]; then
    # Generic path (e.g. Kimi): attention + swa from the recipe, model parsers /
    # quirks ride MODEL_SERVER_ARGS. Single `--attention-backend` when the recipe
    # sets `attention_backend`; split `--prefill-/--decode-attention-backend` when
    # it sets the per-role keys. swa dropped when the recipe omits it.
    ATTN_FLAGS=""
    [[ -n "$ATTN" ]]  && ATTN_FLAGS="$ATTN_FLAGS --attention-backend $ATTN"
    [[ -n "$PATTN" ]] && ATTN_FLAGS="$ATTN_FLAGS --prefill-attention-backend $PATTN"
    [[ -n "$DATTN" ]] && ATTN_FLAGS="$ATTN_FLAGS --decode-attention-backend $DATTN"
    SWA_FLAG=""
    [[ -n "$SWA" ]] && SWA_FLAG=" --swa-full-tokens-ratio $SWA"
    PREFILL_COMMON_FLAGS="--trust-remote-code --tp $PTP$RADIX_FLAG \
$ATTN_FLAGS --max-running-requests $PMAXREQ --page-size $PAGE \
--mem-fraction-static $PMEMFRAC$SWA_FLAG \
--chunked-prefill-size $PCHUNK \
--disaggregation-transfer-backend $XFER --disaggregation-ib-device $IB$KV_FLAG$PREFILL_TAIL"
    DECODE_COMMON_FLAGS="--trust-remote-code --tp $DTP$RADIX_FLAG \
$ATTN_FLAGS --max-running-requests $DMAXREQ --page-size $PAGE \
--mem-fraction-static $DMEMFRAC$SWA_FLAG \
--chunked-prefill-size $CHUNK \
--disaggregation-transfer-backend $XFER --disaggregation-ib-device $IB$KV_FLAG$DECODE_TAIL"
else
    # DSV4 path: for EP<=8 recipes (PTP==DTP, no wide_ep) both role strings equal
    # the pre-Kimi launcher's COMMON_FLAGS exactly.
    PREFILL_COMMON_FLAGS="--trust-remote-code --tp $PTP$RADIX_FLAG \
--attention-backend $ATTN --max-running-requests $PMAXREQ --page-size $PAGE \
--mem-fraction-static $PMEMFRAC --swa-full-tokens-ratio $SWA \
--chunked-prefill-size $PCHUNK --disable-shared-experts-fusion \
--tool-call-parser deepseekv4 --reasoning-parser deepseek-v4 \
--disaggregation-transfer-backend $XFER --disaggregation-ib-device $IB$KV_FLAG$PREFILL_TAIL"
    DECODE_COMMON_FLAGS="--trust-remote-code --tp $DTP$RADIX_FLAG \
--attention-backend $ATTN --max-running-requests $DMAXREQ --page-size $PAGE \
--mem-fraction-static $DMEMFRAC --swa-full-tokens-ratio $SWA \
--chunked-prefill-size $CHUNK --disable-shared-experts-fusion \
--tool-call-parser deepseekv4 --reasoning-parser deepseek-v4 \
--disaggregation-transfer-backend $XFER --disaggregation-ib-device $IB$KV_FLAG$DECODE_TAIL"
fi

# Mounted at the same path: --model-path is resolved inside the container, and a
# missing directory does not fail as "no such file" -- transformers falls back to
# treating it as a HuggingFace repo id and dies with a confusing
# "Repo id must be in the form 'repo_name' or 'namespace/repo_name'".
# The source may be a symlink, but not one in a sticky world-writable directory
# such as /tmp: with fs.protected_symlinks=1 dockerd will not follow it.
HF_CACHE_MOUNT="-v $HF_CACHE:$HF_CACHE:ro"
# Slurm hosts each server as a long-lived job step and reaps the container when
# the step ends, so --rm is right there. Spur has no equivalent step (its
# --overlap path is an interactive exec-into-job), so the container runs
# DETACHED under dockerd and drive.sh polls it -- which means it must NOT be
# --rm, or the exit code is gone before the poller can read it. Teardown removes
# it explicitly instead.
DOCKER_LIFECYCLE="--rm"
[[ "$CLUSTER" == "spur" ]] && DOCKER_LIFECYCLE="-d"
# pit2 runs rootless docker, whose spur-authz plugin refuses --privileged
# outright ("denied [P1]"). Spell out what --privileged was actually buying us:
# the device nodes (already listed below), the groups that own kfd/dri, and two
# capabilities -- IPC_LOCK, which RDMA memory registration needs, and SYS_PTRACE
# for profiling. Verified on g11: ibv_devinfo sees all 8 HCAs PORT_ACTIVE and
# --ipc/--network host and --shm-size are all permitted under this set.
PRIV_ARGS="--privileged"
if [[ "$CLUSTER" == "spur" ]]; then
    PRIV_ARGS="--group-add video --group-add render --cap-add IPC_LOCK --cap-add SYS_PTRACE"
fi
DOCKER_COMMON="$DOCKER_LIFECYCLE --network host --ipc host --shm-size 32g $PRIV_ARGS \
--security-opt seccomp=unconfined \
--device /dev/kfd --device /dev/dri --device /dev/infiniband \
$HF_CACHE_MOUNT -v $HOME:/host_home $CHECKOUT_DOCKER_ARGS"
# Optional extra docker args (e.g. bind-mounting a locally-built lib for
# validation). Empty by default so the docker argv is byte-identical otherwise.
[[ -n "${EXTRA_DOCKER_ARGS:-}" ]] && DOCKER_COMMON="$DOCKER_COMMON ${EXTRA_DOCKER_ARGS}"

# Spur compute nodes run prolog/epilog hooks that reap any container not tagged
# with the owning job, so an untagged server is SIGKILLed (rc=137) seconds after
# it starts. Single-quoted so the literal $SPUR_JOB_ID survives into the
# generated per-role script and expands on the compute node, where the job
# environment actually defines it.
if [[ "$CLUSTER" == "spur" ]]; then
    DOCKER_COMMON="$DOCKER_COMMON "'--label spur_job_id=$SPUR_JOB_ID'
fi

# Per-role wide-EP docker env (MORI dispatch-token tuning etc.). Empty for EP<=8
# recipes; carries its own leading space so an empty value leaves the docker argv
# byte-identical (no stray double space).
PENV_ARG=""; [[ -n "$PENV" ]] && PENV_ARG=" $PENV"
DENV_ARG=""; [[ -n "$DENV" ]] && DENV_ARG=" $DENV"

# Pin the torch-dist rendezvous port for single-node engines. Without
# --nccl-port, get_free_port() binds port 0, closes the socket, and rank 0
# re-binds the same number later for the TCPStore; anything handed that port in
# between makes rank 0 die with EADDRINUSE. It reproduces rather than being a
# lottery, since the kernel walks its ephemeral range in order.
#
# Only single-node engines need this -- a multi-node engine gets
# --dist-init-addr, which _resolve_dist_init_method() prefers over the port.
# The value is the recipe's own per-role port +1000, which clears the server
# port and stays under the 32768 ephemeral floor. These recipes place at most
# one single-node engine per node, so two engines cannot collide.
#
# Pinning is safe here because these recipes only emit attention DP
# (--attn-dp-size), never --dp-size replicas, and the attention-DP path gives
# every DP rank the same nccl port. launch_dp_schedulers(), which needs a
# distinct port per worker, is never reached by these recipes.
PNCCL_ARG=""
DNCCL_ARG=""
if [[ "$CLUSTER" == "spur" ]]; then
    PNCCL_ARG=" --nccl-port $((PPORT + 1000))"
    DNCCL_ARG=" --nccl-port $((DPORT + 1000))"
fi
# Per-role NCCL IB/socket policy (spur only; empty under slurm, so the argv
# there is unchanged). Appended after $PENV/$DENV so docker's last-wins applies.
PENV_ARG="$PENV_ARG$SPUR_PNCCL"
DENV_ARG="$DENV_ARG$SPUR_DNCCL"

# ---------------------------------------------------------------------------
# Write per-role scripts that srun dispatches to each compute node.
# ---------------------------------------------------------------------------
# These are UNQUOTED `<<EOF` heredocs, so $MORI_ENV/$DSV4_ENV_STR/$COMMON_FLAGS/
# $IMAGE expand now (at generation). model_flags.sh and model_paths.sh are
# sourced at runtime, so the `${MODEL_ENV_ARGS[@]}` / `${MODEL_SERVER_ARGS[@]}` /
# `$MODEL_PATH` refs are backslash-escaped to survive into the script and expand
# after `source`. For DSV4 those arrays are empty and $DSV4_ENV_STR is
# set, so the resulting docker argv is byte-identical to the pre-Kimi launcher.
cat > "$WORKDIR/install_checkout_sglang.sh" <<'EOF'
#!/bin/bash
set -euo pipefail

case "${SGLANG_USE_CHECKOUT_RUNTIME:-1}" in
  0|false|False|FALSE|no|No|NO|off|Off|OFF)
    echo "[checkout-sglang] disabled; using image-baked sglang"
    exit 0
    ;;
esac

CHECKOUT_SRC="${CHECKOUT_SRC:-/sglang-checkout}"
RUNTIME_CHECKOUT="${RUNTIME_CHECKOUT:-/tmp/sglang-checkout-runtime}"

if [[ ! -f "$CHECKOUT_SRC/python/sglang/version.py" ]]; then
  echo "[checkout-sglang] ERROR: invalid checkout mount: $CHECKOUT_SRC" >&2
  exit 1
fi

echo "[checkout-sglang] reinstalling sglang from $CHECKOUT_SRC"
rm -rf "$RUNTIME_CHECKOUT"
mkdir -p "$RUNTIME_CHECKOUT"
# tar exits 1 for warnings -- notably "file changed as we read it", which NFS
# attribute caching raises spuriously on a tree nothing is writing (seen on the
# pit2 shared-NFS checkout). Only 2+ is a real error, and the extracting tar
# must still succeed outright. Without this, set -o pipefail aborts the install
# on a warning and the server container exits before it ever starts.
set +e
tar --exclude='__pycache__' --exclude='*.pyc' \
  -C "$CHECKOUT_SRC" -cf - . | tar -C "$RUNTIME_CHECKOUT" -xf -
_tar_rc=("${PIPESTATUS[@]}")
set -e
if (( _tar_rc[0] > 1 || _tar_rc[1] != 0 )); then
  echo "[checkout-sglang] ERROR: staging tar failed (create=${_tar_rc[0]} extract=${_tar_rc[1]})" >&2
  exit 1
fi

# When the stage leaves out .git, copy the runner's own (minus config, which the
# stage never carried) to local disk: git straight on NFS is too slow, version
# resolution takes ~37 s against setuptools-scm's 40 s timeout.
if [[ -n "${SGLANG_CHECKOUT_GIT:-}" ]]; then
  if [[ ! -f "$SGLANG_CHECKOUT_GIT/HEAD" ]]; then
    echo "[checkout-sglang] ERROR: no git metadata at $SGLANG_CHECKOUT_GIT" >&2
    exit 1
  fi
  rm -rf "$RUNTIME_CHECKOUT/.git"
  cp -r "$SGLANG_CHECKOUT_GIT" "$RUNTIME_CHECKOUT/.git"
  rm -f "$RUNTIME_CHECKOUT/.git/config"
fi

git config --global --add safe.directory "$RUNTIME_CHECKOUT" || true
if [[ -n "${SGLANG_CHECKOUT_SHA:-}" ]]; then
  _git_sha="$(git -C "$RUNTIME_CHECKOUT" rev-parse HEAD)"
  if [[ "$_git_sha" != "$SGLANG_CHECKOUT_SHA" ]]; then
    echo "[checkout-sglang] ERROR: git HEAD $_git_sha != staged $SGLANG_CHECKOUT_SHA" >&2
    exit 1
  fi
fi

# The ROCm pyproject variant is the one used by AMD CI. Mutate only the private
# /tmp copy so prefill/decode/bench never race on the read-only checkout mount.
rm -f "$RUNTIME_CHECKOUT/python/pyproject.toml"
cp "$RUNTIME_CHECKOUT/python/pyproject_other.toml" "$RUNTIME_CHECKOUT/python/pyproject.toml"
for f in README.md LICENSE; do
  if [[ -f "$RUNTIME_CHECKOUT/$f" && ! -e "$RUNTIME_CHECKOUT/python/$f" ]]; then
    cp "$RUNTIME_CHECKOUT/$f" "$RUNTIME_CHECKOUT/python/$f"
  fi
done

python3 -m pip uninstall -y sglang || true
# Install with runtime_base (the torch-free deps) instead of --no-deps: the
# image can predate a dependency the checkout imports (blake3 from #47120
# failed every 11-05 job on image 20261104). pip's default only-if-needed
# strategy leaves already-satisfied packages, including torch/aiter, alone.
python3 -m pip install --no-build-isolation -e "$RUNTIME_CHECKOUT/python[runtime_base]"

export RUNTIME_CHECKOUT
export PYTHONPATH="$RUNTIME_CHECKOUT/python:${PYTHONPATH:-}"
python3 - <<'PY'
import importlib.metadata
import os
import subprocess
import sglang

checkout = os.environ["RUNTIME_CHECKOUT"]
expected = os.path.realpath(os.path.join(checkout, "python", "sglang")) + os.sep
actual = os.path.realpath(os.path.dirname(sglang.__file__)) + os.sep
try:
    sha = subprocess.check_output(
        ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
    ).strip()
except Exception:
    sha = os.environ.get("SGLANG_CHECKOUT_SHA", "unknown")

print(f"[checkout-sglang] sha={sha}")
print(f"[checkout-sglang] sglang_file={sglang.__file__}")
print(f"[checkout-sglang] sglang_version={importlib.metadata.version('sglang')}")
if not actual.startswith(expected):
    raise SystemExit(f"sglang did not import from checkout: {sglang.__file__}")
PY
EOF

# Pre-populate the HuggingFace dynamic-module cache.
#
# transformers copies a trust_remote_code checkpoint's .py files into
# HF_MODULES_CACHE and then imports them. The copy is a plain shutil.copy,
# which truncates the destination before writing, and every scheduler on the
# node does it concurrently against one cache. A scheduler that imports while
# another is mid-copy sees a partial module and dies on a class that is
# plainly there:
#
#   AttributeError: module 'transformers_modules...tokenization_kimi'
#   has no attribute 'TikTokenTokenizer'
#
# On Kimi-K2.6 EP16 that took down two ranks of sixteen during init. Doing it
# once here, before launch_server starts, leaves the schedulers nothing to
# copy: transformers guards the copy with filecmp, so a cache that is already
# correct turns every later call into a read. Measured on the Kimi checkpoint
# with 16 concurrent loaders over 5 trials: 10 copies from a cold cache, 0
# after this script has run.
#
# Best effort. A failure here is not fatal -- the schedulers still do their own
# load and will report a real problem with their own traceback.
cat > "$WORKDIR/warm_remote_code.sh" <<'EOF'
#!/bin/bash
# Never abort the server on a warm-up failure.
set -uo pipefail

if [[ -z "${WARM_MODEL_PATHS:-}" ]]; then
  exit 0
fi

python3 - <<'PY' || echo "[warm-remote-code] skipped (non-fatal)"
import json
import os

paths = [p for p in os.environ.get("WARM_MODEL_PATHS", "").split(":") if p]

try:
    # The function that does the copying, so it is the one to pre-run. Warming
    # the class instead would also import it, which can fail on a checkpoint
    # that ships modules the installed transformers cannot import -- a copy
    # that succeeded would still be reported as an error.
    from transformers.dynamic_module_utils import get_cached_module_file
except Exception as e:
    print(f"[warm-remote-code] transformers unavailable: {e}")
    raise SystemExit(0)

# auto_map lives in more than one file: the model classes are in config.json,
# while the tokenizer and processor declare their own in tokenizer_config.json
# and preprocessor_config.json. Kimi-K2.6 raced on the tokenizer, reached
# through the processor's entry.
CONFIGS = (
    "config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
)

warmed = missing = 0
for path in paths:
    done = set()
    for name in CONFIGS:
        try:
            with open(os.path.join(path, name)) as f:
                auto_map = json.load(f).get("auto_map") or {}
        except (OSError, ValueError):
            continue
        for ref in auto_map.values():
            for one in ref if isinstance(ref, (list, tuple)) else [ref]:
                # "repo--module.Class" resolves against a different repo; leave
                # those to the normal path rather than guessing where it lives.
                if not one or "--" in one:
                    continue
                module_file = one.rsplit(".", 1)[0] + ".py"
                if not os.path.exists(os.path.join(path, module_file)):
                    # A checkpoint can list auto_map entries whose source is
                    # not shipped -- Kimi-K2.6 still points at K2.5 files.
                    # Nothing to warm, and not a problem.
                    missing += 1
                    continue
                if module_file in done:
                    continue
                done.add(module_file)
                try:
                    get_cached_module_file(path, module_file)
                    warmed += 1
                except Exception as e:
                    print(f"[warm-remote-code] could not pre-load {module_file}: {e}")

print(
    f"[warm-remote-code] warmed {warmed} module(s) from {len(paths)} path(s)"
    + (f"; {missing} auto_map entr(ies) had no source file" if missing else "")
)
PY
EOF

cat > "$WORKDIR/install_checkout_router.sh" <<'EOF'
#!/bin/bash
set -euo pipefail

case "${SGLANG_USE_CHECKOUT_RUNTIME:-1}" in
  0|false|False|FALSE|no|No|NO|off|Off|OFF)
    echo "[checkout-router] disabled; using image-baked sgl-router"
    if ! command -v sgl-router >/dev/null; then
      echo "[checkout-router] ERROR: no sgl-router in the image" >&2
      exit 1
    fi
    echo "[checkout-router] sgl_router=$(command -v sgl-router) $(sgl-router --version)"
    exit 0
    ;;
esac

RUNTIME_CHECKOUT="${RUNTIME_CHECKOUT:-/tmp/sglang-checkout-runtime}"
ROUTER_SRC="$RUNTIME_CHECKOUT/sgl-router"
TARGET_DIR=/tmp/sgl-router-target

if [[ ! -f "$ROUTER_SRC/Cargo.toml" ]]; then
  echo "[checkout-router] ERROR: invalid router checkout: $ROUTER_SRC" >&2
  exit 1
fi

echo "[checkout-router] building sgl-router from $ROUTER_SRC"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
(
  cd "$ROUTER_SRC"
  rustup toolchain install
  CARGO_TARGET_DIR="$TARGET_DIR" cargo build --locked --release --bin sgl-router
)
install -m 0755 "$TARGET_DIR/release/sgl-router" /usr/local/bin/sgl-router
echo "[checkout-router] sgl_router=$(command -v sgl-router) $(sgl-router --version)"
EOF

if (( PN_PER > 1 || DN_PER > 1 )); then
  # Wide-EP path: an engine spans >1 node. Entry scripts add torch-dist
  # rendezvous args from NODE_RANK/NNODES/DIST_ADDR; launch scripts take the
  # per-node rank as $1..$3 and forward it into the container. Only reached when
  # a recipe sets TP>GPUS_PER_NODE, so EP<=8 recipes never take this branch.
  cat > "$WORKDIR/prefill_entry.sh" <<EOF
#!/bin/bash
set -euo pipefail
CIDIR=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}
source "\$CIDIR/model_flags.sh"
source "\$CIDIR/model_paths.sh"
bash "\$CIDIR/install_checkout_sglang.sh"
if [[ "\${SGLANG_USE_CHECKOUT_RUNTIME:-1}" != "0" ]]; then
  export PYTHONPATH=/tmp/sglang-checkout-runtime/python:\${PYTHONPATH:-}
fi
bash "\$CIDIR/warm_remote_code.sh"
DIST_ARGS=""
if [[ "\${NNODES:-1}" != "1" ]]; then
  DIST_ARGS="--nnodes \$NNODES --node-rank \$NODE_RANK --dist-init-addr \$DIST_ADDR:\${DIST_PORT:-29500}"
else
  # Single-node engine: no --dist-init-addr, so the rendezvous port is the one
  # sglang would otherwise pick with get_free_port(). Pin it. Empty on slurm.
  DIST_ARGS="$PNCCL_ARG"
fi
exec python3 -m sglang.launch_server \
  --model-path \$MODEL_PATH --host 0.0.0.0 --port $PPORT \
  $PREFILL_COMMON_FLAGS "\${MODEL_SERVER_ARGS[@]}" \$DIST_ARGS \
  --disaggregation-mode prefill --disaggregation-bootstrap-port $PBOOT
EOF

  cat > "$WORKDIR/decode_entry.sh" <<EOF
#!/bin/bash
set -euo pipefail
CIDIR=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}
source "\$CIDIR/model_flags.sh"
source "\$CIDIR/model_paths.sh"
bash "\$CIDIR/install_checkout_sglang.sh"
if [[ "\${SGLANG_USE_CHECKOUT_RUNTIME:-1}" != "0" ]]; then
  export PYTHONPATH=/tmp/sglang-checkout-runtime/python:\${PYTHONPATH:-}
fi
bash "\$CIDIR/warm_remote_code.sh"
DIST_ARGS=""
if [[ "\${NNODES:-1}" != "1" ]]; then
  DIST_ARGS="--nnodes \$NNODES --node-rank \$NODE_RANK --dist-init-addr \$DIST_ADDR:\${DIST_PORT:-29500}"
else
  # Single-node engine: no --dist-init-addr, so the rendezvous port is the one
  # sglang would otherwise pick with get_free_port(). Pin it. Empty on slurm.
  DIST_ARGS="$DNCCL_ARG"
fi
exec python3 -m sglang.launch_server \
  --model-path \$MODEL_PATH --host 0.0.0.0 --port $DPORT \
  $DECODE_COMMON_FLAGS "\${MODEL_SERVER_ARGS[@]}" \$DIST_ARGS \
  --disaggregation-mode decode --disaggregation-bootstrap-port $DBOOT
EOF

  cat > "$WORKDIR/prefill.sh" <<EOF
#!/bin/bash
source "$WORKDIR/model_flags.sh"
source "$WORKDIR/ionic_mounts.sh"
NODE_RANK="\${1:-0}"; NNODES="\${2:-1}"; DIST_ADDR="\${3:-}"
docker rm -f mi355x_prefill 2>/dev/null || true
docker run $DOCKER_COMMON --name mi355x_prefill \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e NODE_RANK="\$NODE_RANK" -e NNODES="\$NNODES" -e DIST_ADDR="\$DIST_ADDR" -e DIST_PORT=${DIST_PORT} \
  "\${IONIC_MOUNTS[@]}" \
  $MORI_ENV $DSV4_ENV_STR$PENV_ARG "\${MODEL_ENV_ARGS[@]}" \
  $IMAGE bash /host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}/prefill_entry.sh
EOF

  cat > "$WORKDIR/decode.sh" <<EOF
#!/bin/bash
source "$WORKDIR/model_flags.sh"
source "$WORKDIR/ionic_mounts.sh"
NODE_RANK="\${1:-0}"; NNODES="\${2:-1}"; DIST_ADDR="\${3:-}"
docker rm -f mi355x_decode 2>/dev/null || true
docker run $DOCKER_COMMON --name mi355x_decode \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e NODE_RANK="\$NODE_RANK" -e NNODES="\$NNODES" -e DIST_ADDR="\$DIST_ADDR" -e DIST_PORT=${DIST_PORT} \
  "\${IONIC_MOUNTS[@]}" \
  $MORI_ENV $DSV4_ENV_STR$DENV_ARG "\${MODEL_ENV_ARGS[@]}" \
  $IMAGE bash /host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}/decode_entry.sh
EOF

else
  # Single-node-per-engine path (all EP<=8 recipes): byte-identical to the
  # pre-wide launcher. No NODE_RANK/NNODES/DIST_* plumbing is emitted.
  cat > "$WORKDIR/prefill_entry.sh" <<EOF
#!/bin/bash
set -euo pipefail
CIDIR=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}
source "\$CIDIR/model_flags.sh"
source "\$CIDIR/model_paths.sh"
bash "\$CIDIR/install_checkout_sglang.sh"
if [[ "\${SGLANG_USE_CHECKOUT_RUNTIME:-1}" != "0" ]]; then
  export PYTHONPATH=/tmp/sglang-checkout-runtime/python:\${PYTHONPATH:-}
fi
bash "\$CIDIR/warm_remote_code.sh"
exec python3 -m sglang.launch_server \
  --model-path \$MODEL_PATH --host 0.0.0.0 --port $PPORT \
  $PREFILL_COMMON_FLAGS "\${MODEL_SERVER_ARGS[@]}" \
  --disaggregation-mode prefill --disaggregation-bootstrap-port $PBOOT$PNCCL_ARG
EOF

  cat > "$WORKDIR/decode_entry.sh" <<EOF
#!/bin/bash
set -euo pipefail
CIDIR=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}
source "\$CIDIR/model_flags.sh"
source "\$CIDIR/model_paths.sh"
bash "\$CIDIR/install_checkout_sglang.sh"
if [[ "\${SGLANG_USE_CHECKOUT_RUNTIME:-1}" != "0" ]]; then
  export PYTHONPATH=/tmp/sglang-checkout-runtime/python:\${PYTHONPATH:-}
fi
bash "\$CIDIR/warm_remote_code.sh"
exec python3 -m sglang.launch_server \
  --model-path \$MODEL_PATH --host 0.0.0.0 --port $DPORT \
  $DECODE_COMMON_FLAGS "\${MODEL_SERVER_ARGS[@]}" \
  --disaggregation-mode decode --disaggregation-bootstrap-port $DBOOT$DNCCL_ARG
EOF

  cat > "$WORKDIR/prefill.sh" <<EOF
#!/bin/bash
source "$WORKDIR/model_flags.sh"
source "$WORKDIR/ionic_mounts.sh"
docker rm -f mi355x_prefill 2>/dev/null || true
docker run $DOCKER_COMMON "\${IONIC_MOUNTS[@]}" --name mi355x_prefill \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $MORI_ENV $DSV4_ENV_STR$PENV_ARG "\${MODEL_ENV_ARGS[@]}" \
  $IMAGE bash /host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}/prefill_entry.sh
EOF

  cat > "$WORKDIR/decode.sh" <<EOF
#!/bin/bash
source "$WORKDIR/model_flags.sh"
source "$WORKDIR/ionic_mounts.sh"
docker rm -f mi355x_decode 2>/dev/null || true
docker run $DOCKER_COMMON "\${IONIC_MOUNTS[@]}" --name mi355x_decode \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $MORI_ENV $DSV4_ENV_STR$DENV_ARG "\${MODEL_ENV_ARGS[@]}" \
  $IMAGE bash /host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}/decode_entry.sh
EOF
fi

# Probe payload + validator (separate files to avoid quoting inside the
# bench.sh `bash -lc '...'` block). One real request exercises the full
# prefill->decode KV handoff before we commit to the whole sweep.
cat > "$WORKDIR/probe.json" <<'JSON'
{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}}
JSON
cat > "$WORKDIR/assert_nonempty.py" <<'PY'
import sys, json
d = json.load(sys.stdin)
t = d.get("text", "") if isinstance(d, dict) else ""
if not (t and t.strip()):
    print("[probe] empty/invalid output:", str(d)[:200])
    sys.exit(1)
print("[probe] ok:", t[:80].replace("\n", " "))
PY

# Prefill health-wait + router worker URLs. For PW=1 this is a single prefill
# endpoint; for PW>1 it iterates the comma-separated engine node0 IPs in PCSV
# ($3), health-waits each, and passes every engine to the router so it fans
# requests across all prefill engines.
#
# sgl-router reads each worker's PD role and bootstrap port from its
# /server_info, and serves only workers whose served model name is --model-id
# (the model path here). The workers tokenize, so the router loads no
# tokenizer. The request timeout is raised from 300s to 1800s for long
# benchmark requests; the stale-request reaper (600s by default) would
# otherwise cut them first.
ROUTER_ARGS="--model-id \"\$MODEL_PATH\" --host 0.0.0.0 --port $LBPORT --no-tokenizer --request-timeout-secs 1800 --stale-request-timeout-secs 1800 --disable-circuit-breaker"
if (( PW > 1 )); then
  PREFILL_WAIT_ROUTER="    IFS=',' read -ra PIPS <<< \"\${PCSV:-\$PIP}\"
    PREFILL_URLS=\"\"
    for pip in \"\${PIPS[@]}\"; do
      echo \"[wait] prefill \$pip\"; for i in \$(seq 1 600); do curl -sf http://\$pip:$PPORT/health >/dev/null && break; sleep 5; done
      PREFILL_URLS=\"\$PREFILL_URLS http://\$pip:$PPORT\"
    done
    echo \"[wait] decode\";  for i in \$(seq 1 600); do curl -sf http://\$DIP:$DPORT/health >/dev/null && break; sleep 5; done
    sgl-router \\
      --worker-urls \$PREFILL_URLS http://\$DIP:$DPORT \\
      $ROUTER_ARGS &"
else
  PREFILL_WAIT_ROUTER="    echo \"[wait] prefill\"; for i in \$(seq 1 600); do curl -sf http://\$PIP:$PPORT/health >/dev/null && break; sleep 5; done
    echo \"[wait] decode\";  for i in \$(seq 1 600); do curl -sf http://\$DIP:$DPORT/health >/dev/null && break; sleep 5; done
    sgl-router --worker-urls http://\$PIP:$PPORT http://\$DIP:$DPORT $ROUTER_ARGS &"
fi

# Bench script runs on the prefill node; \$PIP/\$DIP injected at srun time.
cat > "$WORKDIR/bench.sh" <<EOF
#!/bin/bash
set -e
PIP=\$1; DIP=\$2; PCSV=\${3:-\$PIP}
source "$WORKDIR/ionic_mounts.sh"
docker rm -f mi355x_bench 2>/dev/null || true
docker run $DOCKER_COMMON "\${IONIC_MOUNTS[@]}" --name mi355x_bench \
  -e PIP=\$PIP -e DIP=\$DIP -e PCSV=\$PCSV \
  $IMAGE bash -lc '
    CIDIR=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}
    source \$CIDIR/model_paths.sh
    bash \$CIDIR/install_checkout_sglang.sh
    if [ "\${SGLANG_USE_CHECKOUT_RUNTIME:-1}" != "0" ]; then
      export PYTHONPATH=/tmp/sglang-checkout-runtime/python:\${PYTHONPATH:-}
    else
      export PYTHONPATH=/sgl-workspace/sglang/python:\${PYTHONPATH:-}
    fi
    bash \$CIDIR/install_checkout_router.sh
$PREFILL_WAIT_ROUTER
    for i in \$(seq 1 30); do curl -sf http://127.0.0.1:$LBPORT/readiness >/dev/null && break; sleep 2; done
    echo "[probe] PD end-to-end check via LB"
    curl -sf -X POST http://127.0.0.1:$LBPORT/generate \
      -H "content-type: application/json" -d @\$CIDIR/probe.json > \$CIDIR/probe_out.json \
      || { echo "[probe] request failed -- PD path not serving; aborting before sweep"; exit 1; }
    python3 \$CIDIR/assert_nonempty.py < \$CIDIR/probe_out.json \
      || { echo "[probe] empty/invalid generation; aborting before sweep"; exit 1; }
    # Correctness gate runs BEFORE the perf sweep: if the model is wrong there
    # is no point spending ~15min measuring how fast it is wrong, so a failure
    # here exits immediately and the sweep never runs.
    if [ "$ACC_ENABLED" = "1" ]; then
      echo "=== GSM8K accuracy gate (num_questions=$ACC_NQ shots=$ACC_SHOTS) ==="
      DP_ARG=""
      [ -s \$CIDIR/gsm8k_test.jsonl ] && DP_ARG="--data-path \$CIDIR/gsm8k_test.jsonl"
      python3 -m sglang.test.few_shot_gsm8k \
        --num-shots $ACC_SHOTS --num-questions $ACC_NQ --parallel $MAXREQ \
        --max-new-tokens 512 --host 127.0.0.1 --port $LBPORT \
        \$DP_ARG 2>&1 | tee \$CIDIR/gsm8k.log
      ACC=\$(grep -oE "Accuracy: [0-9.]+" \$CIDIR/gsm8k.log | tail -1 | cut -d" " -f2)
      [ -n "\$ACC" ] || { echo "[gsm8k] could not parse accuracy from harness output"; exit 1; }
      python3 \$CIDIR/check_acc.py "\$ACC" "$ACC_THR" || { echo "[gsm8k] accuracy below threshold -- failing before sweep"; exit 1; }
    fi
    for C in ${CONCS//,/ }; do
      echo "=== concurrency=\$C ==="
      OUT=/host_home/.mi355x_ci/${MATRIX_CONFIG_NAME}/raw_conc\${C}.json
      rm -f \$OUT
      python3 -m sglang.benchmark.server_traffic --backend sglang \
        --host 127.0.0.1 --port $LBPORT --model \$MODEL_PATH \
        --dataset-name random --random-input-len $ISL --random-output-len $OSL \
        --random-range-ratio $RRR --max-concurrency \$C \
        --num-prompts \$((C*$NPF)) --warmup-requests \$C \
        --output-file \$OUT || true
    done
  '
EOF
chmod +x "$WORKDIR"/*.sh

# ---------------------------------------------------------------------------
# Orchestration drive (runs inside the salloc allocation on the login node).
# ---------------------------------------------------------------------------
# drive.sh splits the allocation into the first PW nodes (prefill) and the next
# DW nodes (decode), launches one server per node, then benches. For 1P1D
# (PW=DW=1) this is exactly prefill-on-node-A / decode-on-node-B. Larger PW/DW
# reserve 2P2D / 1P3D / 3P1D: all servers come up, but the load balancer and
# bench still target the first prefill + first decode (multi-P/D fan-out is the
# remaining LB piece), so a >1 topology logs an explicit NOTE rather than
# silently producing partial-coverage numbers.
cat > "$WORKDIR/drive.sh" <<'DRIVE'
#!/bin/bash
set -x
WORKDIR="$1"; PW="${2:-1}"; DW="${3:-1}"; PN_PER="${4:-1}"; DN_PER="${5:-1}"; DIST_NIC="${6:-}"
# Interface resolve_ip() falls back to when the recipe names no dist NIC (every
# EP<=8 recipe). Empty on Slurm, where drive.sh runs on the login node and never
# resolves a node it is running on; set on Spur, where it runs on an allocated
# node and that node's own name resolves to 127.0.1.1 via Ubuntu's stock
# /etc/hosts -- useless as an address to advertise to the other engine.
ADDR_NIC="${7:-}"
# Scheduler seam (see the CLUSTER block at the top of launch_mi355x.sh). Slurm
# hands out a bracket-compressed hostlist that only `scontrol show hostnames`
# can expand, and srun inherits the allocation from the environment. Spur's
# nodelist env var is already comma-expanded, has no `show hostnames`, and its
# `srun --overlap` requires an explicit --jobid.
CLUSTER="${CLUSTER:-slurm}"
if [[ "$CLUSTER" == "spur" ]]; then
  SRUN=(srun --jobid="$SPUR_JOB_ID" --overlap)
  sched_hostnames() { tr ',' '\n' <<< "$SPUR_JOB_NODELIST" | sed '/^$/d'; }
else
  SRUN=(srun --overlap)
  sched_hostnames() { scontrol show hostnames "$SLURM_JOB_NODELIST"; }
fi
mapfile -t NODES < <(sched_hostnames)
# Dispatch one long-running, log-producing step to a node.
#
# Spur allocates a pty for every --overlap step. drive.sh runs the servers and
# the bench as BACKGROUND subshells, and a background process group writing
# through that pty is stopped by SIGTTOU -- the step then dies (marker rc=137)
# and everything it printed after the first few bytes is lost, which is why a
# failing leg used to leave a log containing nothing but the srun banner. Having
# srun write the file itself keeps the step's output off the pty entirely.
# Slurm has no pty here, so it keeps the original shell redirect.
srun_log() {  # srun_log <logfile> <node> <cmd...>
  local log="$1" node="$2"; shift 2
  # On spur drive.sh runs on one of the allocated nodes, so a dispatch to that
  # node would be srun exec-ing into its own job -- the one spur case that has
  # repeatedly misbehaved. Run it directly instead; the result is identical and
  # it removes a whole class of scheduler interaction.
  if [[ "$CLUSTER" == "spur" && "$node" == "$(hostname)" ]]; then
    "$@" > "$log" 2>&1
    return
  fi
  "${SRUN[@]}" -N1 --nodelist="$node" "$@" > "$log" 2>&1
}

srun_local_or_step() {  # same rule, for short commands whose output we capture
  local node="$1"; shift
  if [[ "$CLUSTER" == "spur" && "$node" == "$(hostname)" ]]; then
    "$@"
    return
  fi
  "${SRUN[@]}" -N1 --nodelist="$node" "$@"
}

# --- spur: containers are detached, liveness comes from dockerd ---------------
# Spur cannot host a long-lived process in a job step, so on spur the servers
# and the bench run as DETACHED containers and these helpers derive the same
# server_exit_*/bench_exit markers the monitor loop already consumes -- from
# real container state rather than from srun's status. Every srun issued here is
# a sub-second foreground command, which is the part of spur that behaves.
declare -A SPUR_SEEN=()   # container -> 1 once observed running, so a container
                          # that has not started yet is not mistaken for a crash
declare -A SPUR_ABSENT=() # container -> consecutive polls that found it gone
SPUR_SERVERS=()           # "role:node:container"
SPUR_POLLS=0
SPUR_ABSENT_LIMIT=3       # polls (10s apart) before "gone" is believed

container_state() {  # <node> <name> -> "running" | "<exit code>" | absent | unknown
  # The obvious `docker inspect | tail -1` cannot be trusted on spur. drive.sh
  # runs on one allocated node, so every poll of a container on the OTHER node
  # is an `srun --overlap` step, and those intermittently fail to spawn
  # ("step command failed to spawn: Permission denied (os error 13)"). A failed
  # step and a genuinely absent container are the same observation -- nonzero
  # exit, empty stdout -- so one flaky poll was enough to declare a healthy
  # server dead. Observed on dsv4flash-fp8-1k1k-1p1d: prefill marked
  # "rc=missing" while `docker ps` on that node still showed it Up.
  #
  # The __ok__ sentinel is emitted only if the remote command actually ran, so a
  # dispatch failure is reported as "unknown" and the caller ignores it rather
  # than counting it as evidence.
  local out
  out="$(srun_local_or_step "$1" bash -c \
      "docker inspect -f '{{if .State.Running}}running{{else}}{{.State.ExitCode}}{{end}}' $2 2>/dev/null || echo absent; echo __ok__" \
      2>/dev/null | tr -d '\r')"
  [[ "$out" == *__ok__* ]] || { echo unknown; return; }
  grep -vxE '__ok__|' <<< "$out" | tail -1
}

container_log() {  # <node> <name> <logfile>
  # Fetch to a temp file and never let a failed fetch shrink the log: the same
  # flaky step that produced the false "missing" also truncated the 5-line
  # prefill log to 0 bytes, destroying the only evidence of what happened.
  local tmp="$3.fetch"
  # `docker logs` writes the container's stdout and stderr to its own stdout and
  # stderr, so merge them on the target host -- hence bash -c rather than passing
  # `docker logs` straight through. Without it only the remote branch of
  # srun_local_or_step kept stderr; the local branch runs docker directly and the
  # 2>/dev/null below swallowed it. Every sglang scheduler line goes to stderr and
  # only uvicorn's access log goes to stdout, so the engine sitting on the node
  # that runs drive.sh -- always decode node 0 -- logged nothing but
  # "POST /generate 200 OK" for the whole run, with no trace of the crash that
  # ended it. Visible in 2p1d-ep16, where decode node 1 is fetched remotely and
  # has the full log while node 0 has none of it. The outer 2>/dev/null still
  # drops srun's own dispatch noise.
  srun_local_or_step "$1" bash -c "docker logs $2 2>&1" > "$tmp" 2>/dev/null || true
  # Publish in place (truncate + rewrite the SAME inode), never by renaming over
  # the target. drive.sh keeps a `tail -F` on bench.log, and swapping the inode
  # every 10s made tail reopen and re-emit the whole file each poll -- the
  # driver log reached 177 MB and legs took 2 h instead of 36 min.
  if [[ -s "$tmp" || ! -f "$3" ]]; then cat "$tmp" > "$3"; fi
  rm -f "$tmp"
}

spur_rm() {  # <node> <container...> -- remove, retrying past a flaky dispatch
  local n="$1"; shift
  local i
  for i in 1 2 3; do
    srun_local_or_step "$n" bash -c "docker rm -f $* >/dev/null 2>&1; echo __ok__" \
      2>/dev/null | grep -q __ok__ && return 0
    sleep 3
  done
  return 1
}

# Refresh one container's log and write its marker once it is no longer running.
spur_track() {  # <node> <name> <logfile> <markerfile> <marker prefix>
  local node="$1" name="$2" log="$3" marker="$4" label="$5" st
  container_log "$node" "$name" "$log"
  st="$(container_state "$node" "$name")"
  if [[ "$st" == "running" ]]; then
    SPUR_SEEN["$name"]=1
    SPUR_ABSENT["$name"]=0
    return
  fi
  # A step that never ran says nothing about the container.
  [[ "$st" == "unknown" ]] && return
  if [[ "$st" == "absent" || -z "$st" ]]; then
    # Not created yet, or one poll that came back empty. Only a container that
    # is absent on SPUR_ABSENT_LIMIT polls in a row is treated as a crash, so
    # neither a slow `docker run -d` nor a single flaky poll ends the leg.
    SPUR_ABSENT["$name"]=$(( ${SPUR_ABSENT[$name]:-0} + 1 ))
    if [[ -z "${SPUR_SEEN[$name]:-}" && "$SPUR_POLLS" -lt 6 ]]; then return; fi
    [[ "${SPUR_ABSENT[$name]}" -lt "$SPUR_ABSENT_LIMIT" ]] && return
    st="missing"
  fi
  echo "$label rc=$st" > "$marker"
}

spur_refresh_markers() {
  local entry role node cname st
  SPUR_POLLS=$((SPUR_POLLS + 1))
  for entry in "${SPUR_SERVERS[@]}"; do
    IFS=: read -r role node cname <<< "$entry"
    [[ -f "$WORKDIR/server_exit_${role}_${node}" ]] && continue
    spur_track "$node" "$cname" "$WORKDIR/${role}_${node}.log" \
               "$WORKDIR/server_exit_${role}_${node}" "$role@$node"
  done
  # The bench marker holds a bare exit code, not the "role@node rc=" form.
  container_log "$PNODE" mi355x_bench "$WORKDIR/bench.log"
  st="$(container_state "$PNODE" mi355x_bench)"
  if [[ "$st" == "running" ]]; then
    SPUR_SEEN[mi355x_bench]=1
    SPUR_ABSENT[mi355x_bench]=0
  elif [[ "$st" == "unknown" ]]; then
    :
  elif [[ "$st" == "absent" || -z "$st" ]]; then
    SPUR_ABSENT[mi355x_bench]=$(( ${SPUR_ABSENT[mi355x_bench]:-0} + 1 ))
    if [[ -n "${SPUR_SEEN[mi355x_bench]:-}" \
          && "${SPUR_ABSENT[mi355x_bench]}" -ge "$SPUR_ABSENT_LIMIT" ]]; then
      echo 1 > "$WORKDIR/bench_exit"
    fi
  else
    echo "$st" > "$WORKDIR/bench_exit"
  fi
}
# Resolve a node's IP. When a cross-node dist NIC is named (wide engines set
# $DIST_NIC to the recipe's dist_socket_ifname), read the address off that
# interface on the node itself -- the multi-node dist-init-addr must be a
# LOCALLY-BINDABLE IP (torch-dist + tokenizer ZMQ bind to it), and a node's
# forward DNS can be stale/point at a non-local mgmt alias (observed: a decode
# root whose hostname resolved to an unpingable IP, ZMQ bind => "Cannot assign
# requested address"). Fall back to Slurm's NodeAddr, then DNS.
resolve_ip() {
  local n="$1" ip="" addr="" field nic="${DIST_NIC:-$ADDR_NIC}"
  if [[ -n "$nic" ]]; then
    # Go through srun_local_or_step, not a bare srun: on spur drive.sh runs on an
    # allocated node, and resolving its OWN node through `srun --overlap` is the
    # dispatch that has repeatedly misbehaved. Here it did not fail, it HUNG --
    # a leg sat 30 min on `srun ... ip -4 -o addr show eno0` for the node it was
    # already running on, before any container was started. The helper runs it
    # directly in that case. The timeout bounds the genuinely remote call so a
    # wedged step costs 60s and a DNS fallback instead of the whole leg.
    if [[ "$CLUSTER" == "spur" ]]; then
      if [[ "$n" == "$(hostname)" ]]; then
        ip=$(command ip -4 -o addr show "$nic" 2>/dev/null \
               | awk '{print $4}' | cut -d/ -f1 | head -1)
      else
        ip=$(timeout 60 "${SRUN[@]}" -N1 --nodelist="$n" ip -4 -o addr show "$nic" 2>/dev/null \
               | awk '{print $4}' | cut -d/ -f1 | head -1)
      fi
    else
      ip=$("${SRUN[@]}" -N1 --nodelist="$n" ip -4 -o addr show "$nic" 2>/dev/null \
             | awk '{print $4}' | cut -d/ -f1 | head -1)
    fi
  fi
  if [[ -z "$ip" ]]; then
    # Spur's `scontrol show node` does not emit Slurm's NodeAddr= field, so the
    # loop below would just fall through; skip it there and go straight to DNS.
    if [[ "$CLUSTER" != "spur" ]]; then
      for field in $(scontrol show node "$n" -o); do
        case "$field" in
          NodeAddr=*) addr="${field#NodeAddr=}"; break ;;
        esac
      done
    fi
    [[ -n "$addr" ]] || addr="$n"
    read -r ip _ < <(getent ahostsv4 "$addr")
  fi
  # A loopback or empty answer is never a usable advertised address. Fail here
  # rather than let a server bind 127.x (or nothing) and have the peer engine
  # time out connecting to it with no obvious cause. Callers must use
  # `x=$(resolve_ip n) || exit 1` -- the status is visible at the assignment,
  # but an `exit` inside the substitution would only leave the subshell.
  if [[ -z "$ip" ]]; then
    echo "[drive] ERROR: no address found for $n" >&2
    return 1
  fi
  if [[ "$ip" == 127.* ]]; then
    echo "[drive] ERROR: $n resolved to loopback $ip; set ADDR_NIC to a real interface" >&2
    return 1
  fi
  printf '%s\n' "$ip"
}
# SLURM canonicalizes (sorts) SLURM_JOB_NODELIST, so the requested --nodelist
# order is already lost here. To keep a "slow-root" node out of any engine's
# rank0 slot -- e.g. mia1-p01-g20, whose MORI EP bootstrap reaches the connect
# stage ~16s late and loses the hardcoded 10s worker-connect race whenever it is
# rank0 -- push every node named in SLURM_DIST_TAIL to the END of the list. It
# then lands in a trailing decode-worker position, where its late ranks connect
# into the decode root's 30s accept window (harmless). Comma-separated; unmatched
# names ignored; empty (every EP<=8 recipe) => no-op, order unchanged.
if [[ -n "${SLURM_DIST_TAIL:-}" ]]; then
  IFS=',' read -ra _TAIL <<< "$SLURM_DIST_TAIL"
  _HEAD=(); _TL=()
  for n in "${NODES[@]}"; do
    _skip=0; for t in "${_TAIL[@]}"; do [[ "$n" == "$t" ]] && { _skip=1; break; }; done
    if (( _skip )); then _TL+=("$n"); else _HEAD+=("$n"); fi
  done
  NODES=("${_HEAD[@]}" "${_TL[@]}")
  echo "[drive] SLURM_DIST_TAIL=$SLURM_DIST_TAIL -> node order: ${NODES[*]}"
fi
# Each engine may span PN_PER/DN_PER nodes (ceil(TP/GPUs-per-node)); PN_PER=1 for
# EP<=8 so this reduces to the original one-node-per-worker split.
PN_TOTAL=$((PW * PN_PER)); DN_TOTAL=$((DW * DN_PER))
PNODES=("${NODES[@]:0:PN_TOTAL}")
DNODES=("${NODES[@]:PN_TOTAL:DN_TOTAL}")
PNODE="${PNODES[0]}"; DNODE="${DNODES[0]}"
PIP=$(resolve_ip "$PNODE") || exit 1
DIP=$(resolve_ip "$DNODE") || exit 1
echo "[drive] prefill nodes: ${PNODES[*]} ; decode nodes: ${DNODES[*]}"
echo "[drive] bench targets prefill=$PNODE($PIP) decode=$DNODE($DIP)"
# The node-local HF caches are staged out of band, so a node can be missing a
# checkpoint (never staged, or wiped) or hold a different revision. Resolve the
# snapshot from refs/main on every allocated node and require the same hash on
# all of them; otherwise the first symptom is a health-wait timeout 50 minutes
# later, or prefill and decode silently serving different weights.
source "$WORKDIR/model_dirs.sh"
resolve_snapshot() {  # <cache dir> -> snapshot dir, identical on every node
  local dir="$1" want="" n out _try
  for n in "${NODES[@]}"; do
    # __ok__ separates "the step ran" from a flaky srun dispatch, as in
    # container_state().
    out=""
    for _try in 1 2 3; do
      out="$(srun_local_or_step "$n" bash -c \
          "h=\$(cat $dir/refs/main 2>/dev/null); if [ -n \"\$h\" ] && [ -d $dir/snapshots/\$h ]; then echo hash=\$h; else echo missing; fi; echo __ok__" \
          2>/dev/null | tr -d '\r')"
      [[ "$out" == *__ok__* ]] && break
      out=""
      sleep 2
    done
    if [[ -z "$out" ]]; then
      echo "ERROR: could not check $dir on $n (srun failed 3 times)" >&2
      return 1
    fi
    out="$(sed -n 's/^hash=//p' <<< "$out")"
    if [[ -z "$out" ]]; then
      echo "ERROR: $n has no snapshot of $dir (refs/main or its snapshot dir is missing)" >&2
      return 1
    fi
    if [[ -n "$want" && "$out" != "$want" ]]; then
      echo "ERROR: $n has snapshot $out of $dir, but ${NODES[0]} has $want" >&2
      return 1
    fi
    want="$out"
  done
  printf '%s/snapshots/%s\n' "$dir" "$want"
}
MODEL_PATH=$(resolve_snapshot "$MODEL_DIR") || { echo "ERROR: stage the checkpoint into HF_CACHE on every node" >&2; exit 1; }
DRAFT_MODEL_PATH=""
if [[ -n "$DRAFT_DIR" ]]; then
  DRAFT_MODEL_PATH=$(resolve_snapshot "$DRAFT_DIR") || { echo "ERROR: stage the draft checkpoint into HF_CACHE on every node" >&2; exit 1; }
fi
# Sourced by the entry scripts and bench.sh inside the containers, which mount
# HF_CACHE at the same path. WARM_MODEL_PATHS feeds warm_remote_code.sh.
{
  printf 'export MODEL_PATH=%q\n' "$MODEL_PATH"
  printf 'export DRAFT_MODEL_PATH=%q\n' "$DRAFT_MODEL_PATH"
  printf 'export WARM_MODEL_PATHS=%q\n' "$MODEL_PATH${DRAFT_MODEL_PATH:+:$DRAFT_MODEL_PATH}"
} > "$WORKDIR/model_paths.sh"
echo "[drive] same snapshot on all ${#NODES[@]} nodes: $MODEL_PATH${DRAFT_MODEL_PATH:+ (draft $DRAFT_MODEL_PATH)}"
# The recipe's ib_devices is a fixed list, but a pit2 port can stay down for
# days (some never link after a reboot). Handing a dead port to NCCL or mori
# fails init with a network error that names neither the node nor the port.
# Keep only the devices whose port is ACTIVE on EVERY allocated node -- the
# same set on both ends, so no transfer has to cross rails -- and patch that
# list into the generated server scripts before anything is launched.
#
# If that leaves fewer devices than the recipe asked for, top the list back up
# with other ports that are ACTIVE on every node. The 1p1d recipes name
# rdma0..3, and a node can lose exactly those: on 2026-10-02 g02 had only
# rdma4..7 up (its rdma0..3 had come back as unrenamed rocep* devices, DOWN),
# so every pair that included it had no usable recipe port at all. A port off
# the recipe's list may sit further from the GPU, but it works; a dead one
# does not. Candidates are picked by state, not name: rdmaN vs rocep* reflects
# whether the port was up at boot, so a rocep* port that links later is just
# as usable. It still has to carry the same name on every node, though, and
# the same slot is usually rdmaN elsewhere; pairing ports by PCI slot across
# nodes would need a different list per node, which this does not do.
#
# A list that is still short changes the numbers (KV throughput scales with
# HCA count), so that case is written to ib_warn for the launcher to put in
# the job summary -- this log is only read when the leg fails.
source "$WORKDIR/ib_check.sh"
if [[ "$CLUSTER" == "spur" && -n "$IB_RECIPE" ]]; then
  IFS=',' read -ra _ib_want <<< "$IB_RECIPE"
  _ib_live=("${_ib_want[@]}")
  _ib_spare=()       # non-recipe ports ACTIVE on every node checked so far
  _ib_spare_init=0
  # Every port on the node, not just the recipe's, so there is something to
  # fall back to. __ok__ separates "the step ran" from a flaky srun dispatch,
  # as in container_state(); sysfs reads e.g. "4: ACTIVE" or "1: DOWN".
  _ib_probe='for p in /sys/class/infiniband/*/ports/1/state; do [ -e "$p" ] || continue; d=${p#/sys/class/infiniband/}; echo "${d%%/*} $(cat "$p" 2>/dev/null)"; done; echo __ok__'
  _ib_unchecked=()
  for n in "${NODES[@]}"; do
    _ib_out=""
    for _try in 1 2 3; do
      _ib_out="$(srun_local_or_step "$n" bash -c "$_ib_probe" 2>/dev/null | tr -d '\r')"
      [[ "$_ib_out" == *__ok__* ]] && break
      _ib_out=""
      sleep 2
    done
    if [[ -z "$_ib_out" ]]; then
      echo "[drive] WARN: could not read RDMA port state on $n; not filtering on it" >&2
      _ib_unchecked+=("$n")
      continue
    fi
    _ib_keep=()
    for d in "${_ib_live[@]}"; do
      if grep -qxE "$d [0-9]+: ACTIVE" <<< "$_ib_out"; then
        _ib_keep+=("$d")
      else
        _st="$(grep -m1 "^$d " <<< "$_ib_out" | cut -d' ' -f2-)"
        echo "[drive] $n: dropping $d (${_st:-missing})" >&2
      fi
    done
    _ib_live=("${_ib_keep[@]}")
    mapfile -t _ib_active < <(sed -nE 's/^([^ ]+) [0-9]+: ACTIVE$/\1/p' <<< "$_ib_out")
    if (( ! _ib_spare_init )); then
      _ib_spare=()
      for d in "${_ib_active[@]}"; do
        [[ ",$IB_RECIPE," == *",$d,"* ]] || _ib_spare+=("$d")
      done
      _ib_spare_init=1
    else
      _ib_keep=()
      for d in "${_ib_spare[@]}"; do
        printf '%s\n' "${_ib_active[@]}" | grep -qx "$d" && _ib_keep+=("$d")
      done
      _ib_spare=("${_ib_keep[@]}")
    fi
  done
  _ib_added=()
  if (( ${#_ib_live[@]} < ${#_ib_want[@]} && ${#_ib_spare[@]} )); then
    mapfile -t _ib_spare < <(printf '%s\n' "${_ib_spare[@]}" | sort -V)
    for d in "${_ib_spare[@]}"; do
      (( ${#_ib_live[@]} < ${#_ib_want[@]} )) || break
      _ib_live+=("$d"); _ib_added+=("$d")
    done
  fi
  IB_LIVE="$(IFS=,; echo "${_ib_live[*]}")"
  if [[ -z "$IB_LIVE" ]]; then
    echo "ERROR: no RDMA port is PORT_ACTIVE on all of: ${NODES[*]}" >&2
    exit 1
  fi
  _ib_note=""
  (( ${#_ib_added[@]} )) && _ib_note=" (off-recipe fallback: ${_ib_added[*]})"
  (( ${#_ib_unchecked[@]} )) && _ib_note="$_ib_note (unchecked: ${_ib_unchecked[*]})"
  if (( ${#_ib_live[@]} < ${#_ib_want[@]} )); then
    echo "WARN: running on ${#_ib_live[@]} of ${#_ib_want[@]} requested RDMA devices ($IB_LIVE; recipe $IB_RECIPE)$_ib_note -- throughput is not comparable to a full-rail run" \
      | tee "$WORKDIR/ib_warn" >&2
  fi
  if [[ "$IB_LIVE" != "$IB_RECIPE" ]]; then
    echo "[drive] RDMA devices changed to ports active on all nodes: $IB_RECIPE -> $IB_LIVE$_ib_note"
    # The list appears only as a whole flag/env value, after a space or "=".
    for f in prefill.sh decode.sh prefill_entry.sh decode_entry.sh; do
      sed -i -E "s/(^|[ =])$IB_RECIPE( |$)/\1$IB_LIVE\2/g" "$WORKDIR/$f"
    done
  else
    echo "[drive] RDMA devices $IB_RECIPE are PORT_ACTIVE on all nodes$_ib_note"
  fi
fi
if (( DW > 1 )); then
  echo "[drive] NOTE: router + bench use the first decode engine only;"
  echo "[drive]       multi-decode fan-out is not wired yet (LB work)."
fi
# Each server's srun runs here on the login node and returns exactly when its
# compute-node container exits. Wrap it so the return code lands in a marker
# file on shared NFS. The monitor then watches for markers instead of polling
# PIDs -- unambiguous (no zombie/kill -0 guesswork) and it records which role
# died and with what code. (A hung-but-alive server is NOT caught here; that is
# bounded by bench.sh's health-wait timeout.)
rm -f "$WORKDIR"/server_exit_* "$WORKDIR/bench_exit"
if [[ "$CLUSTER" == "spur" ]]; then
  # Detached containers are not --rm, and a container whose docker client was
  # killed can survive as an exited husk. Clear all three names on every
  # allocated node first: otherwise `docker run` fails with a name conflict and,
  # worse, the poller reads the STALE container's exit code and reports a crash
  # that never happened.
  for n in "${NODES[@]}"; do
    srun_local_or_step "$n" \
      docker rm -f mi355x_prefill mi355x_decode mi355x_bench >/dev/null 2>&1 || true
  done
fi
# Launch PW prefill engines; each spans PN_PER nodes as its own torch-dist group
# (engine node0 = dist-init addr; node_rank = position WITHIN the engine, so an
# engine's ranks are 0..PN_PER-1, not a global index). PN_PER=1 => NNODES=1 in
# the entry script => dist args dropped => byte-identical single-node launch.
# Collect each engine's node0 IP into PCSV for the router's prefill fan-out.
PCSV=""
for ((k=0; k<PW; k++)); do
  e0="${PNODES[k*PN_PER]}"
  eip=$(resolve_ip "$e0") || exit 1
  PCSV="${PCSV:+$PCSV,}$eip"
  for ((j=0; j<PN_PER; j++)); do
    n="${PNODES[k*PN_PER + j]}"
    if [[ "$CLUSTER" == "spur" ]]; then
      # Returns as soon as the container is detached; liveness is polled later.
      srun_log "$WORKDIR/prefill_start_$n.log" "$n" \
        bash "$WORKDIR/prefill.sh" "$j" "$PN_PER" "$eip" || true
      SPUR_SERVERS+=("prefill:$n:mi355x_prefill")
    else
    ( srun_log "$WORKDIR/prefill_$n.log" "$n" bash "$WORKDIR/prefill.sh" "$j" "$PN_PER" "$eip"
      echo "prefill@$n rc=$?" > "$WORKDIR/server_exit_prefill_$n" ) &
    fi
  done
done
for ((k=0; k<DW; k++)); do
  e0="${DNODES[k*DN_PER]}"
  eip=$(resolve_ip "$e0") || exit 1
  for ((j=0; j<DN_PER; j++)); do
    n="${DNODES[k*DN_PER + j]}"
    if [[ "$CLUSTER" == "spur" ]]; then
      srun_log "$WORKDIR/decode_start_$n.log" "$n" \
        bash "$WORKDIR/decode.sh" "$j" "$DN_PER" "$eip" || true
      SPUR_SERVERS+=("decode:$n:mi355x_decode")
    else
    ( srun_log "$WORKDIR/decode_$n.log" "$n" bash "$WORKDIR/decode.sh" "$j" "$DN_PER" "$eip"
      echo "decode@$n rc=$?" > "$WORKDIR/server_exit_decode_$n" ) &
    fi
  done
done
echo "[drive] prefill engine endpoints (fan-out): $PCSV"
sleep 5
# Bench in the background with its own marker, so the wait loop is purely file
# based: finish when bench writes its marker, abort if any server marker shows up
# first (a server died before the sweep completed).
BENCH_BG=""
if [[ "$CLUSTER" == "spur" ]]; then
  srun_log "$WORKDIR/bench_start.log" "$PNODE" \
    bash "$WORKDIR/bench.sh" "$PIP" "$DIP" "$PCSV" || true
else
( srun_log "$WORKDIR/bench.log" "$PNODE" bash "$WORKDIR/bench.sh" "$PIP" "$DIP" "$PCSV"
  echo $? > "$WORKDIR/bench_exit" ) &
BENCH_BG=$!
fi
# Stream bench output live and poll the markers with xtrace OFF, so the console
# shows clean benchmark/accuracy output instead of a compgen/sleep trace every
# 10s. (Mirrors NVIDIA's launch_gb200.sh, which set +x around its log stream.)
touch "$WORKDIR/bench.log"
tail -n +1 -F "$WORKDIR/bench.log" 2>/dev/null &
TAIL_PID=$!
set +x
RC=0
while [[ ! -f "$WORKDIR/bench_exit" ]]; do
  # On spur the markers are produced here, from container state, instead of by a
  # backgrounded srun. Everything below is unchanged.
  [[ "$CLUSTER" == "spur" ]] && spur_refresh_markers
  if compgen -G "$WORKDIR/server_exit_*" > /dev/null; then
    echo "[drive] ERROR: a server exited early before bench finished:"
    cat "$WORKDIR"/server_exit_* || true
    [[ -n "$BENCH_BG" ]] && kill "$BENCH_BG" 2>/dev/null || true
    RC=1
    break
  fi
  sleep 10
done
set -x
kill "$TAIL_PID" 2>/dev/null || true
[[ "$RC" -eq 0 ]] && RC=$(cat "$WORKDIR/bench_exit" 2>/dev/null || echo 1)
echo "[drive] bench finished (rc=$RC), tearing down"
if [[ "$CLUSTER" == "spur" ]]; then
  # Detached containers are not --rm, so kill is not enough -- remove them, and
  # the bench container too, or the next leg on this node inherits them.
  # Retry the removals: a step that fails to spawn used to leave the containers
  # running, and the next leg on that node then inherited engines holding all
  # eight GPUs.
  for n in "${PNODES[@]}"; do spur_rm "$n" mi355x_prefill || true; done
  for n in "${DNODES[@]}"; do spur_rm "$n" mi355x_decode  || true; done
  spur_rm "$PNODE" mi355x_bench || true
else
for n in "${PNODES[@]}"; do "${SRUN[@]}" -N1 --nodelist="$n" docker kill mi355x_prefill >/dev/null 2>&1 || true; done
for n in "${DNODES[@]}"; do "${SRUN[@]}" -N1 --nodelist="$n" docker kill mi355x_decode  >/dev/null 2>&1 || true; done
fi
exit "$RC"
DRIVE
chmod +x "$WORKDIR/drive.sh"

NODELIST_ARG=()
[[ -n "${SLURM_NODELIST:-}" ]] && NODELIST_ARG=(--nodelist="$SLURM_NODELIST")

# Request whole nodes so a co-scheduled job can't share a node and skew the
# benchmark numbers. Toggle off with SLURM_EXCLUSIVE=0 on partitions that
# disallow --exclusive.
EXCLUSIVE_ARG=()
[[ "${SLURM_EXCLUSIVE:-1}" == "1" ]] && EXCLUSIVE_ARG=(--exclusive)

# Optional comma-separated nodes to keep the scheduler off.
EXCLUDE_ARG=()
[[ -n "${SLURM_EXCLUDE:-}" ]] && EXCLUDE_ARG=(--exclude="$SLURM_EXCLUDE")

# Optional account / QoS (spur requires both; mi355x sets neither).
ACCT_ARG=()
[[ -n "$SLURM_ACCOUNT" ]] && ACCT_ARG+=(-A "$SLURM_ACCOUNT")
[[ -n "$SLURM_QOS" ]] && ACCT_ARG+=(-q "$SLURM_QOS")

# Nodes = sum over engines of nodes-per-engine. EP<=8 (PN_PER=DN_PER=1) gives the
# original PW+DW (1P1D -> 2 nodes); wide EP16 1P1D gives 2+2 = 4 nodes.
TOTAL_NODES=$(( PW * PN_PER + DW * DN_PER ))

# Keep g20 out of a wide engine's root position, where its slower MORI
# bootstrap can miss the worker-connect timeout.
if [[ "$MATRIX_CONFIG_NAME" == *-2p1d-ep16* ]]; then
    export SLURM_DIST_TAIL="${SLURM_DIST_TAIL:-mia1-p01-g20}"
fi

# Name the allocation <RUNNER_NAME>-<GITHUB_RUN_ID>-<config> so the workflow's
# cleanup steps can scancel precisely instead of a blanket `squeue --me` that
# would kill a concurrent matrix leg. RUNNER_NAME alone is not assumed unique;
# GITHUB_RUN_ID + config make the name unique per matrix leg regardless.
JOB_NAME="mi355x-ci-${RUNNER_NAME:-norunner}-${GITHUB_RUN_ID:-0}-${MATRIX_CONFIG_NAME}"

# Address-resolution fallback NIC for drive.sh (see ADDR_NIC there). Only spur
# needs one, because only there does drive.sh run on an allocated node.
ADDR_NIC=""
[[ "$CLUSTER" == "spur" ]] && ADDR_NIC="${ADDR_NIC_OVERRIDE:-eno0}"

set +e
if [[ "$CLUSTER" == "spur" ]]; then
    # Spur's salloc takes no trailing command, so drive.sh is submitted as a
    # batch job instead. That runs it on the first allocated node rather than
    # the login node, which is fine: $WORKDIR and $GITHUB_WORKSPACE are on
    # shared NFS, and drive.sh only ever reaches the other nodes through srun.
    # We stream the batch output back live and take the exit code from a file
    # drive_batch.sh writes, since sbatch returns as soon as the job is queued.
    cat > "$WORKDIR/drive_batch.sh" <<EOF
#!/bin/bash
# Set explicitly rather than relying on sbatch to propagate the submit
# environment; drive.sh needs it to pick the spur scheduler seam.
export CLUSTER=spur
export PATH="$PATH"
# Slurm runs a batch script once, on the first allocated node. Spur runs it as
# one task PER NODE (scontrol reports NumTasks=NumNodes), so without this guard
# every node gets its own drive.sh: the copies race, and each one's pre-launch
# container cleanup kills the servers the other just started. Only rank 0
# drives; the rest exit immediately and simply hold their node in the
# allocation, which is all drive.sh needs them for.
# Elect the driver with an atomic mkdir on shared NFS rather than by rank:
# spur does not consistently place the batch script on rank 0 (it has been
# observed running only on SPUR_NODEID=1), so a rank test would sometimes elect
# nobody and the leg would never start.
if ! mkdir "$WORKDIR/driver.lock" 2>/dev/null; then
  # Must BLOCK, not exit: spur starts tearing the job down as soon as one of its
  # tasks finishes, and a job in Completing rejects further steps
  # ("CreateJobStep failed: job N is not running") -- which killed the decode
  # launch. Holding here keeps the node in the allocation until rank 0 is done.
  echo "[drive_batch] \$(hostname) standing by; another task drives" >> "$WORKDIR/standby.log"
  while [[ ! -f "$WORKDIR/drive_exit" ]]; do sleep 10; done
  exit 0
fi
echo "[drive_batch] \$(hostname) rank \${SPUR_NODEID:-?} elected driver"
# Send the driver's output to a private per-node file, not to the shared
# --output. All tasks of the job write sbatch.out concurrently, so it loses
# records: a leg that failed in the monitor loop left an sbatch.out that simply
# stopped mid-run, with the teardown lines never visible.
#
# A plain redirect, deliberately not a tee pipeline. With a pipeline,
# drive_batch waits for the whole pipeline, and that does not finish when
# drive.sh does -- the backgrounded tail on bench.log inherits drive.sh's
# stdout and holds the pipe's write end open. drive.sh exited 0 and drive_exit
# was still unwritten 11 minutes later, so the standby tasks kept the
# allocation alive and the leg looked hung after it had actually passed.
# No backticks anywhere in this heredoc: it is unquoted, so bash runs them at
# generation time. The pair that used to be here printed a syntax error on
# every launch and ran a stray tail on the submitting host.
bash "$WORKDIR/drive.sh" "$WORKDIR" "$PW" "$DW" "$PN_PER" "$DN_PER" "$DIST_SOCK" "$ADDR_NIC" \
  > "$WORKDIR/drive_\$(hostname).log" 2>&1
echo \$? > "$WORKDIR/drive_exit"
EOF
    chmod +x "$WORKDIR/drive_batch.sh"
    rm -f "$WORKDIR/drive_exit"
    SBATCH_OUT="$WORKDIR/sbatch.out"
    : > "$SBATCH_OUT"
    # Node count is what matters here; do NOT pass -n1 to make the task count
    # match. Spur sizes the allocation from the task count, so -n1 collapses a
    # 2-node request to a single node and the decode engine has nowhere to run.
    # Uniqueness of the driver is handled in drive_batch.sh by an atomic lock,
    # not by the task count.
    # Spur's controller is a Raft cluster, so submission can fail for reasons
    # that have nothing to do with the request: during a leader election it
    # answers `The service is currently unavailable ... "not the Raft leader"`.
    # That is transient and clears in seconds, but an unretried submit turns it
    # into a failed leg. Worse, the message is multi-line, so the ${VAR##* }
    # job-id parse below extracted `leader"` from it and the leg was reported as
    # a benchmark failure with an empty bench.log -- indistinguishable, at a
    # glance, from a model bug. Observed on glm52-fp4-1k1k-2p1d-ep16 2026-09-17.
    # Retry only on that signature; a genuinely bad sbatch request must still
    # fail immediately rather than being retried six times.
    spur_submit_leg() {
        SPUR_LEG_JOB_ID=""
        : > "$SBATCH_OUT"
        for _attempt in 1 2 3 4 5 6; do
            SBATCH_MSG=$(sbatch -p "$SLURM_PARTITION" -N"$TOTAL_NODES" "${NODELIST_ARG[@]}" \
                "${EXCLUDE_ARG[@]}" "${EXCLUSIVE_ARG[@]}" "${ACCT_ARG[@]}" \
                --job-name "$JOB_NAME" -t "$TIME_LIMIT" \
                --output "$SBATCH_OUT" --error "$SBATCH_OUT" \
                "$WORKDIR/drive_batch.sh" 2>&1)
            echo "$SBATCH_MSG"
            SPUR_LEG_JOB_ID="${SBATCH_MSG##* }"
            [[ "$SPUR_LEG_JOB_ID" =~ ^[0-9]+$ ]] && break
            if [[ "$SBATCH_MSG" == *"not the Raft leader"* \
               || "$SBATCH_MSG" == *"service is currently unavailable"* ]]; then
                echo "[launch] spur controller unavailable (attempt $_attempt/6); retrying in 20s" >&2
                SPUR_LEG_JOB_ID=""
                sleep 20
                continue
            fi
            break
        done
    }

    # Spur does not hold a job it cannot place. When the partition is full it
    # cancels the submission within seconds -- JobState=CANCELLED,
    # Reason=QOSGrpNodeLimit, StartTime=N/A -- and the monitor below then sees the
    # job leave the queue having produced nothing, which it reports as an
    # incomplete sweep. That is a red result for a test that never ran. Observed
    # 2026-09-23 on jobs 4124 and 4125, both cancelled inside 40s while the four
    # amd-sglang nodes were held by another run.
    #
    # A job can also be cancelled just after it is placed: job 4147 on 2026-09-24
    # had StartTime set and RunTime=00:00:05, long enough to start the containers
    # and nothing else. Keying on StartTime=N/A alone misses that, so also accept
    # a cancelled job that produced no bench results -- a real sweep writes
    # raw_conc*.json and bench_exit, and neither can appear in five seconds.
    spur_never_started() {
        local _info
        _info=$(scontrol show job "$1" 2>/dev/null) || return 1
        [[ "$_info" == *"JobState=CANCELLED"* ]] || return 1
        [[ "$_info" == *"StartTime=N/A"* ]] && return 0
        [[ -f "$WORKDIR/bench_exit" ]] && return 1
        ! compgen -G "$WORKDIR/raw_conc*.json" > /dev/null
    }
    # squeue is not authoritative for "has this job left the queue". It asks the
    # spur controller for the whole queue, and a controller hiccup -- the same
    # Raft leader election spur_submit_leg already retries around -- answers with
    # an empty list, the error swallowed by 2>/dev/null. A single miss is enough
    # to end the leg.
    #
    # That is what happened to job 4177 on 2026-09-24. The monitor decided the
    # job was gone 21 minutes into a healthy sweep, waited 90s for a drive_exit
    # that could not arrive because the job was still benchmarking, reported
    # "incomplete sweep: 3/7", and then scancelled the run it had just given up
    # on -- the teardown below found the job in squeue, because it had never
    # left. scontrol, which answers per job, still had it RUNNING throughout.
    # Ask scontrol before believing the queue listing.
    spur_job_alive() {
        squeue -h -o "%i" 2>/dev/null | grep -qx "$1" && return 0
        local _info
        _info=$(scontrol show job "$1" 2>/dev/null) || return 1
        [[ "$_info" == *"JobState=RUNNING"* \
           || "$_info" == *"JobState=PENDING"* \
           || "$_info" == *"JobState=CONFIGURING"* \
           || "$_info" == *"JobState=COMPLETING"* ]]
    }
    SPUR_RESUBMITS_LEFT=${SPUR_RESUBMITS_LEFT:-20}

    # Containers are started -d (detached) on spur, so killing this script does
    # not kill them -- only the explicit teardown below does, and only if the
    # script is still alive to reach it. A killed/disconnected runner otherwise
    # leaves the job (and its containers) running until TIME_LIMIT. This trap
    # covers that case the same way the normal path already covers a clean
    # finish; it does not cover a hard SIGKILL or a severed connection.
    spur_cleanup_on_exit() {
        [[ "${SPUR_LEG_JOB_ID:-}" =~ ^[0-9]+$ ]] || return 0
        # This usually runs after the job has ended, and Spur keeps reporting
        # its NodeList, so a node may already be running the next leg's
        # mi355x_* containers; spur_reap.sh removes only this job's, by the
        # spur_job_id label, and bounds each node so scancel is not held up.
        bash "$SCRIPT_DIR/spur_reap.sh" "$SPUR_LEG_JOB_ID" || true
        scancel "$SPUR_LEG_JOB_ID" 2>/dev/null || true
    }

    spur_submit_leg
    if [[ ! "$SPUR_LEG_JOB_ID" =~ ^[0-9]+$ ]]; then
        echo "ERROR: could not parse a job id out of: $SBATCH_MSG" >&2
        SALLOC_RC=1
    else
        trap spur_cleanup_on_exit EXIT INT TERM
        echo "[launch] spur job $SPUR_LEG_JOB_ID submitted; streaming $SBATCH_OUT"
        tail -F "$SBATCH_OUT" 2>/dev/null &
        SPUR_TAIL_PID=$!
        # drive_batch.sh writes drive_exit last, so that file is the primary
        # completion signal; the squeue check catches a job that died without
        # ever running it (node failure, scheduler kill, time limit).
        while :; do
            [[ -f "$WORKDIR/drive_exit" ]] && break
            if ! spur_job_alive "$SPUR_LEG_JOB_ID"; then
                # Cancelled before it ever ran: wait for the nodes and submit
                # again rather than reporting a result we never measured.
                if spur_never_started "$SPUR_LEG_JOB_ID" && (( SPUR_RESUBMITS_LEFT > 0 )); then
                    SPUR_RESUBMITS_LEFT=$((SPUR_RESUBMITS_LEFT - 1))
                    echo "[launch] spur job $SPUR_LEG_JOB_ID cancelled before start;" \
                         "resubmitting in 5m ($SPUR_RESUBMITS_LEFT left)" >&2
                    kill "$SPUR_TAIL_PID" 2>/dev/null || true
                    sleep 300
                    spur_submit_leg
                    if [[ ! "$SPUR_LEG_JOB_ID" =~ ^[0-9]+$ ]]; then
                        echo 1 > "$WORKDIR/drive_exit"
                        break
                    fi
                    echo "[launch] spur job $SPUR_LEG_JOB_ID submitted; streaming $SBATCH_OUT"
                    tail -F "$SBATCH_OUT" 2>/dev/null &
                    SPUR_TAIL_PID=$!
                    continue
                fi
                # The job has left the queue. drive_exit is written on a compute
                # node and read here on the login node, so NFS close-to-open
                # visibility can delay it well past a single short sleep. A five
                # second grace produced three false reds on 2026-09-16, each on a
                # leg that had finished every concurrency point and passed the
                # accuracy gate; one of them was the whole GLM EP16 row.
                for _ in $(seq 1 30); do
                    [[ -f "$WORKDIR/drive_exit" ]] && break
                    sleep 3
                done
                if [[ ! -f "$WORKDIR/drive_exit" ]]; then
                    # Still not visible. Do not invent a failure we did not
                    # observe -- decide from what the run actually produced.
                    # bench_exit is written earlier and is usually visible by now;
                    # when even that is missing (seen on glm52-fp4-1k1k-2p1d-ep16,
                    # which had all seven results at 0.945), a passed accuracy
                    # gate with results on disk is the stronger evidence.
                    #
                    # "Some results plus a passed gate" is not enough. A leg
                    # whose decode ran at ~9 tok/s got through conc=1, 8 and 16
                    # of seven points before the job ended, and this branch
                    # called it green: the gate had passed and raw files
                    # existed. Require every expected concurrency point, so a
                    # sweep that stopped early is red rather than a green row
                    # standing on someone else's numbers.
                    WANT=0; HAVE=0
                    for _c in ${CONCS//,/ }; do
                        WANT=$((WANT + 1))
                        [[ -f "$WORKDIR/raw_conc${_c}.json" ]] && HAVE=$((HAVE + 1))
                    done
                    if [[ "$(cat "$WORKDIR/bench_exit" 2>/dev/null)" == "0" ]]; then
                        echo 0 > "$WORKDIR/drive_exit"
                    elif [[ "$HAVE" -eq "$WANT" ]] \
                         && awk '/\[gsm8k\] accuracy=/{
                                   match($0,/accuracy=([0-9.]+)/,a)
                                   match($0,/threshold=([0-9.]+)/,t)
                                   if (a[1]+0 >= t[1]+0) ok=1
                                 } END{ exit ok?0:1 }' \
                                "$WORKDIR/bench.log" 2>/dev/null; then
                        echo 0 > "$WORKDIR/drive_exit"
                    else
                        echo "[launch] incomplete sweep: $HAVE/$WANT concurrency points" >&2
                        echo 1 > "$WORKDIR/drive_exit"
                    fi
                fi
                break
            fi
            sleep 10
        done
        kill "$SPUR_TAIL_PID" 2>/dev/null || true
        SALLOC_RC=$(cat "$WORKDIR/drive_exit" 2>/dev/null || echo 1)
        # Release the allocation. On slurm the job ends when salloc's command
        # returns; on spur drive.sh is an sbatch job, and the loop above exits as
        # soon as drive_exit appears -- while the batch job, and every container
        # it started, is still running. Nothing else ever cancels it, so the
        # allocation is held until the time limit. The next leg then cannot get
        # nodes and dies with `JobLaunchFailure (dispatch confirmation failed
        # (2/4 confirmed))`, which reads as an unrelated infrastructure fault and
        # cascades through every leg after it. Observed 2026-09-17: jobs
        # 1774/1775 held all four nodes long after their legs had been recorded
        # rc=1. Unconditional, because reaching here means this leg is done with
        # its nodes either way.
        echo "[launch] releasing spur job $SPUR_LEG_JOB_ID"
        trap - EXIT INT TERM
        spur_cleanup_on_exit
    fi
else
    salloc -p "$SLURM_PARTITION" -N"$TOTAL_NODES" "${NODELIST_ARG[@]}" "${EXCLUDE_ARG[@]}" "${EXCLUSIVE_ARG[@]}" \
        "${ACCT_ARG[@]}" \
        --job-name "$JOB_NAME" -t "$TIME_LIMIT" \
        bash "$WORKDIR/drive.sh" "$WORKDIR" "$PW" "$DW" "$PN_PER" "$DN_PER" "$DIST_SOCK"
    SALLOC_RC=$?
fi
set -e

# bench output already streamed live from drive.sh (tail -F). drive.sh exits
# non-zero when a server died or bench failed; on failure dump bench.log + the
# server logs (the actual root cause). We still fall through to normalize
# whatever raw results the completed concurrencies produced -- partial perf data
# is worth uploading -- and propagate the failure via the exit code at the end.
if [[ "$SALLOC_RC" -ne 0 ]]; then
    echo "ERROR: allocation/bench failed (rc=$SALLOC_RC); bench + driver + server logs:" >&2
    echo "--- bench.log (tail) ---"; tail -40 "$WORKDIR/bench.log" 2>/dev/null || true
    # On spur drive.sh's own output goes only to drive_<host>.log, so a leg that
    # fails before any server starts (a missing snapshot, no live RDMA port)
    # otherwise reports nothing at all. It runs under set -x; drop the trace
    # lines so the tail is the messages, not the commands.
    for f in "$WORKDIR"/drive_*.log; do
        [[ -f "$f" ]] || continue
        echo "--- $f (tail, xtrace removed) ---"
        grep -av '^+' "$f" | tail -60 || true
    done
    # 30 lines was not enough: a scheduler traceback plus the shutdown that
    # follows it pushed the line naming the cause out of the window. Lead with
    # the first error lines, then print the log from the first of them -- the
    # traceback and what follows it -- rather than a fixed tail, which is
    # mostly teardown noise. Capped, since an early harmless match would
    # otherwise print the whole log; the last lines are kept either way.
    for f in "$WORKDIR"/prefill_*.log "$WORKDIR"/decode_*.log; do
        [[ -f "$f" ]] || continue
        echo "--- $f (first errors) ---"
        grep -anE 'Traceback|Error|FATAL|Killed' "$f" | head -20 || true
        _first=$(grep -anm1 -E 'Traceback|Error|FATAL|Killed' "$f" | cut -d: -f1 || true)
        _total=$(wc -l < "$f")
        if [[ -z "$_first" ]]; then
            echo "--- $f (tail; no error lines) ---"; tail -60 "$f"
        elif (( _total - _first < 150 )); then
            echo "--- $f (from line $_first, first error) ---"; sed -n "${_first},\$p" "$f"
        else
            echo "--- $f (lines $_first-$((_first + 119)), from first error) ---"
            sed -n "${_first},$((_first + 119))p" "$f"
            echo "--- $f (last 30 of $_total lines) ---"; tail -30 "$f"
        fi
    done
fi

# drive.sh leaves ib_warn when fewer RDMA devices were up on every node than
# the recipe asked for. The leg can still pass, so put it where a green run's
# numbers are read, not just in a log nobody opens.
if [[ -s "$WORKDIR/ib_warn" ]]; then
    echo "::warning title=RDMA devices reduced (${MATRIX_CONFIG_NAME})::$(cat "$WORKDIR/ib_warn")"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        {
            echo "### RDMA devices reduced — ${MATRIX_CONFIG_NAME}"
            echo '```'
            cat "$WORKDIR/ib_warn"
            echo '```'
        } >> "$GITHUB_STEP_SUMMARY"
    fi
fi

# Surface the GSM8K accuracy in the job summary -- it scrolls past in the live
# log, and the perf table (collect-results/summarize.py) doesn't include it.
if [[ "$ACC_ENABLED" == "1" && -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    ACC_LINE=$(grep -aoE "Accuracy: [0-9.]+" "$WORKDIR/bench.log" 2>/dev/null | tail -1 || true)
    {
        echo "### GSM8K accuracy gate — ${MATRIX_CONFIG_NAME}"
        echo '```'
        echo "${ACC_LINE:-Accuracy: <not found in bench.log>}   (threshold > ${ACC_THR})"
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi

# ---------------------------------------------------------------------------
# Normalize raw server_traffic output -> process_result.py schema.
#
# server_traffic and process_result.py disagree on field names, so we remap the
# last JSON line of each raw file. If server_traffic ever renames an output
# field, the KeyError raised here (rather than a silently wrong table) is the
# signal to update this mapping. Field-by-field:
#
#   server_traffic key         ->  process_result.py key       (purpose)
#   --------------------------     ------------------------     -------------------------
#   max_concurrency            ->  max_concurrency             (sweep point; falls back to $C)
#   total_throughput           ->  total_token_throughput      (in+out tok/s, tput_per_gpu)
#   output_throughput          ->  output_throughput           (out tok/s, output_tput_per_gpu)
#   median_ttft_ms             ->  median_ttft_ms              (TTFT; /1000 -> s)
#   median_tpot_ms             ->  median_tpot_ms              (TPOT; -> interactivity)
#   median_e2e_latency_ms      ->  median_e2el_ms              (E2E latency; /1000 -> s)
#   (none; injected here)      ->  model_id                    (served model: the HF repo id $MODEL)
# ---------------------------------------------------------------------------
# GPU counts are per-ROLE totals across all engines: PW prefill engines of PTP
# GPUs each, DW decode engines of DTP each. For EP<=8 (PW=DW=1) this is PTP/DTP
# exactly, so the filename fields are unchanged. process_result.py reads the
# _ctx_/_gen_ fields as PREFILL_GPUS/DECODE_GPUS for its per-GPU throughput math,
# so they must be the role totals (Oren EP16: ctx=2*8=16, gen=1*16=16, gpus=32).
PREFILL_GPUS_TOTAL=$((PW * PTP)); DECODE_GPUS_TOTAL=$((DW * DTP))
TOTAL_GPUS=$((PREFILL_GPUS_TOTAL + DECODE_GPUS_TOTAL))
# Clear this leg's results from any previous run before writing new ones.
# The filenames are a pure function of the config, so a run that produces
# fewer concurrency points than the last one leaves the missing slots filled
# by the old run's files and the published table silently mixes two runs.
# Seen on kimik26-mxfp4-1k1k-2p1d-ep16-mxfp4: 2 points measured, 7 published,
# 5 of them a day old. Deleting first means a short run looks short.
rm -f "$GITHUB_WORKSPACE/${RESULT_FILENAME}_${MATRIX_CONFIG_NAME}_conc"*"_gpus_"*".json"

PROCESSED=0
for C in ${CONCS//,/ }; do
    RAW="$WORKDIR/raw_conc${C}.json"
    # raw_conc*.json is written by the bench container on a compute node; this
    # loop runs on the driver. NFS close-to-open means the last file written is
    # routinely not visible here yet, and skipping it outright silently dropped
    # one or two concurrency points from four legs of a 34-leg sweep -- the runs
    # were fine, only the published results were short. Wait a bounded 60s.
    for _ in $(seq 1 20); do
        [[ -f "$RAW" ]] && break
        sleep 3
    done
    [[ -f "$RAW" ]] || { echo "WARN: missing $RAW (not visible after 60s)"; continue; }
    DEST="$GITHUB_WORKSPACE/${RESULT_FILENAME}_${MATRIX_CONFIG_NAME}_conc${C}_gpus_${TOTAL_GPUS}_ctx_${PREFILL_GPUS_TOTAL}_gen_${DECODE_GPUS_TOTAL}.json"
    MODEL_ID="$MODEL" python3 - "$RAW" "$DEST" "$C" <<'PY'
import json, os, sys
raw_path, dest, conc = sys.argv[1], sys.argv[2], int(sys.argv[3])
line = [l for l in open(raw_path).read().splitlines() if l.strip()][-1]
r = json.loads(line)
norm = {
    "max_concurrency": r.get("max_concurrency") or conc,
    "model_id": os.environ["MODEL_ID"],
    "total_token_throughput": r["total_throughput"],
    "output_throughput": r["output_throughput"],
    "median_ttft_ms": r["median_ttft_ms"],
    "median_tpot_ms": r["median_tpot_ms"],
    "median_e2el_ms": r["median_e2e_latency_ms"],
}
json.dump(norm, open(dest, "w"), indent=2)
print("normalized ->", dest)
PY
    PROCESSED=$((PROCESSED + 1))
done

# Propagate a benchmark/allocation failure even though we emitted partial
# results above (the workflow uploads them with `always()`).
if [[ "$SALLOC_RC" -ne 0 ]]; then
    echo "ERROR: benchmark failed (rc=$SALLOC_RC); emitted $PROCESSED partial result file(s)." >&2
    exit "$SALLOC_RC"
fi
if [[ "$PROCESSED" -eq 0 ]]; then
    echo "ERROR: no result files produced" >&2
    exit 1
fi
echo "Done. $PROCESSED result file(s) in $GITHUB_WORKSPACE."
