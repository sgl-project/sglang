#!/usr/bin/env bash
# Usage: run_rerun_tests.sh <mode> <partition>
#
# Runs each line of $TEST_COMMAND the way rerun-test.yml's <mode> job runs a
# test file, then lists the failed ones in the log and the step summary.
# rerun-test.yml checks this script out at github.sha, like the workflow
# itself, so the PR checkout whose tests it runs cannot change it.
set -eo pipefail

mode=$1
partition=$2

case "$mode" in
  cuda)
    ;;
  multimodal_gen|amd_multimodal_gen)
    # Run through the multimodal-gen CI's pytest runner so a rerun gets the
    # same retries of failed items as CI (performance checks are noisy).
    # Stop starting retries after 50 minutes, as the CI jobs do.
    export SGLANG_DIFFUSION_RETRY_DEADLINE=$(( $(date +%s) + 3000 ))
    ;;
  cpu)
    cd test/
    ;;
  amd)
    read -ra kvs <<< "$EXEC_ENV"
    exec_env=()
    for kv in "${kvs[@]}"; do
      exec_env+=(-e "$kv")
    done
    ;;
  *)
    echo "::error::Unknown mode: $mode"
    exit 1
    ;;
esac

# Runs command $2, the $1-th of the partition (0-based).
run_test() {
  local idx=$1 cmd=$2
  case "$mode" in
    cuda)
      # base-a perf tests (fwd_occupancy) need async assert off; match
      # _pr-test-stage.yml's base-a carve-out.
      local test_file="${cmd%% *}"
      test_file="${test_file%%::*}"
      local async_assert=true
      if grep -qE 'register_cuda_ci\(.*stage[[:space:]]*=[[:space:]]*"base-a"' "test/$test_file" 2>/dev/null; then
        async_assert=false
      fi
      (cd test/ && SGLANG_ENABLE_ASYNC_ASSERT=$async_assert python3 $cmd -f)
      ;;
    multimodal_gen)
      python3 -c 'import sys; from sglang.multimodal_gen.test.runner.pytest_runner import run_pytest; sys.exit(run_pytest(sys.argv[2:], junit_xml_path=sys.argv[1])[0])' \
        "$RUNNER_TEMP/rerun-test-$idx.xml" $cmd
      ;;
    cpu)
      python3 $cmd -f
      ;;
    amd)
      bash scripts/ci/amd/amd_ci_exec.sh "${exec_env[@]}" -w /sglang-checkout/test python3 $cmd -f
      ;;
    amd_multimodal_gen)
      # As pr-test-amd.yml's multimodal-gen-test-*-gpu-amd jobs, in the CI container: the server
      # tests with their tolerances and 5 inference steps; the unit tests as the 1-GPU job's unit
      # step, with only the MIOpen cache (they assert step counts) and one GPU. From the repo root,
      # so a command names the file as the multimodal_gen (CUDA) mode does (python/sglang/...).
      local test_env=(-e MIOPEN_USER_DB_PATH=/sgl-data/miopen-cache -e SGLANG_DIFFUSION_RETRY_DEADLINE)
      if [[ "$cmd" == *multimodal_gen/test/unit* ]]; then
        test_env+=(-e HIP_VISIBLE_DEVICES=0)
      else
        test_env+=(
          -e SGLANG_E2E_TOLERANCE=0.3 -e SGLANG_STAGE_TIME_TOLERANCE=0.2
          -e SGLANG_NON_DENOISE_STAGE_TIME_TOLERANCE=0.6 -e SGLANG_DENOISE_STEP_TOLERANCE=0.6
          -e SGLANG_DENOISE_AGG_TOLERANCE=0.3 -e SGLANG_SKIP_CONSISTENCY=1 -e SGLANG_TEST_NUM_INFERENCE_STEPS=5
          -e HF_HUB_ENABLE_HF_TRANSFER=1 -e HF_HUB_DISABLE_SYMLINKS_WARNING=1
        )
      fi
      docker exec "${test_env[@]}" -w /sglang-checkout ci_sglang \
        python3 -c 'import sys; from sglang.multimodal_gen.test.runner.pytest_runner import run_pytest; sys.exit(run_pytest(sys.argv[2:], junit_xml_path=sys.argv[1])[0])' \
        "/sglang-checkout/rerun-test-$idx.xml" $cmd || return
      # run_pytest passes when every item was skipped or deselected (many tests skip on ROCm):
      # a rerun in which no test ran (an xfail ran) is no pass.
      python3 -c 'import sys, xml.etree.ElementTree as ET; sys.exit(0 if any((s := c.find("skipped")) is None or s.get("type") == "pytest.xfail" for c in ET.parse(sys.argv[1]).iter("testcase")) else "No test ran: every item was skipped or deselected.")' \
        "rerun-test-$idx.xml"
      ;;
  esac
}

cmds=()
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  cmds+=("$cmd")
done <<< "$TEST_COMMAND"
total=${#cmds[@]}
if [[ "$mode" == "cpu" && "$total" -gt 1 ]]; then
  exec python3 - "${RERUN_CPU_CONCURRENCY:-3}" "$partition" "${cmds[@]}" <<'PYEOF'
import os, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

concurrency, partition, cmds = max(1, int(sys.argv[1])), sys.argv[2], sys.argv[3:]
total, env = len(cmds), {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
lock, failed, suite_start = threading.Lock(), [], time.monotonic()

with tempfile.TemporaryDirectory(prefix="sglang-rerun-cpu-") as log_dir:
    def run_one(item):
        idx, cmd = item
        out_path = os.path.join(log_dir, f"{idx}.log")
        with lock:
            print(f"[CPU rerun] Start ({idx + 1}/{total}): python3 {cmd}", flush=True)
        t0 = time.monotonic()
        with open(out_path, "wb") as out:
            rc = subprocess.run(["python3", *cmd.split(), "-f"], stdout=out, stderr=subprocess.STDOUT, env=env).returncode
        with open(out_path, errors="ignore") as f:
            captured = f.read()
        with lock:
            print(f"\n.\nBegin ({idx + 1}/{total}): python3 {cmd}\n.", flush=True)
            if captured:
                sys.stdout.write(captured + ("" if captured.endswith("\n") else "\n"))
                sys.stdout.flush()
            print(f".\nEnd ({idx + 1}/{total}): elapsed={int(time.monotonic() - t0)}s\n.\n", flush=True)
            if rc != 0:
                failed.append(cmd)

    with ThreadPoolExecutor(max_workers=min(concurrency, total)) as pool:
        list(pool.map(run_one, enumerate(cmds)))

elapsed = int(time.monotonic() - suite_start)
if failed:
    print(f"{len(failed)}/{total} test(s) failed in {elapsed}s:")
    for cmd in failed:
        print(f"  {cmd}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### Failed tests (partition {partition})\n")
            f.writelines(f"- `{cmd}`\n" for cmd in failed)
    sys.exit(1)
print(f"All {total} test(s) passed in {elapsed}s")
PYEOF
fi
failed=()
suite_start=$SECONDS
for idx in "${!cmds[@]}"; do
  i=$((idx + 1))
  cmd="${cmds[$idx]}"
  if [[ "$mode" == "multimodal_gen" || "$mode" == "amd_multimodal_gen" ]]; then
    label="pytest $cmd (multimodal-gen runner)"
  else
    label="python3 $cmd"
  fi
  echo ""
  echo "."
  echo "Begin ($i/$total): $label"
  echo "."
  file_start=$SECONDS
  if ! run_test "$idx" "$cmd"; then
    failed+=("$cmd")
  fi
  elapsed=$(( SECONDS - file_start ))
  echo "."
  echo "End ($i/$total): elapsed=${elapsed}s"
  echo "."
  echo ""
done
total_elapsed=$(( SECONDS - suite_start ))
if [ ${#failed[@]} -gt 0 ]; then
  echo "${#failed[@]}/$total test(s) failed in ${total_elapsed}s:"
  printf '  %s\n' "${failed[@]}"
  {
    echo "### Failed tests (partition $partition)"
    printf -- '- `%s`\n' "${failed[@]}"
  } >> "$GITHUB_STEP_SUMMARY"
  exit 1
fi
echo "All $total test(s) passed in ${total_elapsed}s"
