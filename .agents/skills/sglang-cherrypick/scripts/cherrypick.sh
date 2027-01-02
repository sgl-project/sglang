#!/usr/bin/env bash
set -euo pipefail

REPO="sgl-project/sglang"
WORKFLOW="bot-cherry-pick.yml"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  cherrypick.sh preflight <target_branch> <pr1> [pr2 ...]
  cherrypick.sh dispatch  <target_branch> <pr1> [pr2 ...]

Arguments:
  target_branch   Release branch matching release/vX.Y or release/vX.Y.Z on sgl-project/sglang
  pr1 [pr2 ...]   Merged PR numbers (space- or comma-separated)
EOF
}

if [[ $# -lt 3 ]]; then
  usage >&2
  exit 2
fi

MODE="$1"
TARGET_BRANCH="$2"
shift 2

case "$MODE" in
  preflight|dispatch) ;;
  *)
    echo "Unknown mode: $MODE (expected preflight or dispatch)" >&2
    usage >&2
    exit 2
    ;;
esac

# Accept both space-separated and comma-separated PR lists.
PRS=()
for arg in "$@"; do
  IFS=',' read -r -a parts <<< "$arg"
  for p in ${parts[@]+"${parts[@]}"}; do
    [[ -n "$p" ]] && PRS+=("$p")
  done
done
[[ ${#PRS[@]} -gt 0 ]] || die "No PR numbers provided"

# Step 1: Validate target branch and PRs.
[[ "$TARGET_BRANCH" =~ ^release/v[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] \
  || die "Invalid target_branch '$TARGET_BRANCH' (expected release/vX.Y or release/vX.Y.Z)"

gh api "repos/$REPO/branches/$TARGET_BRANCH" --jq '.name' >/dev/null \
  || die "Target branch '$TARGET_BRANCH' not found on $REPO"

PR_SHAS=()
PR_TITLES=()
for pr in "${PRS[@]}"; do
  [[ "$pr" =~ ^[0-9]+$ ]] || die "PR '$pr' is not a positive integer"
  pr_json=$(gh pr view "$pr" --repo "$REPO" --json state,mergeCommit,title) \
    || die "PR #$pr not found on $REPO"
  state=$(jq -r .state <<< "$pr_json")
  [[ "$state" == "MERGED" ]] || die "PR #$pr is not MERGED (state=$state)"
  sha=$(jq -r '.mergeCommit.oid // empty' <<< "$pr_json")
  [[ -n "$sha" ]] || die "PR #$pr has no merge commit recorded"
  PR_SHAS+=("$sha")
  PR_TITLES+=("$(jq -r .title <<< "$pr_json")")
done

run_preflight() {
  local upstream_remote
  upstream_remote=$(git remote -v \
    | awk '$2 ~ /[:\/]sgl-project\/sglang(\.git)?$/ && $3 == "(fetch)" {print $1; exit}')
  [[ -n "$upstream_remote" ]] || die "No git remote points to $REPO"

  git fetch "$upstream_remote" "$TARGET_BRANCH" "${PR_SHAS[@]}" --quiet \
    || die "Failed to fetch $TARGET_BRANCH and PR commits from $upstream_remote"

  local target_ref="refs/remotes/$upstream_remote/$TARGET_BRANCH"

  local existing_cp_json
  existing_cp_json=$(gh pr list --repo "$REPO" \
    --base "$TARGET_BRANCH" \
    --label cherry-pick \
    --state all \
    --limit 200 \
    --json number,title,url,state)

  local blocked=0
  local i pr sha title short_sha prior_json prior_label conflict_label file_count
  local merge_out result_tree files_out
  local detail_blocks=""

  echo "## Cherry-Pick Pre-Flight -- \`$TARGET_BRANCH\`"
  echo ""
  echo "| PR | Title | Merge SHA | Prior cherry-pick | Conflicts | # files |"
  echo "| --- | --- | --- | --- | --- | --- |"

  for ((i = 0; i < ${#PRS[@]}; i++)); do
    pr="${PRS[$i]}"
    sha="${PR_SHAS[$i]}"
    title="${PR_TITLES[$i]}"
    short_sha="${sha:0:8}"

    prior_json=$(jq -c "[.[] | select(.title | contains(\"(#${pr})\"))]" <<< "$existing_cp_json")
    merged_num=$(jq -r '[.[] | select(.state == "MERGED")][0].number // empty' <<< "$prior_json")
    open_num=$(jq -r '[.[] | select(.state == "OPEN")][0].number // empty' <<< "$prior_json")
    open_url=$(jq -r '[.[] | select(.state == "OPEN")][0].url // empty' <<< "$prior_json")
    closed_cnt=$(jq -r '[.[] | select(.state == "CLOSED")] | length' <<< "$prior_json")

    if [[ -n "$merged_num" ]]; then
      prior_label="MERGED as #${merged_num} (skip)"
      blocked=1
    elif [[ -n "$open_num" ]]; then
      prior_label="OPEN as #${open_num} (${open_url})"
      blocked=1
    elif [[ "$closed_cnt" -gt 0 ]]; then
      prior_label="closed only (ok)"
    else
      prior_label="none"
    fi

    if merge_out=$(git merge-tree --write-tree \
                     --merge-base="${sha}^" \
                     "$target_ref" "$sha" 2>&1); then
      result_tree=$(head -1 <<< "$merge_out")
      files_out=$(git diff --name-status "$target_ref" "$result_tree")
      if [[ -z "$files_out" ]]; then
        file_count="0"
        conflict_label="clean (0 diff; already on branch?)"
        blocked=1
      else
        file_count=$(printf '%s\n' "$files_out" | wc -l | tr -d ' ')
        conflict_label="clean"
      fi
      detail_blocks="${detail_blocks}"$'\n'"### Files (PR #${pr} -- clean)"$'\n'"${files_out:-(none)}"$'\n'
    else
      conflict_label="CONFLICT"
      file_count="-"
      blocked=1
      detail_blocks="${detail_blocks}"$'\n'"### Conflict detail (PR #${pr})"$'\n'"${merge_out}"$'\n'
    fi

    printf '| #%s | %s | `%s` | %s | %s | %s |\n' \
      "$pr" "${title//|/\\|}" "$short_sha" "$prior_label" "$conflict_label" "$file_count"
  done

  printf '%s\n' "$detail_blocks"

  if [[ "$blocked" -ne 0 ]]; then
    echo "PREFLIGHT_STATUS=BLOCKED (resolve conflicts or remove already-merged/open/0-diff PRs before dispatching)" >&2
    exit 1
  fi
  echo "PREFLIGHT_STATUS=CLEAN"
}

in_list() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    [[ "$item" == "$needle" ]] && return 0
  done
  return 1
}

run_dispatch() {
  local seen=()
  while IFS= read -r id; do
    [[ -n "$id" ]] && seen+=("$id")
  done < <(gh run list \
    --workflow="$WORKFLOW" \
    --repo "$REPO" \
    --limit 50 \
    --json databaseId --jq '.[].databaseId')

  local pr_runs=()
  local i pr dispatch_out run_url run_id candidate
  for ((i = 0; i < ${#PRS[@]}; i++)); do
    pr="${PRS[$i]}"
    dispatch_out=$(gh workflow run "$WORKFLOW" \
      --repo "$REPO" \
      -f pr_number="$pr" \
      -f target_branch="$TARGET_BRANCH" 2>&1) || {
      echo "$dispatch_out" >&2
      die "dispatch failed for PR #$pr"
    }

    run_url=$(grep -oE 'https://github.com/[^[:space:]]+/actions/runs/[0-9]+' <<< "$dispatch_out" | head -1 || true)
    run_id="${run_url##*/}"

    if [[ -z "$run_id" ]]; then
      for _ in $(seq 1 30); do
        sleep 2
        candidate=$(gh run list \
          --workflow="$WORKFLOW" \
          --repo "$REPO" \
          --limit 10 \
          --json databaseId,event \
          --jq '[.[] | select(.event=="workflow_dispatch") | .databaseId] | .[0] // empty')
        if [[ -n "$candidate" ]] \
           && ! in_list "$candidate" ${seen[@]+"${seen[@]}"} \
           && ! in_list "$candidate" ${pr_runs[@]+"${pr_runs[@]}"}; then
          run_id="$candidate"
          break
        fi
      done
    fi

    if [[ -z "$run_id" ]]; then
      echo "::warning::No new workflow run detected for PR #$pr within 60s" >&2
      pr_runs+=("UNKNOWN")
    else
      pr_runs+=("$run_id")
    fi
  done

  # Monitor sequentially (workflow serializes per target_branch).
  for ((i = 0; i < ${#PRS[@]}; i++)); do
    run_id="${pr_runs[$i]}"
    [[ "$run_id" == "UNKNOWN" ]] && continue
    gh run watch "$run_id" \
      --repo "$REPO" \
      --exit-status \
      --interval 15 \
      >/dev/null 2>&1 || true
  done

  # Collect outcomes and print batch summary.
  local ok=0 fail=0 unk=0
  local conclusion result cp_pr cp_url cp_num reason sha
  echo "## Cherry-Pick Batch Summary -- \`$TARGET_BRANCH\`"
  echo ""
  echo "| PR | Status | Cherry-pick PR | Run | Notes |"
  echo "| --- | --- | --- | --- | --- |"

  for ((i = 0; i < ${#PRS[@]}; i++)); do
    pr="${PRS[$i]}"
    sha="${PR_SHAS[$i]}"
    run_id="${pr_runs[$i]}"

    if [[ "$run_id" == "UNKNOWN" ]]; then
      unk=$((unk + 1))
      printf '| #%s | unknown | - | - | no run detected within 60s |\n' "$pr"
      continue
    fi

    conclusion=$(gh run view "$run_id" --repo "$REPO" \
      --json conclusion,status,url \
      --jq '"\(.conclusion) \(.url)"')
    result=$(awk '{print $1}' <<< "$conclusion")
    run_url=$(awk '{print $2}' <<< "$conclusion")

    if [[ "$result" == "success" ]]; then
      ok=$((ok + 1))
      cp_pr=$(gh pr list --repo "$REPO" \
        --base "$TARGET_BRANCH" \
        --label cherry-pick \
        --state all \
        --limit 30 \
        --json number,title,url,createdAt \
        --jq "[.[] | select(.title | contains(\"(#${pr})\"))][0]")
      cp_url=$(jq -r '.url // "N/A"' <<< "$cp_pr")
      cp_num=$(jq -r '.number // "?"' <<< "$cp_pr")
      printf '| #%s | success | [#%s](%s) | [run/%s](%s) | - |\n' \
        "$pr" "$cp_num" "$cp_url" "$run_id" "$run_url"
    else
      fail=$((fail + 1))
      reason=$(gh run view "$run_id" --repo "$REPO" --log-failed 2>/dev/null \
        | grep -m1 -E "::error::" \
        | sed -E 's/^[^:]*::error::?//' || true)
      [[ -n "$reason" ]] || reason="(see run logs)"
      printf '| #%s | %s | - | [run/%s](%s) | %s (manual: `git checkout %s && git cherry-pick %s`) |\n' \
        "$pr" "$result" "$run_id" "$run_url" "${reason//|/\\|}" "$TARGET_BRANCH" "${sha:0:10}"
    fi
  done

  echo ""
  echo "**Totals:** ${ok} succeeded, ${fail} failed, ${unk} unknown."
}

case "$MODE" in
  preflight) run_preflight ;;
  dispatch)  run_dispatch ;;
  *)
    echo "Unknown mode: $MODE (expected preflight or dispatch)" >&2
    usage >&2
    exit 2
    ;;
esac
