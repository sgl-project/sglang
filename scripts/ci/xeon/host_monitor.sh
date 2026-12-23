#!/usr/bin/env bash
# Host telemetry for the Xeon nightly, run on the runner host (not in the
# test container) while the model batches run.
#
#   host_monitor.sh <out_dir> [container_name] [interval_s] [top_every_n]
#
# Writes:
#   <out_dir>/samples.csv   every interval: per-NUMA busy-weighted CPU MHz and
#                           busy %, thermal throttle counts, PSI, /proc/vmstat
#                           reclaim/compaction/fault counters (cumulative), and
#                           per-NUMA MemFree/FilePages/AnonPages/Shmem (MB).
#   <out_dir>/top.csv       every top_every_n samples: top CPU processes, with
#                           in_container=1 when the process belongs to the
#                           nightly test container.
#   <out_dir>/host-info.txt static host configuration.
#   <out_dir>/perf-stat.csv raw per-socket perf intervals, with epoch markers.
#   <out_dir>/numa.csv      container process placement by PID and NUMA node.
#
# Stops when <out_dir>/stop exists, after 16 hours, or when killed.
# Read-only: it never changes host settings.

set -u
OUT=${1:?usage: host_monitor.sh <out_dir> [container] [interval_s] [top_every_n]}
CONTAINER=${2:-}
INTERVAL=${3:-10}
TOP_EVERY=${4:-6}
MAX_SECONDS=$((16 * 3600))

mkdir -p "$OUT"
echo $$ > "$OUT/monitor.pid"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# ---- static host info -------------------------------------------------------
{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "hostname: $(hostname)"
  echo "kernel: $(uname -r)"
  grep -m1 'model name' /proc/cpuinfo
  echo "cpus: $(nproc --all)"
  for f in /sys/kernel/mm/transparent_hugepage/enabled \
           /sys/kernel/mm/transparent_hugepage/defrag \
           /proc/sys/kernel/numa_balancing \
           /proc/sys/vm/zone_reclaim_mode \
           /proc/sys/vm/swappiness \
           /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor \
           /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver \
           /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference \
           /sys/devices/system/cpu/intel_pstate/no_turbo \
           /sys/devices/system/cpu/intel_pstate/max_perf_pct; do
    [[ -r $f ]] && echo "$f: $(cat "$f")"
  done
  echo "--- numactl -H"
  numactl -H 2>/dev/null || echo "(numactl unavailable)"
  echo "--- free -m"
  free -m
  echo "--- df -h /dev/shm"
  df -h /dev/shm 2>/dev/null
  echo "--- docker ps"
  docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}' 2>/dev/null
} > "$OUT/host-info.txt" 2>&1

# ---- CPU -> NUMA node map ---------------------------------------------------
NODES=()
: > "$TMP/cpu_node"
for d in /sys/devices/system/node/node[0-9]*; do
  [[ -r $d/cpulist ]] || continue
  NODES+=("${d##*node}")
done
if [[ ${#NODES[@]} -eq 0 ]]; then
  NODES=(0)
  awk '/^processor/{print $3, 0}' /proc/cpuinfo > "$TMP/cpu_node"
else
  mapfile -t NODES < <(printf '%s\n' "${NODES[@]}" | sort -n)
  for n in "${NODES[@]}"; do
    # Expand a cpulist such as 0-42,172-214 into "cpu node" lines.
    tr ',' '\n' < "/sys/devices/system/node/node$n/cpulist" |
      awk -v n="$n" -F- 'NF==1&&$1!=""{print $1, n} NF==2{for(i=$1;i<=$2;i++) print i, n}' >> "$TMP/cpu_node"
  done
fi

VMSTAT_KEYS="pgscan_kswapd pgscan_direct pgsteal_kswapd pgsteal_direct allocstall_normal allocstall_movable compact_stall compact_fail compact_success pgmajfault pgfault thp_fault_alloc thp_fault_fallback numa_miss numa_foreign pswpin pswpout"

header="epoch,busy_pct_all,eff_mhz_all"
for n in "${NODES[@]}"; do header+=",busy_pct_n$n,eff_mhz_n$n"; done
header+=",core_throttle,pkg_throttle,psi_cpu_some10,psi_mem_some10,psi_mem_full10"
for k in $VMSTAT_KEYS; do header+=",$k"; done
for n in "${NODES[@]}"; do header+=",memfree_mb_n$n,file_mb_n$n,anon_mb_n$n,shmem_mb_n$n"; done
[[ -s $OUT/samples.csv ]] || echo "$header" > "$OUT/samples.csv"
[[ -s $OUT/top.csv ]] || echo "epoch,pid,user,cpu_pct,rss_mb,in_container,command" > "$OUT/top.csv"

CID=""
if [[ -n $CONTAINER ]]; then
  CID=$(docker inspect -f '{{.Id}}' "$CONTAINER" 2>/dev/null || true)
fi

sum_files() {  # sum integers in files matching a glob, empty if none
  local s=0 f found=0
  for f in "$@"; do
    [[ -r $f ]] || continue
    read -r v < "$f" && s=$((s + v)) && found=1
  done
  ((found)) && echo "$s" || echo ""
}

psi() {  # psi <file> <some|full>
  [[ -r $1 ]] || { echo ""; return; }
  awk -v t="$2" '$1==t{for(i=2;i<=NF;i++) if($i~/^avg10=/){sub("avg10=","",$i); print $i}}' "$1"
}

sample() {
  local now
  now=$(date +%s)
  cat /proc/stat > "$TMP/stat.new"
  # Per-CPU busy fraction since the last sample, weighted by current MHz.
  local cpu_part
  cpu_part=$(awk -v nodes="${NODES[*]}" '
    FILENAME==ARGV[1] { node[$1]=$2; next }
    FILENAME==ARGV[2] { if ($1 ~ /^cpu[0-9]+$/) { c=substr($1,4); pt[c]=0; for(i=2;i<=NF;i++) pt[c]+=$i; pi[c]=$5+$6 } next }
    FILENAME==ARGV[3] { if ($1 ~ /^cpu[0-9]+$/) { c=substr($1,4); t=0; for(i=2;i<=NF;i++) t+=$i; dt=t-pt[c]; di=($5+$6)-pi[c]; b=(dt>0)?(dt-di)/dt:0; if(b<0)b=0; busy[c]=b } next }
    FILENAME==ARGV[4] { if ($1=="processor") p=$3; if ($1=="cpu" && $2=="MHz") mhz[p]=$4; next }
    END {
      n_nodes=split(nodes, ns, " ")
      for (c in busy) { nd=node[c]; bs[nd]+=busy[c]; cnt[nd]++; wm[nd]+=busy[c]*mhz[c]; ab+=busy[c]; ac++; awm+=busy[c]*mhz[c] }
      printf "%.1f,%.0f", (ac?100*ab/ac:0), (ab>0?awm/ab:0)
      for (i=1;i<=n_nodes;i++) { nd=ns[i]; printf ",%.1f,%.0f", (cnt[nd]?100*bs[nd]/cnt[nd]:0), (bs[nd]>0?wm[nd]/bs[nd]:0) }
    }' "$TMP/cpu_node" "$TMP/stat.old" "$TMP/stat.new" /proc/cpuinfo)
  mv "$TMP/stat.new" "$TMP/stat.old"

  local core_thr pkg_thr
  core_thr=$(sum_files /sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/core_throttle_count)
  pkg_thr=$(sum_files /sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/package_throttle_count)

  local vm_part
  vm_part=$(awk -v keys="$VMSTAT_KEYS" 'BEGIN{n=split(keys,k," ")} {v[$1]=$2} END{for(i=1;i<=n;i++) printf ",%s", (k[i] in v)?v[k[i]]:""}' /proc/vmstat)

  local mem_part="" n f
  for n in "${NODES[@]}"; do
    f=/sys/devices/system/node/node$n/meminfo
    if [[ -r $f ]]; then
      mem_part+=$(awk '{v[$3]=$4} END{printf ",%d,%d,%d,%d", v["MemFree:"]/1024, v["FilePages:"]/1024, v["AnonPages:"]/1024, v["Shmem:"]/1024}' "$f")
    else
      mem_part+=",,,,"
    fi
  done

  echo "$now,$cpu_part,$core_thr,$pkg_thr,$(psi /proc/pressure/cpu some),$(psi /proc/pressure/memory some),$(psi /proc/pressure/memory full)$vm_part$mem_part" >> "$OUT/samples.csv"
}

top_sample() {
  local now pid user cpu rss cmd inc
  now=$(date +%s)
  # Second frame of a 1 s top run reflects current utilisation.
  top -b -n 2 -d 1 -w 512 2>/dev/null | awk '
    /^top -/ {frame++}
    frame==2 && hdr && NF>=12 && n<15 {print; n++}
    frame==2 && $1=="PID" {hdr=1}' |
  while read -r pid user _ _ _ res _ _ cpu _ _ cmd; do
    inc=0
    if [[ -n $CID ]] && grep -q "$CID" "/proc/$pid/cgroup" 2>/dev/null; then inc=1; fi
    # top prints RES in KiB unless suffixed (m/g/t).
    rss=$(awk -v r="$res" 'BEGIN{u=substr(r,length(r)); v=r+0; if(u=="m")v*=1024; else if(u=="g")v*=1048576; else if(u=="t")v*=1073741824; printf "%d", v/1024}')
    cmd=${cmd//,/;}
    echo "$now,$pid,$user,$cpu,$rss,$inc,$cmd"
  done >> "$OUT/top.csv"
}

# GNR IMC aliases only cover subchannel 0. Use both raw CAS events.
# Bound each invocation so a stopped monitor cannot leave privileged perf running.
perf_sample() {
  while [[ ! -e $OUT/stop ]] && (( $(date +%s) - start < MAX_SECONDS )); do
    printf '# epoch=%s\n' "$(date +%s.%N)" >> "$OUT/perf-stat.csv"
    if ! LC_ALL=C sudo -kn /usr/bin/perf stat -a --per-socket -I 1000 \
      --interval-count 10 -x ';' \
      -e 'uncore_imc/event=0x05,umask=0xcf/' \
      -e 'uncore_imc/event=0x05,umask=0xf0/' \
      -e 'uncore_imc/event=0x06,umask=0xcf/' \
      -e 'uncore_imc/event=0x06,umask=0xf0/' \
      -e cache-references,cache-misses,instructions,cycles,ocr.demand_data_rd.local_dram \
      2>> "$OUT/perf-stat.csv"; then
      echo "perf unavailable; see perf-stat.csv. Continuing host monitoring." >&2
      break
    fi
  done
}

cat /proc/stat > "$TMP/stat.old"
start=$(date +%s)
perf_sample &
perf_pid=$!
echo "epoch,pid,node,resident_mib" > "$OUT/numa.csv"
i=0
while [[ ! -e $OUT/stop ]] && (( $(date +%s) - start < MAX_SECONDS )); do
  sleep "$INTERVAL"
  [[ ! -e $OUT/stop ]] || break
  sample
  if (( i % TOP_EVERY == 0 )); then
    top_sample
    if [[ -n $CID ]]; then
      timeout 8 docker exec "$CID" python3 /sglang-checkout/scripts/ci/xeon/process_numa.py \
        >> "$OUT/numa.csv" || echo "NUMA snapshot unavailable at $(date -u)" >&2
    fi
  fi
  i=$((i + 1))
done
wait "$perf_pid"
rm -f "$OUT/monitor.pid"
