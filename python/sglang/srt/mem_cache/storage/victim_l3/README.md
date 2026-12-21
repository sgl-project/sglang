# victim_l3: an L3 of host victims for HiCache

`victim_l3` is a HiCache storage backend meant for `--enable-hicache-exclusive-l3`. In that mode the host tier writes a
page to L3 only shortly before it evicts the page from host memory, so L3 holds the pages the host tier dropped. This
backend keeps them in host memory lent by separate lender processes, on the same node or on other nodes, and moves them
over RDMA with the Mooncake transfer engine. It needs no master service: lenders announce themselves through files in a
shared directory.

## Running it

1. Start one lender for each NUMA socket that has memory to lend, on any node the serving ranks reach over RDMA:

   ```bash
   python -m sglang.srt.mem_cache.storage.victim_l3.lender \
       --gib 64 --socket 0 --registry /shared/victim-l3 --devices mlx5_0
   ```

   The lender allocates `--gib` GiB bound to `--socket`, registers it on each RDMA device in `--devices` (default: every
   active device) and writes `lender-<host>-s<socket>.json` into the registry directory. It removes that file and exits
   when its parent process exits (`--parent-pid`, default: the process that started it) or when its memory guard trips
   on two checks in a row (`--min-avail-gib`: MemAvailable below this many GiB; `--max-swap-grow-mib`: swap use grew
   by more than this since start; both off by default). It sets its own OOM score to the maximum, so the kernel picks a
   lender before a serving process. With `--late` it allocates only once `<registry>/go-<hostname>` exists, so the lend
   can wait until the server on that node has loaded its weights.

2. Start the server with the backend:

   ```bash
   python -m sglang.launch_server ... \
       --enable-hierarchical-cache --hicache-write-policy write_back \
       --enable-hicache-exclusive-l3 --enable-hicache-write-back-device-anchor-lookup \
       --hicache-storage-backend victim_l3 \
       --hicache-storage-backend-extra-config '{"victim_l3": {"registry": "/shared/victim-l3", "lenders": 1}}'
   ```

   The registry directory must be visible to every lender and every rank (a shared filesystem when they sit on
   different nodes). Each rank waits up to `wait_s` seconds for `lenders` lender files, claims a slot by creating
   `claim-NNNN` in the registry, and uses its slot's share (1 / `sharers`) of every lender. A rank removes its claim on a
   clean shutdown. With no slot free, a rank takes over a claim whose holder process on the same host has exited, so a
   server killed and restarted on the same nodes and registry gets its slots back. A claim records its holder's PID and
   start time, so a newer process that reuses the PID does not keep the slot.

If the tier cannot start (no lender, a failed connection, or the path check below), the server logs
`victim_l3 disabled (...)` and serves without L3.

## Settings

All settings go in the `"victim_l3"` object of `--hicache-storage-backend-extra-config`. Unknown keys are rejected.

| key | default | meaning |
|---|---|---|
| `registry` | `""` | directory shared by the lenders and the ranks |
| `lenders` | `1` | lender files to wait for at startup |
| `wait_s` | `1200` | how long to wait for them, in seconds |
| `sharers` | `0` | ranks that split every lender; `0` means every rank of one server, dp x tp x pp (attention DP and attention CP ranks are among the tp ranks); set it when several servers share the lenders |
| `rank_devices` | `[]` | RDMA device for each local GPU (GPU id modulo the list); empty: the lender's devices spread over `gpus_per_node` GPUs |
| `gpus_per_node` | `0` | GPUs per node, for the spread above; `0` means the GPUs this process sees (`torch.cuda.device_count()`); a GPU id past it disables the tier with a config error |
| `local_ip` | `""` | address this rank's transfer engine binds; empty: the route to the first lender |
| `pd_devices` | `[]` | RDMA devices the prefill-to-decode KV transfer uses; when named, the tier stays off if its own device is one of them |
| `allow_shared_path` | `false` | keep the tier on even when its device is one of `pd_devices` |
| `put_staging_mib`, `get_staging_mib` | `256` | pinned staging memory for writes and for reads |
| `copy_threads` | `8` | threads that copy read data into host pages |
| `chunk_mib` | `32` | largest single write transfer |
| `put_mbps_cap` | `1000` | write pacing in MB/s (`0`: no pacing) |
| `pace_burst_s` | `0.25` | seconds of that rate sent at once |
| `evict_scan` | `64` | candidates scanned per eviction |
| `read_keep_s` | `2.0` | seconds a just-read write is kept from eviction |
| `read_fail_hold_s` | `1.5` | seconds a failed read holds the read staging before reuse (late transfers can still land) |
| `seg_retry_s` | `60` | how often a failed lender is probed again |

## How it stores pages

- Writes go out in 2 MiB blocks of a lender's memory, one RDMA transfer of at most `chunk_mib` at a time. An index keeps
  each page key's write, offset and fingerprint. A full tier evicts the least recently read writes first.
- A read returns only the leading run of pages whose fingerprints match and whose trailing recurrent-state object
  (Mamba / KDA models) is also held, so every prefix it reports can be restored. A miss of any kind reads as a miss, and
  the prefix is recomputed.
- A lender that fails a transfer is taken out with every write that has a block on it (those pages become misses), so a
  restarted lender never serves stale bytes; it is probed again after `seg_retry_s`.
- Every slot gets the same share of each lender. With pipeline parallelism, stages that hold different layers store
  different bytes per page, and a hit is the shortest prefix that every rank still holds, so the tier keeps about as
  many pages as the stage with the most bytes per page fits in its share; the other stages' remaining room holds pages
  that no hit can use.
