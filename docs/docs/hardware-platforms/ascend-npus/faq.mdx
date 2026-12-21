---
title: "Troubleshooting and FAQ"
metatags:
  description: "Troubleshooting and frequently asked questions for Ascend NPU"
---

Contributions are welcome. Feel free to add more.

## 1. Context corruption with GLOO op.preamble.length &lt;= op.nbytes in PD disaggregation

### Error message

```text highlight=2,5-7
[2026-04-07 13:24:13 TP0] Decode batch, #running-req: 10, #token: 485248, token usage: 0.94, pre-allocated usage: 0.51, #prealloc-req: 1, #transfer-req: 12, #retracted-req: 0, npu graph: True, gen throughput (token/s): 259.82, #queue-req: 0
[2026-04-07 13:24:13 TP0] Context corruption detected: Request 3b5dcfe1575d4e1f9b18c953de878a93 (bootstrap_room=7451500070298748792) received metadata from bootstrap_room=4125156593077881415. Metadata buffer index: 1. This indicates metadata buffer index collision.
[2026-04-07 13:24:13] INFO:      127.0.0.1:59272 - "POST /v1/chat/completions HTTP/1.1" 200 OK
[2026-04-07 13:24:13] INFO:      127.0.0.1:34000 - "POST /v1/chat/completions HTTP/1.1" 200 OK
terminate called after throwing an instance of 'gloo::EnforceNotMet'
 what():  [enforce fail at /pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:456] op.preamble.length <= op.nbytes. 4 vs 3
Fatal Python error: Aborted

Thread 0x0000fff873f6f120 (most recent call first):
 File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/srt/disaggregation/mooncake/conn.py", line 1499 in heartbeat_checker
```

### Cause

(Possibly, not precisely located) High-concurrency long sequences fill up the transfer buffer, causing buffer index collision and data corruption.

### Solution

1. Disable overlap on the Prefill node with `--disable-overlap-schedule`. The Prefill node in PD disaggregation must not enable overlap, otherwise it causes timing issues that lead to out-of-order reception on the Decode node.
2. Even with overlap disabled, multi-Prefill node high-concurrency long-sequence scenarios may still encounter this issue with low probability. This is a known issue pending resolution.

## 2. Graph mode aclnnInplaceFillScalar error

### Error message

```text highlight=2
(SGLangEngine pid=3872176) [rank0]:[E414 12:14:41.204711510 compiler_depend.ts:444] operator():build/CMakeFiles/torch_npu.dir/compiler_depend.ts:26 NPU function error:
 call aclnnInplaceFillScalar failed, error code is 507000
(SGLangEngine pid=3872176) [ERROR] 2026-04-14-12:14:41 (PID:3874122, Device:0, RankID:-1) ERR00100 PTA call acl api failed
(SGLangEngine pid=3872176) [Error]: An internal error occurs in the runtime module on the host.
(SGLangEngine pid=3872176) Rectify the fault based on the error information in the ascend log.
(SGLangEngine pid=3872176) [PID: 3874122] 2026-04-14-12:14:41.897.548 AclNN_Runtime_Error(EZ9903): aclrtLaunchKernelWithHostArgs failed, return: 507000
(SGLangEngine pid=3872176)  Solution: In this scenario, collect the plog when the fault occurs and locate the fault based on the plog.
(SGLangEngine pid=3872176)  TraceBack (most recent call last):
(SGLangEngine pid=3872176)  Check kernel task failed, stream_id=2028, task_id=48, retCode=0x7080005.[FUNC:LaunchKernel][FILE:context.cc][LINE:1585]
(SGLangEngine pid=3872176)  rtsLaunchKernelWithHostArgs execution failed, reason=kernel type error[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:61]
(SGLangEngine pid=3872176)  rtsLaunchKernelWithHostArgs failed, runtime result = 507000.[FUNC:ReportCallError][FILE:Log_inner.cpp][LINE:148]
(SGLangEngine pid=3872176)  aclrtLaunchKernelWithHostArgs failed, return: 507000
(SGLangEngine pid=3872176)  Launch kernel failed.
(SGLangEngine pid=3872176)  #### KernelLaunch failed: /home/850b160/cann-8.5.8/opp/built-in/op_impl/ai_core/tbe//kernel/ascend910_93/ops_legacy/fill/Fill_41dadce325bOf810d03359af2a38990b_high_performance.o
(SGLangEngine pid=3872176)  Kernel Run failed. opType: 18, Fill
(SGLangEngine pid=3872176)  launch failed for Fill, errno:361001.
(SGLangEngine pid=3872176)
(SGLangEngine pid=3872176) Exception raised from operator() at build/CMakeFiles/torch_npu.dir/compiler depend.ts:26 (most recent call first):
(SGLangEngine pid=3872176) frame #0: c10::Error::Error(c10::SourceLocation, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >)+ 0xb0 (0xffff806848c0 in /root/anaconda3/envs/slime_re/Lib/python3.11/site-packages/torch/lib/libc10.so)
(SGLangEngine pid=3872176) frame #1: c10::detail::torchCheckFail(char const*, char const*, unsigned int, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&) + 0x68(0xffff8062c140 in /root/anaconda3/envs/slime_re/Tib/puthon3.11/site-packages/torch/lib/libc10.so)
(SGLangEngine pid=3872176) frame #2: <unknown function> + 0x110e2b4 (0xffff6d44e2b4 in /root/anaconda3/envs/slime_re/lib/python3.11/site-packages/torch_npu/lib/libtorch_npu.so)
(SGLangEngine pid=3872176) frame #3: <unknown function> + 0x29f0894(0xffff6ed30894 in /root/anaconda3/envs/slime_re/lib/python3.11/site-packages/torch_npu/lib/libtorch_npu.so)
(SGLangEngine pid=3872176) frame #4: <unknown function> + 0x9cc708(0xffff6cd0c700 in /root/anaconda3/envs/slime_re/lib/python3.11/site-packages/torch_npu/lib/libtorch_npu.so)
(SGLangEngine pid=3872176) frame #5: <unknown function> + 0x9cd2dc (0xffff6cd0d2dc in /root/anaconda3/envs/slime_re/lib/python3.11/site-packages/torch_npu/lib/libtorch_npu.so)
```

### Cause

Too many captured graphs cause a conflict in the graph mode update stream. Each graph is placed on a separate stream, but the number of streams is limited. If too many graphs are captured, conflicts occur.

### Solution

- CANN 8.5 + TorchNPU 2.8 should have resolved this issue.
- If your versions do not match, reduce the number of captured graphs to 10 or fewer.

## 3. alloc_extend_kernel error

### Error message

```text
[root@os-node-created-6z9tp pd_7p1d_tp2_20260414_030537]# grep -nR -E "aivec error|ACL" *,log
prefill 1.log:5739:EZ9999[PID: 164243] 2026-04-14-06:40:35.033.745 (EZ9999): The error from device(chipId:0, dieId:1), serial number is 1, there is an exception of aivec error, core id is 23, error code = 0, dump info: pc start: 0x12420156a000, current: 0x12420156ad74, vec error info: 0xdb1751f50e, mte error info: 0x98f6388707, ifu error info: 0x212c93fc00000, ccu error info: 0x998e981c00000000, cube error info: 0, biu error info: 0, aic error mask: 0x6500020bd00028c, para base: 0x12c100dccc00.[FUNC:PrintCoreInfo][FILE:device error core proc.cc][LINE:347]
prefill_1.log:5747:EZ9999[PID: 164242] 2026-04-14-06:40:35.034.456 (EZ9999):  The error from device(chipId:0, dieId:0), serial number is 1, there is an exception of aivec error, core id is 45, error code = O, dump info: pc start: 0x12400156a000, current: 0x12400156ad74, vec error info: 0x7304583407, mte error info: 0x27e2b1c765, ifu error info: 0x212c93fc00000, ccu error info: 0x6e0836f300000000, cube error info: 0, biu error info: 0O, aic error mask: 0x6500020bd00028c, para base: 0x12c100dccc0O.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill_1.Log:5784:RuntimeError: ACL stream synchronize failed, error code:507035
prefill_1.Log:5816:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 2.log:2566:EZ9999[PID: 163475] 2026-04-14-05:28:43.282.016 (EZ9999):  The error from device(chipId:1, dieId:1), serial number is 1, there is an exception of aivec error, core id is 20, error code = 0, dump info: pc start: 0x124601550000, current: 0x124601550d74, vec error info: 0x9b07e496e3, mte error info: 0xc2a6806828, ifu error info: 0x212c93f200000, ccu error info: 0xaa64401100000000, cube error info: O, biu error info: 0, aic error mask: 0x6500020bd00028c, para base: 0x12c100c72400.[FUNC:PrintCoreInfo][FILE:device_error_core proc.cc][LINE:347]
prefill 2.log:2574:EZ9999[PID: 163474] 2026-04-14-05:28:43.282.809 (EZ9999):  The error from device(chipId:1, dieId:0), serial number is 1, there is an exception of aivec error, core id is 22, error code = 0, dump info: pc start: 0x124401550000, current: 0x124401550d74, vec error info: 0xa80496049a, mte error info: 0xa0770e2bf2, ifu error info: 0x212c93f200000, ccu error info: 0x1083000000000000, cube error info: O, biu error info: 0O, aic error mask: 0x6500020bd00028c, para base: 0x12c100c72400.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill 2.log:2611:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 2.log:2644:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 4.log:1323:EZ9999[PID: 163478] 2026-04-14-05:08:15.363.509 (EZ9999):  The error from device(chipId:3, dieId:0), serial number is 1, there is an exception of aivec error, core id is 5, error code = 0, dump info: pc start: 0x124c00dff000, current: 0x124c00dff860, vec error info: 0xf311fb8727, mte error info: 0x45418486a, ifu error info: 0x212c93fa00000, ccu error info: 0x17a9996f00000000, cube error info: 0, biu error info: 0, aic error mask: 0x6500020bd00028c, para base: 0x12c100d40c00.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill 4.log:1331:EZ9999[PID: 163479] 2026-04-14-05:08:15.364.016 (EZ9999):  The error from device(chipId:3, dieId:1), serial number is 1, there is an exception of aivec error, core id is 40, error code = 0, dump info: pc start: 0x124e00dff000, current: 0x124e00dff860, vec error info: 0xf11a9cf188, mte error info: 0xfb7710514a, ifu error info: 0x212c93fa00000, ccu error info: 0x1f5828a900000000, cube error info: 0, biu error info: O, aic error mask: 0x6500020bd00028c, para base: 0x12c100d40c00.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill 4.Log:1368:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 4.log:1400:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 7.log:3017:EZ9999[PID: 164628] 2026-04-14-05:34:12.369.755 (EZ9999): The error from device(chipId:6, dieId:0), serial number is 1, there is an exception of aivec error, core id is 33, error code = 0, dump info: pc start: 0x1258015ae000, current: 0x1258015aed74, vec error info: 0x740053222c, mte error info: 0x97103df5a0, ifu error info: 0x212c93f400000, ccu error info: 0x391c89ab00000000, cube error info: 0, biu error info: 0O, aic error mask: 0x6500020bd00028c, para base: 0x12c10Ocd6400.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill 7.log:3025:EZ9999[PID: 164629] 2026-04-14-05:34:12.369.742 (EZ9999):  The error from device(chipId:6, dieId:1), serial number is 1, there is an exception of aivec error, core id is 42, error code = 0, dump info: pc start: 0x125a015ae000, current: 0x125a015aed74, vec error info: 0xb91ae07b35, mte error info: 0xfc000670ef, ifu error info: 0x212c93f400000, ccu error info: 0x57c069b000000000, cube error info: 0, biu error info: O, aic error mask: 0x6500020bd00028c, para base: 0x12c10Ocd6400.[FUNC:PrintCoreInfo][FILE:device_error_core_proc.cc][LINE:347]
prefill 7.log:3062:RuntimeError: ACL stream synchronize failed, error code:507035
prefill 7.log:3094:RuntimeError: ACL stream synchronize failed, error code:507035
```

### Error plog

```text highlight=21
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.353.461 [stars engine.cc:1534]170327 ProcLogicCaReport:Task run failed, device id=13, stream id=43, task id=13145, sqe type=0(ffts), errType=0x1(task exception), sqSwStatus=0
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.369.720 device error core proc.cc:3211170327 AddExceptionReqInfo:add error register: core id=42, stream id=43, task id=13145
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.369.730 device error core proc.cc:3471170327 PrintCorelnfo:The error from device(chipld:6, dield:1), serial number is 1, there is an exception of aivec error, core id is 42, error code = O, dump info: pc start: 0x125a015ae000,current: 0x125a015aed74, vec error info: 0xb91ae07b35, mte error info: 0xfc000670ef, ifu error info: 0x212c93f400000, ccu error info: 0x57c069b000000000, cube error info: 0, biu error info: 0, aic error mask: 0x6500020bd00028c, para base: 0x12c100cd6400.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.369.774 device error core proc.cc:3601170327 PrintCorelnto:The extend into: errcode:(0, 0x8000, 0) errorStr: When the D-cache reads and writes data to the UB, the response value returned bv the bus is a non-zero value. fixp_error0 info: 0x670ef, fixp error1 info: 0xfc, fsmId:0, tslot:2, thread:0, ctxid:0, blk:2, sublk:0, subErrType:4.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.369.787 device error core proc.cc:4341170327 ProcessStarsCoreErrorInfo:devId=13, streamId=43, taskId=13145, MTE errorCode=0.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.369.795 davinci task.cc:2011170327 SetStarsResultForDavinciTask:AIV Kernel happen error, retCode=0x31.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.381.644 davinci kernel task.cc:15821170327 PreCheckTaskErr:Kernel task happen error retCode=0x31, vector core exception1.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.381.705 davinci kernel task.cc:14241170327 GetArasInfo:[AIC INFO] aras(0 to 9) after execute:0x3fffffb9000, 0, 0, 0x12c9323ff600, 0x12c93231ee00, 0x12c93f1d8800,0x12c93f3ff600,0x12c958200000,0x100000003, 0xaaaa00000001.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.381.710 [davinci kernel task.cc:1427]170327 GetArgsInfo:tilingKey = 0, print 1 Times totalLen=(10*8), argsSize=80, blockDim=3
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.381.717 [davinci kernel task.cc:1468]170327 PrintErrorInfoForDavinciTask:[AIC INFO] after execute:arqs print end
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.381.751 davinci kernel task.cc:14981170327 PrintErrorInfoForDavinciTask:[DFX INFO]Aicore kernel execute failed, device id=13, stream id=43, report stream id=43, task id=13145, flip num=56, fault kernel_name=alloc_extend_kernel_18, fault kernel info ext=alloc_extend_kernel, program id=141, hash=14069671779787989248.
[ERROR] IDEDD(164629,):2026-04-14-05:34:12.381.823 [dump manager.cpp:41][tid:170327] An exception callback message is received.
[ERROR] IDEDD(164629,):2026-04-14-05:34:12.381.971 [kernel info collector.cpp:384][tid:170327] Get error register information. coreNum=0
[ERROR] IDEDD(164629,):2026-04-14-05:34:12.381.981 kernel info collector.cpp:4771tid:1703271 It is Non-SuperKernel. functionCount=1, qlobalCount=1
[ERROR] IDEDD(164629,):2026-04-14-05:34:12.381.987 [dump args.cpp:668][tid:170327] In arqAddr[0x12c100cd6400]|arqSize[80]dfxAddr[(nil)]|dfxSize[0] has invalid attribute.
[ERROR] IDEDD(164629,):2026-04-14-05:34:12.383.894 [dump_printf.cpp:1118][tid:170327] infoAddr is null
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.908 [stream.cc:1332]170327 GetError:Stream Synchronize failed, stream id=43, retCode=0x31, [vector core exception].
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.911 [stream.cc:1335]170327 GetError:AIV Kernel happen error, retCode=0x31.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.929 [stream.cc:1335]170327 GetError:[AIC_INFO] after execute:args print end
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.936 stream.cc:13351170327 GetError: DFX INFO1Aicore kernel execute failed, device id=13, stream id=43, report stream id=43, task id=13145, tlip num=56,
 fault kernel_name=alloc_extend_kernel_18, fault kernel info ext=alloc_extend_kernel, program id=141, hash=14069671779787989248.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.943 [stream.cc:3549]170327 EnterFailureAbort:stream id=43 enter failure abort.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.973 [stars_engine.cc:1427]170327 StarsResumeRtsa:stop scheduling in abort failure mode: stream id=43, sq id=6,sq head=801, task id=13145, taskType=66.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.972 [stream.cc:1463]164629 SynchronizeExecutedTask:context is abort, status=0x715005e.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.978 [stream.cc:1516]164629 Synchronizelmpl:failed, stream_id=43, error=0x715005e
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.982 [api error.cc:1015]164629 StreamSynchronize:Stream synchronize failed, stream_id=43, timeout=-1ms.
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.991 [apic stream.cc:154]164629 rtStreamSynchronize:ErrCode=507035, desc=[vector core exception], InnerCode=0x715005e
[ERROR] RUNTIME(164629,):2026-04-14-05:34:12.383.997 [error_message_manage.cc:61]164629 FuncErrorReason:rtStreamSynchronize execution failed, reason=vector core exception
[ERROR] ASCENDCL(164629,):2026-04-14-05:34:12.384.269 [stream.cpp:140]164629 acIrtSynchronizeStreamImpl:synchronize stream failed, runtime result = 507035
```

### Cause

The `alloc_extend_kernel` operator appears to have a memory allocation issue. Pending resolution.

### Solution

Modify `sglang/srt/hardware_backend/npu/allocator_npu.py` to comment out the affected branch and use the else branch instead.

```python highlight=15-36
    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        ...
        if num_new_pages_item > len(self.free_pages):
            return None

        # if num_new_pages_item < 200:
        #     from sgl_kernel_npu.mem_cache.allocator import alloc_extend_kernel

        #     out_indices = torch.empty(
        #         (extend_num_tokens,),
        #         dtype=torch.int64,
        #         device=self.device,
        #     )
        #     max_num_extend_tokens = next_power_of_2(extend_num_tokens)
        #     bs = prefix_lens.shape[0]
        #     alloc_extend_kernel[(bs,)](
        #         prefix_lens,
        #         seq_lens,
        #         last_loc,
        #         self.free_pages,
        #         out_indices,
        #         next_power_of_2(bs),
        #         self.page_size,
        #         max_num_extend_tokens,
        #     )

        # else:
        out_indices = torch.empty(
            (extend_num_tokens,),
            dtype=torch.int32,
            device=self.device,
        )
        ...
```

## 4. Out of NPU memory

```text highlight=7
  File "/home/code/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 175, in calculate_pool_sizes
    return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 8, in __init__
  File "/home/code/sglang/python/sglang/srt/model_executor/pool_configurator.py", line 44, in __post_init__
    raise RuntimeError(msg)
RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.
```

### Solution

First, use the `npu-smi info` command to check the NPU memory usage.

If the NPUs are occupied by other processes, use `--base-gpu-id` to specify the starting device index.

If the NPUs are not occupied, you can use `--tp-size` to deploy across multiple devices, or increase the `--mem-fraction-static` value to allocate more memory to the KV cache pool. For detailed tuning guidance, see [Hyperparameter Tuning](/docs/advanced_features/hyperparameter_tuning).

## 5. How to update sgl-kernel-npu

### Solution

```bash
git clone https://github.com/sgl-project/sgl-kernel-npu.git

source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd sgl-kernel-npu
# Building Project
bash build.sh

pip install output/sgl_kernel_npu*.whl --force-reinstall

# (Optional) Confirm whether the import can be successfully
python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__path__)"

rm -rf sgl-kernel-npu
```

## 6. `[Errno 101] Network is unreachable` when downloading HuggingFace datasets

### Error message

```text highlight=1-2
'[Errno 101] Network is unreachable' thrown while requesting HEAD https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
Retrying in 1s [Retry 1/5].
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/bench_serving.py", line 2353, in <module>
    run_benchmark(args)
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/bench_serving.py", line 1848, in run_benchmark
    input_requests = get_dataset(args, tokenizer, model_id)
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/benchmark/datasets/__init__.py", line 44, in get_dataset
    return dataset.load(tokenizer=tokenizer, model_id=model_id)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/benchmark/datasets/random.py", line 45, in load
    return sample_random_requests(
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/benchmark/datasets/random.py", line 89, in sample_random_requests
    dataset_path = download_and_cache_hf_file(
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.11.14/lib/python3.11/site-packages/sglang/benchmark/utils.py", line 98, in download_and_cache_hf_file
    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  ...
RuntimeError: Cannot send a request, as the client has been closed.
[ERROR] 2026-05-18-11:58:31 (PID:215, Device:-1, RankID:-1) ERR99999 UNKNOWN application exception
```

### Cause

The machine cannot directly access the HuggingFace server due to network restrictions (firewall, proxy, or regional access limitations).

### Solution

- **Use an HF mirror site** — set the `HF_ENDPOINT` environment variable to a mirror (e.g., hf-mirror.com):

  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```

- **Use a proxy** — if you have an HTTP proxy available:

  ```bash
  export http_proxy=http://your-proxy:port
  export https_proxy=http://your-proxy:port
  ```

- **Download the dataset manually** — use a machine with network access to download the file, then transfer it to the target machine. Use `--dataset-path` to specify the local file path:

  ```bash
  python -m sglang.benchmark.server_traffic \
    --dataset-name random \
    --dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
    ...
  ```

## 7. Unexpected type fp8

### Cause

FP8 model is not supported.

### Solution

Replace model weights, e.g., switch Qwen/Qwen3.5-27B-FP8 to Eco-Tech/Qwen3.5-27B-w8a8-mtp.

## 8. Docker image versions: stable release vs. daily build

Docker images for Ascend NPU are available in two types:

- **Stable release** — validated version with a specific tag, e.g., `quay.io/ascend/sglang:v0.5.18-cann9.0.0-a3`.
  Recommended for production deployments.
- **Daily build** — includes the latest development changes. Daily builds can be found at
  [quay.io/ascend/sglang](https://quay.io/ascend/sglang), e.g., `quay.io/ascend/sglang:main-cann9.2.0-a3` (A3 Series)
  and `quay.io/ascend/sglang:main-cann9.2.0-950` (950PR/DT Series). Use this if you need the latest features or bug
  fixes that have not yet been included in a stable release.

{/* TODO: Interim explanation (CANN 9.2.0 has no stable release yet). Remove it and update the example image to the stable release once it is published. */}
CANN 9.2.0 has no stable release yet, so use the latest validated build instead, e.g.,
`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060`. These
`cann9.2.0-<device>-B<NN>` tags are validated builds, not stable releases.

If you encounter issues with a stable release, try switching to a daily build to see if the issue has been resolved in the latest development version.

## 9. Running containers without Ascend Docker Runtime

The container commands in this documentation select NPUs with `ASCEND_VISIBLE_DEVICES`, which requires
[Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime)
on the host. If the runtime cannot be installed (for example, no `root` access or the Docker daemon configuration is
restricted), pass the device nodes and driver mounts explicitly instead. The commands below are equivalent to the
runtime form: set `NAME` and `IMAGE` in the script header to your own container name and image, keep any
model-weights or cache mounts from the original command, and drop `-e ASCEND_VISIBLE_DEVICES=...`.

<Tabs>
  <Tab title="A3 Series">

```bash Command
# ============================================================
# Before running, update the following variables:
#   NAME: container name
#   IMAGE: SGLang container image
# ============================================================

NAME=sglang
IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060

# A full A3 Series node exposes /dev/davinci0 through /dev/davinci15 (one id per die)
docker run -itd --shm-size=16g --name "$NAME" \
--privileged=true --net=host \
-v /var/queue_schedule:/var/queue_schedule \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
--device=/dev/davinci0:/dev/davinci0 \
--device=/dev/davinci1:/dev/davinci1 \
--device=/dev/davinci2:/dev/davinci2 \
--device=/dev/davinci3:/dev/davinci3 \
--device=/dev/davinci4:/dev/davinci4 \
--device=/dev/davinci5:/dev/davinci5 \
--device=/dev/davinci6:/dev/davinci6 \
--device=/dev/davinci7:/dev/davinci7 \
--device=/dev/davinci8:/dev/davinci8 \
--device=/dev/davinci9:/dev/davinci9 \
--device=/dev/davinci10:/dev/davinci10 \
--device=/dev/davinci11:/dev/davinci11 \
--device=/dev/davinci12:/dev/davinci12 \
--device=/dev/davinci13:/dev/davinci13 \
--device=/dev/davinci14:/dev/davinci14 \
--device=/dev/davinci15:/dev/davinci15 \
--device=/dev/davinci_manager:/dev/davinci_manager \
--device=/dev/hisi_hdc:/dev/hisi_hdc \
--entrypoint=bash \
"$IMAGE"
```

  </Tab>
  <Tab title="950PR/DT Series">

```bash Command
# ============================================================
# Before running, update the following variables:
#   NAME: container name
#   IMAGE: SGLang container image
# ============================================================

NAME=sglang
IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B060

# A full 950PR/DT Series node exposes /dev/davinci0 through /dev/davinci7
docker run -itd --shm-size=16g --name "$NAME" \
--privileged=true --net=host \
-e ASCEND_USE_FIA=1 \
-v /var/queue_schedule:/var/queue_schedule \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
--device=/dev/davinci0:/dev/davinci0 \
--device=/dev/davinci1:/dev/davinci1 \
--device=/dev/davinci2:/dev/davinci2 \
--device=/dev/davinci3:/dev/davinci3 \
--device=/dev/davinci4:/dev/davinci4 \
--device=/dev/davinci5:/dev/davinci5 \
--device=/dev/davinci6:/dev/davinci6 \
--device=/dev/davinci7:/dev/davinci7 \
--device=/dev/davinci_manager:/dev/davinci_manager \
--device=/dev/hisi_hdc:/dev/hisi_hdc \
--entrypoint=bash \
"$IMAGE"
```

  </Tab>
</Tabs>

<Note>
`-e ASCEND_USE_FIA=1` in the 950PR/DT Series command above is required (see the examples in the
[installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation#create-docker-container)).
</Note>

## 10. How to install sgl-eval in an isolated venv

`pip install sgl-eval` installs into the active Python environment, which is usually the SGLang runtime environment
inside the container. To keep that environment unchanged, install the evaluation client in a dedicated virtual
environment. `sgl-eval` only sends HTTP requests to the service, so it does not need SGLang or TorchNPU in the same
environment.

```shell Command
python3 -m venv .venv-sgl-eval
source .venv-sgl-eval/bin/activate
pip install sgl-eval==0.1.3
```

Run the evaluation from the same shell, for example:

```shell Command
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:6688/v1 \
  --num-examples 10 --max-tokens 16384
```

The venv must be activated again in each new shell (`source .venv-sgl-eval/bin/activate`); run `deactivate` to leave
it. To remove the venv, delete the `.venv-sgl-eval` directory.

## 11. How to determine `<network-interface>` for `HCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`

In multi-node and PD-disaggregated deployments, `<network-interface>` is the actual name of the host NIC used for
inter-node communication (for example, `bond0`), not an IP address. The name depends on the host — use the method
below to find it; on a homogeneous cluster it is usually the same on every node. For single-node deployments, these
variables can be left unset.

The simplest way is to find the NIC that owns the node IP you set in `P_IP` / `D_IP`:

```bash Command
# Replace with the node IP used in P_IP / D_IP
ip -o -4 addr show | grep <your node ip>/ | awk '{print $2}'
```

This prints the interface name, for example `bond0`. Set it for both variables:

```bash Command
export GLOO_SOCKET_IFNAME=bond0
export HCCL_SOCKET_IFNAME=bond0
```

If you know the peer node IP, you can also ask the routing table which NIC reaches it. This prints only the interface
name as well:

```bash Command
ip route get <your peer ip> | grep -o "dev [^ ]*" | awk '{print $2}'
```

<Note>
`hostname -I` lists this node's IP addresses. Use the one that you set in `P_IP` / `D_IP`.
</Note>

## 12. `does not support splitting` error with PyTorch 2.13 (CANN 9.2.0 images)

### Error message

```text
RuntimeError: No backend for the parent process group or its backend does not support splitting
```

### Cause

The CANN 9.2.0 images upgrade PyTorch from 2.10 to 2.13. Starting from 2.13, `torch.distributed.device_mesh`
decides whether to create subgroups through `split_group` with `torch.accelerator.is_available()` instead of
`torch.cuda.is_available()`
([pytorch/pytorch@e41371c](https://github.com/pytorch/pytorch/commit/e41371ce3a045f4306e0816921d38060e666b697)).
On NPU this check now passes, so `init_device_mesh` enters `split_group`, but `ProcessGroupHCCL` does not
implement splitting (`supports_splitting` is `False`) and `split_group` raises. This mainly affects RL scenarios.

### Solution

This has been raised to the TorchNPU team and is being tracked there. Until it is fixed, use one of the following
workarounds:

1. Roll back to the PyTorch 2.10 component set — `torch` / `torch_npu` 2.10 with the matching CANN version.
2. Use the `cann9.1.0-a3-B105` image directly:

   ```bash
   docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.1.0-a3-B105
   ```

For the exact component versions inside each image build, see the
[image dependency manifest](https://ascend.github.io/sglang/).

## 13. `ImportError: libhccl.so: cannot open shared object file` when importing torch_npu

### Error message

```text highlight=9
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/usr/local/lib/python3.10/dist-packages/torch_npu/__init__.py", line 34, in <module>
    import torch_npu.npu
  File "/usr/local/lib/python3.10/dist-packages/torch_npu/npu/__init__.py", line 154, in <module>
    from torch_npu.utils import _should_print_warning
  File "/usr/local/lib/python3.10/dist-packages/torch_npu/utils/__init__.py", line 4, in <module>
    from torch_npu import _C
ImportError: libhccl.so: cannot open shared object file: No such file or directory. Please check that the cann package is installed. Please run 'source set_env.sh' in the CANN installation path.
```

When `torch` is imported first and the NPU backend is auto-loaded, the same
missing-library problem surfaces as:

```text
RuntimeError: Failed to load the backend extension: torch_npu. You can disable extension auto-loading with TORCH_DEVICE_BACKEND_AUTOLOAD=0.
```

### Cause

`torch_npu` links against the CANN runtime libraries (`libhccl.so`,
`libascendcl.so`, ...). These libraries are not on the linker search path
until the CANN environment script is sourced. On images where several CANN
versions are installed side by side (for example `cann-9.0.0` and
`cann-9.2.1` under `/usr/local/Ascend/`), the real `set_env.sh` lives inside
a nested version directory. Sourcing a wrong or partial script (such as the
toolkit script instead of the CANN runtime script) leaves `LD_LIBRARY_PATH`
without the CANN `lib64` directory, and the import fails even though CANN is
installed.

### Solution

Source the `set_env.sh` of the CANN runtime that matches your `torch_npu`
build, not just any script under `/usr/local/Ascend`:

```bash highlight=2-3
# Locate the actual library first, then source the matching environment script
find /usr/local/Ascend -name libhccl.so 2>/dev/null
source /usr/local/Ascend/cann-9.2.1/cann/set_env.sh
```

Verify the import succeeds and, separately, that devices are visible — a
successful import only proves the extension loads, not that an NPU is
reachable:

```bash
python3 -c "import torch, torch_npu; print(torch_npu.__version__, torch.npu.device_count())"
```

The printed version confirms the import; a positive device count confirms
the device is actually visible to the runtime.

If several CANN versions are installed, make sure the sourced version matches
the one `torch_npu` was built against; sourcing an older CANN than the runtime
that compiled `torch_npu` can lead to version mixing errors later. For a
permanent fix, add the `source` line to `~/.bashrc` or to the container
entrypoint.

Applies to CANN 9.x with TorchNPU 2.8 (verified on CANN 9.2.1, TorchNPU
2.8.0.post4; triton-ascend and sgl-kernel-npu are not involved in this
failure path).

## 14. `Could NOT find Python3 (missing: Development.Module)` when building sgl-kernel-npu

### Error message

```text highlight=3-4
-- Found Python3: /usr/bin/python3 (found version "3.10.12") found components: Interpreter
CMake Error at /usr/share/cmake-3.22/Modules/FindPackageHandleStandardArgs.cmake:230 (message):
  Could NOT find Python3 (missing: Python3_INCLUDE_DIRS Development
  Development.Module Development.Embed) (found version "3.10.12")
-- Configuring incomplete, errors occurred!
FAIL: Command failed (1); see build/cann/configure.log
```

### Cause

Building the wheel compiles host-side C++ extensions against the Python C
API, which needs `Python.h` and the development libraries. The interpreter
package alone does not ship them, so CMake finds the interpreter but fails
the `Development` component lookup, and configuration aborts before any
kernel is compiled.

### Solution

Install the development package matching the interpreter and re-run the
build:

```bash highlight=1,4
apt-get install -y python3-dev        # Ubuntu/Debian; other distros have an equivalent
ls /usr/include/python3.10/Python.h   # confirm the header now exists
cd sgl-kernel-npu
python3 setup.py --arch-version 2201 --ops all --artifact wheel
# (2201 covers A2/A3; use 3510 for A5-class devices)
```

Verified on an Atlas 800T A3 container (Ubuntu 22.04, aarch64), Python 3.10.12, torch 2.8.0, TorchNPU
2.8.0.post4, CANN 9.2.1 (triton-ascend not installed in this environment):
the failing configure was captured, then the same build of sgl-kernel-npu
main as of 2026-11-30 completed after installing `python3-dev`, with the
produced wheel passing its torch-library check. If you use a non-system Python (venv/conda), install the dev
headers for that exact interpreter instead (a conda `python=3.11` ships its
own headers, while the system `python3-dev` does not help a 3.11 venv).

## 15. DeepEP fails with `aclnnDispatchLayout ... not in libopapi.so`

### Error message

```text
RuntimeError: aclnnDispatchLayout or aclnnDispatchLayoutGetWorkspaceSize not in libopapi.so, or libopapi.so not found.
```

### Cause

DeepEP ships its own custom operator library (`deep_ep/vendors/hwcomputing/op_api/lib/libcust_opapi.so`) separately from CANN's `libopapi.so`. Newer `sgl-kernel-npu` builds register this vendor directory automatically on `import deep_ep`, but older or custom builds fail when CANN cannot resolve the operator—raising the error above in normal mode or crashing in low-latency mode.

### Solution

Prepend the DeepEP vendor directory to `ASCEND_CUSTOM_OPP_PATH` before launching SGLang, preserving any existing entries:

```bash Command
DEEP_EP_VENDOR_PATH=$(python3 -c "import deep_ep, os; print(os.path.join(os.path.dirname(deep_ep.__file__), 'vendors', 'hwcomputing'))")
export ASCEND_CUSTOM_OPP_PATH="${DEEP_EP_VENDOR_PATH}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
```

## 16. DeepEP assertion failures when per-rank token count exceeds default limits

### Error message

Prefill (normal mode):

```text
Failed: Assertion error ... deep_ep.cpp:<line> error message or error code is 'num_tokens (...) must not exceed the configured capacity (...), calculated as round (...) * per_round_tokens (...)'
```

Older DeepEP builds report `'topk_idx.size(0) <= round * per_round_tokens'`.

Decode (low-latency mode):

```text
Failed: Assertion error ... deep_ep.cpp:<line> error message or error code is 'num_max_dispatch_tokens_per_rank >= x.size(0)'
```

### Cause

DeepEP enforces separate per-rank token limits for normal and low-latency paths:

- **Prefill (normal mode)** is bounded by `DEEPEP_NORMAL_LONG_SEQ_ROUND * DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS` (defaults to `1 * 8192`). Both variables must be set together—setting only one triggers an assertion on `Buffer` initialization (`roundSet == tokensSet`). Valid ranges are `ROUND` in `[1, 256]`, `PER_ROUND_TOKENS` in `[32, 8192]`, with product `<= 131072`.
- **Decode (low-latency mode)** is bounded by `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` (defaults to `128`, hard cap `1024` in DeepEP).

### Solution

Configure both Prefill long-sequence variables together (plus combine support) and/or raise the Decode dispatch limit as needed:

```bash Command
# Prefill (normal mode): set both ROUND and PER_ROUND_TOKENS together
export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1

# Decode (low-latency mode): raise per-rank dispatch capacity
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
```

<Note>
If dispatch still fails with `CamMoeDispatchNormal do tiling failed, ret is -1`, increase the HCCL communication buffer via `DEEPEP_HCCL_BUFFSIZE` (or `HCCL_BUFFSIZE`). See [Environment Variables](/docs/hardware-platforms/ascend-npus/reference/environment_variables#used-in-deepep-ascend) and [Sizing the DeepEP dispatch buffer](/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning#sizing-the-deepep-dispatch-buffer) for defaults and memory/latency trade-offs.
</Note>
