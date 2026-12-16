// Modified copy of humming-kernels 0.1.18 include/humming/kernel/humming.cuh (Apache-2.0).
// SGLang header overlay on humming 0.1.18; see
// sglang/srt/layers/moe/moe_runner/humming_overlay.py. Changes: the main loop is instantiated per wgmma width
// (n8 .. n{block_m}) and the narrowest one covering the m-block's valid rows runs, so an expert's last, partly
// filled m-block issues no tensor work for its padding rows; and for a K padded past the last k32 slab
// (TP8 w2: 288 -> 320) the all-padding slabs' wgmma is not issued.

#pragma once

#include <humming/scheduler.cuh>
#include <humming/utils/all.cuh>

#include <humming/arith/epilogue_arith.cuh>
#include <humming/arith/mainloop_arith.cuh>

#include <humming/epilogue/pipeline.cuh>
#include <humming/memory/g2s_pipeline.cuh>
#include <humming/memory/s2r_pipeline.cuh>
#include <humming/mma/all.cuh>

#include <humming/datatype/dequant.cuh>


template <uint32_t kValue>
struct OvCompileTimeConstant {
  static constexpr uint32_t value = kValue;
};

template <uint32_t kIndex = 0, uint32_t kEnd, class Func>
CUDA_INLINE void ov_static_for(Func &&func) {
  if constexpr (kIndex < kEnd) {
    func(OvCompileTimeConstant<kIndex>{});
    ov_static_for<kIndex + 1, kEnd>(static_cast<Func &&>(func));
  }
}

// Runs func(OvCompileTimeConstant<g>) for the block's wgmma width: g 8-row groups, 0 = full block_m.
template <class MMA, class Func>
CUDA_INLINE void ov_dispatch_n_groups(const MMA &mma, Func &&func) {
  if constexpr (MMA::kNSelCapable) {
    bool done = false;
    ov_static_for<1, MMA::kNumNGroups>([&](auto groups) {
      if (!done && mma.num_n_groups == decltype(groups)::value) {
        func(groups);
        done = true;
      }
    });
    if (done) return;
  }
  func(OvCompileTimeConstant<0>{});
}

template <bool kUseTma>
class KernelTensorParamType {
public:
  using Type = std::conditional_t<kUseTma, CUtensorMap const, void *const>;
};

CUDA_INLINE const void *param_to_ptr(const CUtensorMap &x) { return &x; }
CUDA_INLINE const void *param_to_ptr(void *const &x) { return x; }


template <
    class MmaOpClass,
    class ProblemShape, class BlockShape, class WarpShape, class PadShape,
    class ElementA, class ElementQB, class ElementC, class ElementBS,
    class LayerConfig, class ComputeConfig, class TuningConfig>
__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaA>::Type A,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaB>::Type B,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaC>::Type C,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS>::Type AS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS2>::Type AS2,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS>::Type BS,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBZP>::Type BZP,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBias>::Type Bias,
    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS2>::Type BS2,
    const uint32_t *sorted_ids_ptr,
    const uint32_t *expert_ids_ptr,
    const uint32_t *num_tokens_padded_ptr,
    const uint32_t *expert_layout_ptr,
    CUtensorMap *tensor_map_buffer,
    int32_t *locks,
    uint32_t shape_m,
    uint32_t top_k,
    bool use_int64_expert_layout) {

  uint64_t debug_start_clock = debug_kernel_timer_start();
  constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;
  constexpr uint32_t kNumStages = TuningConfig::kNumStages;
  constexpr bool kUsePdl = TuningConfig::kUsePdl;

  using SharedStorage = SharedStorage<
      MmaOpClass, BlockShape, WarpShape, ElementA, ElementQB, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Ctx = KernelContext<
      MmaOpClass, ProblemShape, BlockShape, WarpShape, PadShape,
      ElementA, ElementQB, ElementC, ElementBS,
      LayerConfig, ComputeConfig, TuningConfig>;
  using Scheduler = Scheduler<Ctx>;
  using ProducerPipeline = ProducerPipeline<Ctx>;
  using ConsumerPipeline = ConsumerPipeline<Ctx>;
  using MainloopArithmetic = MainloopArithmetic<Ctx>;
  using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
  using MMA = Mma<Ctx, MainloopArithmetic>;
  using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;
  using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;

  extern __shared__ int4 shared_memory[];
  auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);

  const KernelParams params{
      shape_m, top_k, use_int64_expert_layout,
      param_to_ptr(A), param_to_ptr(B), param_to_ptr(AS), param_to_ptr(AS2), param_to_ptr(BS),
      param_to_ptr(BZP), param_to_ptr(Bias), param_to_ptr(C), param_to_ptr(BS2),
      sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr, expert_layout_ptr,
      tensor_map_buffer, locks};
  auto ctx = Ctx(smem, params);

  auto scheduler = Scheduler(ctx);
  auto mainloop_arith = MainloopArithmetic();
  auto epilogue_arith = EpilogueArithmetic();
  auto mma = MMA(ctx, mainloop_arith);
  auto epilogue = Epilogue(ctx, epilogue_arith);
  auto producer = ProducerPipeline(ctx);
  auto consumer = ConsumerPipeline(ctx);
  auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);

  // [sglang] K-tail skip: with K padded (PadShape::K, e.g. TP8 w2 K 288 -> 320), the k32 slabs of the last
  // k-block that lie wholly in the padding hold zero activations (zero-filled loads) and zero weights; their
  // wgmma is not issued. Data-parallel tiles whose accumulators need no promotion only.
  constexpr uint32_t kValidK = ProblemShape::K - PadShape::K;
  constexpr uint32_t kLastBlockValidK = kValidK - (ProblemShape::K / BlockShape::K - 1) * BlockShape::K;
  constexpr bool kSkipKTail = Ctx::kUseWgmma && !Ctx::kUseWgmmaSs && !Ctx::kUseStreamK && !Ctx::kUsePackedKLayout &&
                              MMA::final_regs_c_index() == 0 && PadShape::K > 0 &&
                              ProblemShape::K % BlockShape::K == 0 && kLastBlockValidK < BlockShape::K &&
                              kLastBlockValidK % Ctx::kPartMmaShapeK == 0;
  // [sglang] Also elide the all-padding K-tail HBM weight/scale loads on the last K-block
  // (TP8 w2: K 288..319 -> saves 33.4 MB B + 2.1 MB BS per layer, bitwise identical).
  constexpr bool kSkipKTailLoad = kSkipKTail && !Ctx::kUseTmaB && !Ctx::kUseTmaBS && !Ctx::kUseWarpSpec;
  constexpr uint32_t kTailLoadK = kSkipKTailLoad ? kLastBlockValidK : BlockShape::K;
  auto skip_k_slab = [&](uint32_t remaining_iters, uint32_t warp_iter_id) -> bool {
    if constexpr (kSkipKTail) {
      return remaining_iters == 1 && warp_iter_id * Ctx::kPartMmaShapeK + ctx.k_warp_offset() >= kLastBlockValidK;
    } else {
      return false;
    }
  };

  producer.init_mbarrier();
  mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();

  bool pdl_waited = false;
  while (scheduler.get_next_block()) {
    debug_kernel_timeout_check(debug_start_clock);
    mma.zero_accum();
    if constexpr (!Ctx::kIsIndexedGemm) __syncthreads();

    uint32_t &slice_iters = scheduler.slice_iters;
    constexpr uint32_t kStaticSliceIters = ProblemShape::K / BlockShape::K;
    const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
    producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);
    s2r_pipe.seek(scheduler.m_offset);
    if constexpr (Ctx::kUseTmaA) producer.prefetch_stage();
    epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);
    epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);

    if constexpr (TuningConfig::kUseTmaC) {
      tma_wait_store_group<0, true>();
      __syncthreads();
    }
    if constexpr (kUsePdl) {
      if (!pdl_waited) {
        griddepcontrol_wait();
        if (threadIdx.x == 0) griddepcontrol_launch_dependents();
        pdl_waited = true;
      }
    }
    constexpr bool kFullPrologue = !Ctx::kUseStreamK && !Ctx::kUseMBarrier && Ctx::kUseCpAsync &&
                                   kStaticSliceIters >= 2 && kStaticSliceIters <= kNumStages && kStaticSliceIters <= 7;
    if constexpr (kFullPrologue) {
      if constexpr (ConsumerPipeline::kHasChannelData) producer.load_channel_data_only();
      if constexpr (ProducerPipeline::kCanBatchAdvance) {
        producer.template load_stage_offset<false, true, BlockShape::K, 0>(0, true);
        ov_static_for<1, kStaticSliceIters>([&](auto st) {
          constexpr uint32_t sid = decltype(st)::value;
          constexpr uint32_t kLK = (kSkipKTailLoad && sid == kStaticSliceIters - 1) ? kTailLoadK : BlockShape::K;
          producer.template load_stage_offset<false, false, kLK, sid>(sid, true);
        });
      } else {
        producer.template load_stage<true, true, BlockShape::K>(0);
        unroll_for<1, kStaticSliceIters, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
          if constexpr (kSkipKTailLoad) {
            if (stage_id == kStaticSliceIters - 1) {
              producer.template load_stage<true, false, kTailLoadK>(stage_id, true);
            } else {
              producer.load_stage(stage_id, true);
            }
          } else {
            producer.load_stage(stage_id, true);
          }
        });
      }
      consumer.template wait_cp_async_groups<kStaticSliceIters - 1>();
    } else if constexpr (ProducerPipeline::kCanBatchAdvance && !Ctx::kUseStreamK && kStaticSliceIters >= kNumStages) {
      if constexpr (ConsumerPipeline::kHasChannelData && Ctx::kUseCpAsync && !Ctx::kUseMBarrier) {
        producer.load_channel_data_only();
      }
      producer.template load_stage_offset<false, true, BlockShape::K, 0>(0, true);
      ov_static_for<1, kNumStages - 1>([&](auto st) {
        constexpr uint32_t sid = decltype(st)::value;
        producer.template load_stage_offset<false, false, BlockShape::K, sid>(sid, true);
      });
      producer.template advance_stages<kNumStages - 1>();
      consumer.template wait_stage<true>(kNumStages);
    } else {
      producer.template load_stage<true, true, (kSkipKTailLoad && kStaticSliceIters == 1) ? kTailLoadK : BlockShape::K>(0);
      unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
        if constexpr (kSkipKTailLoad && kStaticSliceIters < kNumStages) {
          if (stage_id == kStaticSliceIters - 1) {
            producer.template load_stage<true, false, kTailLoadK>(stage_id, stage_id < num_slice_iters);
          } else {
            producer.load_stage(stage_id, stage_id < num_slice_iters);
          }
        } else {
          producer.load_stage(stage_id, stage_id < num_slice_iters);
        }
      });
      consumer.template wait_stage<true>(kNumStages);
    }
    s2r_pipe.template load_stage_iter<true>(0, 0);
    mma.transform_b(0, 0);

    // [sglang] One copy of the consume loop per wgmma width; full m-blocks run the kGroups = 0 copy (stock).
    auto mainloop = [&](auto groups_tag) {
      constexpr uint32_t kGroups = decltype(groups_tag)::value;
      // The MMA (mma.sync) path has no width variants.
      auto issue_mma = [&](uint32_t stage_id, uint32_t remaining_iters, uint32_t warp_iter_id) {
        if (skip_k_slab(remaining_iters, warp_iter_id)) return;
        // Split issue / wait is WGMMA-only.
        if constexpr (Ctx::kUseWgmma) mma.template issue<kGroups>(stage_id, warp_iter_id);
      };
      auto run_mma = [&](uint32_t stage_id, uint32_t remaining_iters, uint32_t warp_iter_id) {
        if (skip_k_slab(remaining_iters, warp_iter_id)) return;
        if constexpr (Ctx::kUseWgmma) mma.template run<kGroups>(stage_id, warp_iter_id);
        else mma.run(stage_id, warp_iter_id);
      };
      auto load_next_stage = [&](uint32_t target_stage, bool pred, bool is_tail) {
        if constexpr (kSkipKTailLoad) {
          if constexpr (kStaticSliceIters <= kNumStages) {
            producer.template load_stage<true, false, kTailLoadK>(target_stage, pred);
            return;
          }
          if (is_tail) {
            producer.template load_stage<true, false, kTailLoadK>(target_stage, pred);
            return;
          }
        }
        producer.load_stage(target_stage, pred);
      };
      auto consume_stage_fp = [&](auto stage_tag) {
        constexpr uint32_t stage_id = decltype(stage_tag)::value;
        constexpr uint32_t remaining_iters = kStaticSliceIters - stage_id;
        PRAGMA_UNROLL
        for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
          const bool skip_cur = skip_k_slab(remaining_iters, warp_iter_id);
          const bool has_next = !(remaining_iters == 1 && (warp_iter_id + 1 == Ctx::kWarpIters || skip_k_slab(remaining_iters, warp_iter_id + 1)));
          if constexpr (Ctx::kWgmmaSplitIssueWait) {
            if (!skip_cur) issue_mma(stage_id, remaining_iters, warp_iter_id);
            if constexpr (stage_id + 1 < kStaticSliceIters) {
              if (warp_iter_id == Ctx::kWarpIters - 1) consumer.template wait_cp_async_groups<kStaticSliceIters - 2 - stage_id>();
            }
            if (has_next) s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
            if (!skip_cur) mma.wait_and_promote(stage_id, warp_iter_id);
          } else {
            if constexpr (stage_id + 1 < kStaticSliceIters) {
              if (warp_iter_id == Ctx::kWarpIters - 1) consumer.template wait_cp_async_groups<kStaticSliceIters - 2 - stage_id>();
            }
            if (has_next) s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
            if (!skip_cur) run_mma(stage_id, remaining_iters, warp_iter_id);
          }
          if (has_next) {
            mma.transform_b(
                ((warp_iter_id + 1) % Ctx::kWarpIters) % 2,
                (warp_iter_id + 1) % Ctx::kWarpIters);
          }
        }
      };
      auto consume_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
        debug_kernel_timeout_check(debug_start_clock);
        const uint32_t remaining_iters = num_slice_iters - slice_iter;
        if (remaining_iters == 1) producer.load_channel();
        PRAGMA_UNROLL
        for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
          if constexpr (Ctx::kWgmmaSplitIssueWait) {
            issue_mma(stage_id, remaining_iters, warp_iter_id);
            if constexpr (Ctx::kWarpIters == 1) {
              // Refill a different stage; the current WGMMA stage stays live until wait.
              __syncthreads();
              if constexpr (kNumStages > 2)
                load_next_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages, remaining_iters == kNumStages);
            }
            if (warp_iter_id == Ctx::kWarpIters - 1 && remaining_iters > 1)
              consumer.wait_stage((stage_id + 1) % kNumStages);
            const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
            if (use_late_scale_prefetch)
              s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
            else
              s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
            mma.wait_and_promote(stage_id, warp_iter_id);
            if (use_late_scale_prefetch)
              s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);

            if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
              __syncthreads();
              if constexpr (kNumStages > 2)
                load_next_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages, remaining_iters == kNumStages);
            }
          } else {
            if constexpr (Ctx::kWarpIters == 1) {
              run_mma(stage_id, remaining_iters, warp_iter_id);
              __syncthreads();
              if constexpr (kNumStages > 2) {
                load_next_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages, remaining_iters == kNumStages);
              }
            }
            if (warp_iter_id == Ctx::kWarpIters - 1 && remaining_iters > 1) {
              consumer.wait_stage((stage_id + 1) % kNumStages);
            }
            constexpr bool kDeferScalePrefetch = Ctx::kUseWgmma && ElementA::kBits < 16 &&
                                                 (Ctx::kPreserveASForPromotion || Ctx::kPreserveBSForPromotion);
            if constexpr (kDeferScalePrefetch) {
              s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
              if constexpr (Ctx::kWarpIters > 1) run_mma(stage_id, remaining_iters, warp_iter_id);
              s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);
            } else {
              s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
              if constexpr (Ctx::kWarpIters > 1) run_mma(stage_id, remaining_iters, warp_iter_id);
            }
            if (Ctx::kWarpIters > 1 && warp_iter_id == Ctx::kWarpIters - 2) {
              __syncthreads();
              if constexpr (kNumStages > 2) {
                load_next_stage(stage_id + kNumStages - 1, remaining_iters >= kNumStages, remaining_iters == kNumStages);
              }
            }
          }
          mma.transform_b(
              ((warp_iter_id + 1) % Ctx::kWarpIters) % 2,
              (warp_iter_id + 1) % Ctx::kWarpIters);
        }
        if constexpr (kNumStages == 2) {
          load_next_stage(stage_id, remaining_iters > kNumStages, remaining_iters == kNumStages + 1);
        }
      };

      if constexpr (kFullPrologue) {
        ov_static_for<0, kStaticSliceIters>([&](auto st) { consume_stage_fp(st); });
        s2r_pipe.load_channel(scheduler.slice_id);
        __syncthreads();
        epilogue.template call<kGroups>(mma.final_regs_c_as_ptr());
      } else if constexpr (ProducerPipeline::kCanBatchAdvance && !Ctx::kUseStreamK && kStaticSliceIters >= kNumStages && !kSkipKTailLoad && kNumStages > 2 && TuningConfig::kConsumerStageUnroll >= kNumStages && Ctx::kWarpIters >= 2 && !Ctx::kWgmmaSplitIssueWait) {
        auto consume_stage_1bar = [&](auto stage_tag, uint32_t slice_iter, bool is_tail) {
          constexpr uint32_t stage_id = decltype(stage_tag)::value;
          const uint32_t remaining_iters = num_slice_iters - slice_iter;
          // channel data (as_c) already loaded in prologue with stage 0!
          PRAGMA_UNROLL
          for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
            if (warp_iter_id == Ctx::kWarpIters - 1 && remaining_iters > 1) {
              consumer.template wait_cp_async_groups<kNumStages - 3>();
              producer.template load_stage_offset<false, false, BlockShape::K, stage_id>(
                  stage_id + kNumStages - 1, !is_tail && remaining_iters >= kNumStages);
            }
            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
            run_mma(stage_id, remaining_iters, warp_iter_id);
            mma.transform_b(((warp_iter_id + 1) % Ctx::kWarpIters) % 2, (warp_iter_id + 1) % Ctx::kWarpIters);
          }
        };
        const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
        for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
          ov_static_for<0, kNumStages>([&](auto st) {
            consume_stage_1bar(st, cycle_id * kNumStages + decltype(st)::value, false);
          });
          producer.template advance_stages<kNumStages>();
        }
        constexpr uint32_t kTailStages = kStaticSliceIters % kNumStages;
        ov_static_for<0, kTailStages>([&](auto st) {
          constexpr uint32_t kSid = decltype(st)::value;
          consume_stage_1bar(st, num_full_stage_cycles * kNumStages + kSid, true);
        });
      } else {
        const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
        for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
          unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
            consume_stage(stage_id, cycle_id * kNumStages + stage_id);
          });
        }
        const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
        unroll_for<0, kNumStages, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
          if (stage_id < tail_stage_iters) {
            consume_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
          }
        });
      }
    };
    if constexpr (Ctx::kUseWgmma) {
      ov_dispatch_n_groups(mma, mainloop);
    } else {
      mainloop(OvCompileTimeConstant<0>{});
    }

    if constexpr (!kFullPrologue) {
      constexpr bool kChanInPrologue = ProducerPipeline::kCanBatchAdvance && !Ctx::kUseStreamK && kStaticSliceIters >= kNumStages && Ctx::kUseCpAsync && !Ctx::kUseMBarrier;
      if constexpr (kChanInPrologue) {
        if constexpr (Ctx::kUseCpAsync) cp_async_wait_group<0>();
        s2r_pipe.load_channel(scheduler.slice_id);
        __syncthreads();
      } else {
        consumer.wait_channel();
        s2r_pipe.load_channel(scheduler.slice_id);
        if constexpr (!ConsumerPipeline::kHasChannelData) __syncthreads();
      }
      epilogue.call(mma.final_regs_c_as_ptr());
    }
  }

  __syncthreads();
  if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {
    asm volatile("barrier.cluster.arrive;\n");
    asm volatile("barrier.cluster.wait;\n");
  }
};
