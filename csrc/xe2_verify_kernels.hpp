// SPDX-License-Identifier: Apache-2.0
// Native Xe2 SYCL / CUTLASS kernels for Inkling 2 Mini C1 verifier optimization:
//   1. Phase 2 Step 2.2: High-bandwidth CUTLASS Xe2 DPAS FP8 verify prefix (`fa2_verify_prefix_xe2`)
//      supporting q_packed=24 and q_packed=32 (single-pass KV reads for Q_LEN=7/8, GQA=21/24!)
//   2. Phase 3 Step 3.1: Fused MoE router GEMV + top-8 + logsigmoid/softmax + SLM counting sort
//      (`moe_router_sort_small` and `moe_gemv_router_sort_small`)
#pragma once

#include <sycl/sycl.hpp>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include <tuple>

#include "csrc/xpu/attn/paged_kv_utils.h"
#include "csrc/xpu/attn/xe_2/paged_decode.hpp"

namespace InklingNVFP4 {

class PackVerifyQPrefixName;
class RouterGemvSmallName;
class RouterSortFusedSmallName;

// Custom exact epilogue for ReduceK == 1, Sink == false with multi-subgroup Q tiling
// (e.g. q32_4x1: Layout<4, 1, 1>, SGTileQ = 8). Fixes upstream DecodeFwdEpilogue's
// `q_row = thr_id` assumption which assumed SGTileQ >= 16 (single SG per 16 rows).
template <class CollectiveMainloop, class TileShapeO_, class TensorO_, class TensorLSE_>
class FastVerifyEpilogue {
 public:
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(cute::product(
      cute::take<1, 4>(cute::shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D =
      decltype(TensorO_{}(cute::append<cute::rank_v<TensorO_>>(cute::make_coord(cute::_, cute::_), 0)));
  using ElementO = typename TensorO_::value_type;

  using TensorLSE = TensorLSE_;
  using TensorLSE2D =
      decltype(TensorLSE_{}(cute::append<cute::rank_v<TensorLSE_>>(cute::make_coord(cute::_, cute::_), 0)));
  using ElementLSE = typename TensorLSE_::value_type;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  static constexpr bool Sink = false;
  using ElementSink = typename CollectiveMainloop::TensorQ::element_type;

  using ReduceK = decltype(cute::size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));
  static_assert(ReduceK::value == 1, "FastVerifyEpilogue requires ReduceK == 1");

  using SGTileShapeA = decltype(cute::atuple_coshape(FragA{}.tv_layout()));
  using SGTileShapeO = decltype(cute::take<0, 2>(SGTileShapeA{}));
  using TiledCopyO = decltype(cute::make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{}));

  struct Arguments {};
  struct Params {};
  struct SharedStorage {};

  static constexpr Params to_underlying_arguments(Arguments const&, void*) { return {}; }
  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) { return true; }
  CUTLASS_HOST_DEVICE FastVerifyEpilogue(Params const&, SharedStorage&) {}

  template <typename QVCoord, class TensorSink>
  CUTLASS_DEVICE void operator()(
      TensorO2D const& O,
      FragA& tArA,
      FragARow& tA_max,
      FragARow& tA_sum,
      QVCoord blk_qv,
      int thr_id,
      const TensorLSE2D& softmax_lse_accum,
      int idx_kv_split,
      int head_group_q,
      TensorSink&,
      int num_kv_splits,
      ElementLSE* ptr_lse = nullptr,
      int lse_stride = 0) {
    using namespace cute;
    constexpr float kLn2 = 0.6931471805599453f;

    int x_shift_o;
    auto O_al = cutlass::fmha::collective::align_block_2d_base<1>(O, x_shift_o);
    Tensor cO = cutlass::fmha::collective::make_shifted_identity_tensor<1>(O.shape(), x_shift_o);
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);
    TiledCopyO copy_o{O_al};
    auto thr_copy_o = copy_o.get_slice(thr_id);
    auto tOgO = thr_copy_o.partition_D(gO);

    constexpr int sg_q_rows = cute::size<0>(SGTileShapeO{});
    int base_row = cute::get<0>(tOgO(cute::_0{}, cute::_0{}, cute::_0{}));
    int lane = static_cast<int>(
        sycl::ext::oneapi::this_work_item::get_sub_group().get_local_id()[0]);
    int q_row = base_row + lane;
    bool row_valid = (lane < sg_q_rows) && (q_row < head_group_q);

    if (row_valid && (num_kv_splits > 1 || ptr_lse != nullptr)) {
      ElementLSE row_lse = static_cast<ElementLSE>(
          static_cast<float>(tA_max(0)) * kLn2 +
          sycl::log(static_cast<float>(tA_sum(0))));
      if (num_kv_splits > 1) {
        softmax_lse_accum(q_row, idx_kv_split) = row_lse;
      }
      if (ptr_lse != nullptr) {
        ptr_lse[q_row * lse_stride] = row_lse;
      }
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_sum.size(); ++i) {
      tA_sum(i) = ElementA(1) / tA_sum(i);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tArA.size(); ++i) {
      tArA(i) *= broadcast<0>(tA_sum, tArA, i);
    }

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    reorder(tArA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }
};

// Zero-allocation cached launcher for CUTLASS Xe2 paged decode (BF16 Q, FP8 E4M3 KV, FP32 O).
template <
    typename TileShapeQK,
    typename TileShapePV,
    typename TileShapeOutput,
    typename SubgroupLayoutQK,
    int PipelineStages = 1,
    bool UseFastEpilogue = false>
struct FastVerifyPrefixLauncher {
  using ElementQ = cute::bfloat16_t;
  using ElementK = cute::float_e4m3_t;
  using ElementV = cute::float_e4m3_t;
  using ElementO = float;
  using StrideQ = cute::Stride<int, cute::_1, int, int>;
  using StrideK = cute::Stride<int, cute::_1, int, int>;
  using StrideV = cute::Stride<cute::_1, int, int, int>;
  using StrideO = cute::Stride<int, cute::_1, int, int>;

  static constexpr int SGTileQ =
      cute::get<0>(cute::shape_div(TileShapeQK{}, cute::shape(SubgroupLayoutQK{})))();
  using MMAOperation = cute::XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using SubgroupLayoutPV =
      decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  static void launch(sycl::queue& queue, const vllm::xpu::xe2::paged_decode_args_t& args) {
    using namespace cute;
    constexpr bool VarLen = true;
    constexpr bool Paged = true;
    constexpr bool Causal = false;
    constexpr bool Local = false;
    constexpr bool Sink = false;

    static cutlass::KernelHardwareInfo hw_info = []() {
      cutlass::KernelHardwareInfo info;
      info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(info.device_id);
      return info;
    }();

    using ProblemShapeType = cutlass::fmha::kernel::DecodeProblemShape<VarLen>;
    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapeQK>,
        SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapePV>,
        SubgroupLayoutPV>::TiledMMA;

    constexpr int VTiles = ceil_div(get<1>(TileShapeOutput{}), get<1>(TileShapePV{}));

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(
          make_gmem_ptr(&val),
          make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorLSE = decltype(make_dummy_tensor(float{}, StrideO{}));

    using MainloopDispatchPolicy = cutlass::fmha::XeDefault<PipelineStages>;
    using CollectiveMainloop = cutlass::fmha::collective::DecodeFwdMainloop<
        MainloopDispatchPolicy,
        Paged,
        Causal,
        TiledMMAQK,
        TiledMMAPV,
        VTiles,
        TensorQ,
        TensorK,
        TensorV,
        void,
        void,
        void,
        Local>;

    using CollectiveEpilogue = cute::conditional_t<
        UseFastEpilogue,
        FastVerifyEpilogue<CollectiveMainloop, TileShapeOutput, TensorO, TensorLSE>,
        cutlass::fmha::collective::DecodeFwdEpilogue<
            CollectiveMainloop,
            TileShapeOutput,
            TensorO,
            TensorLSE,
            void,
            Sink>>;

    using FMHAKernel = cutlass::fmha::kernel::XeFMHAFwdSplitKVKernel<
        ProblemShapeType,
        CollectiveMainloop,
        CollectiveEpilogue,
        cutlass::fmha::kernel::DecodeTileScheduler>;

    using ReduceSplitKernel = cutlass::fmha::kernel::ReduceSplitK<
        ProblemShapeType,
        cutlass::fmha::kernel::XeReduceSplitKTileScheduler,
        FMHAKernel>;

    vllm::xpu::xe2::DecodeKernelLauncher<FMHAKernel, ReduceSplitKernel, VarLen> launcher;
    auto shape = launcher.initialize(args);

    typename FMHAKernel::Arguments arguments{
        {
            shape,
            reinterpret_cast<ElementQ*>(args.query),
            launcher.stride_Q,
            reinterpret_cast<ElementK*>(args.key),
            launcher.stride_K,
            reinterpret_cast<ElementV*>(args.value),
            launcher.stride_V,
            reinterpret_cast<ElementO*>(args.tem_out),
            launcher.stride_Oaccum,
            reinterpret_cast<float*>(args.softmax_lse_accum),
            launcher.stride_softmax_lse_accum,
            nullptr,
            nullptr,
            args.splits_per_seq,
            args.softmax_lse,
            args.lse_stride,
        },
        {args.sm_scale,
         args.k_scale,
         args.v_scale,
         static_cast<int*>(args.block_table),
         args.block_size,
         args.max_blocks_per_seq,
         args.total_seqlen_k,
         args.window_size_left,
         args.window_size_right,
         args.page_stride_elements},
        {},
        hw_info,
        args.num_kv_splits};

    typename ReduceSplitKernel::Arguments reduce_arg{
        {shape,
         reinterpret_cast<ElementO*>(args.out),
         launcher.stride_O,
         reinterpret_cast<ElementO*>(args.tem_out),
         launcher.stride_Oaccum,
         reinterpret_cast<float*>(args.softmax_lse_accum),
         launcher.stride_softmax_lse_accum,
         args.window_size_left,
         nullptr,
         args.splits_per_seq,
         args.softmax_lse,
         args.lse_stride},
        hw_info,
        args.num_kv_splits};

    auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
    auto reduce_params = ReduceSplitKernel::to_underlying_arguments(reduce_arg, nullptr);
    launcher.run(queue, params, reduce_params, args.num_kv_splits > 1);
  }
};

// High-bandwidth CUTLASS Xe2 DPAS bias-free prefix verify attention.
// Packs Q [T, H, 128] into q_packed [B, KV_H * Q_MAX * G, 128] and computes
// prefix_lens[b] = floor((max(0, cache_seqlens[b] - q_len - rel_extent + 1)) / PAGE) * PAGE,
// then runs single-pass Xe2 DPAS split-KV decode over [0, prefix_lens[b]).
//
// variant:
//   0 = q16_sg1x4 (stock reference policy: Shape<16, 64, 64>, Layout<1, 4, 1>)
//   1 = q32_sg2x2 (single-pass GQA<=32, kv_tile=32, 4 SGs, 32KB SLM: Layout<2, 2, 1>)
//   2 = q32_sg4x1 (single-pass GQA<=32, kv_tile=16, 4 SGs, 0B SLM, 1024 acc: Layout<4, 1, 1>)
//   3 = q32_sg4x2 (single-pass GQA<=32, kv_tile=32, 8 SGs, 32KB SLM, 1024 acc: Layout<4, 2, 1>)
void fa2_verify_prefix_xe2(
    torch::Tensor q,              // [T, H, 128] bf16
    torch::Tensor key_cache,      // [num_blocks, 64, KV_H, 128] float8_e4m3fn
    torch::Tensor value_cache,    // [num_blocks, 64, KV_H, 128] float8_e4m3fn
    torch::Tensor block_table,    // [B, max_pages] int32
    torch::Tensor cache_seqlens,  // [B] int32
    torch::Tensor cu_seqlens_q,   // [B+1] int32
    torch::Tensor q_packed,       // [B, KV_H * Q_MAX * G, 128] bf16
    torch::Tensor prefix_lens,    // [B] int32
    torch::Tensor cu_q_1,         // [B+1] int32 ([0, 1, ..., B])
    torch::Tensor prefix_out,     // [B, KV_H * Q_MAX * G, 128] bf16
    torch::Tensor prefix_lse,     // [KV_H * Q_MAX * G, B] fp32
    torch::Tensor temp_out,       // [B, S, KV_H * Q_MAX * G, 128] bf16
    torch::Tensor lse_accum,      // [B, KV_H * Q_MAX * G, S] fp32
    torch::Tensor ones_scale,     // [1] fp32
    double softmax_scale_d,
    int64_t max_query_len_i,
    int64_t rel_extent_i,
    int64_t num_splits_i,
    int64_t variant_i) {
  auto& queue = vllm::xpu::vllmGetQueue(q.device().index());
  const int B = static_cast<int>(cache_seqlens.size(0));
  const int H = static_cast<int>(q.size(1));
  const int D = static_cast<int>(q.size(2));
  const int num_blocks = static_cast<int>(key_cache.size(0));
  const int block_size = static_cast<int>(key_cache.size(1));
  const int KV_H = static_cast<int>(key_cache.size(2));
  const int G = H / KV_H;
  const int Q_MAX = static_cast<int>(max_query_len_i);
  const int E = static_cast<int>(rel_extent_i);
  const int num_heads_q_packed = KV_H * Q_MAX * G;
  const int num_splits = static_cast<int>(num_splits_i);

  // Step 1: Tiny 1-launch SYCL kernel to pack Q and compute page-aligned prefix_lens.
  // Each work-item copies 1 vector of 8 BF16 (16 bytes), 16 work-items per head row (D=128).
  const sycl::uint4* q_src = reinterpret_cast<const sycl::uint4*>(q.data_ptr());
  sycl::uint4* q_dst = reinterpret_cast<sycl::uint4*>(q_packed.data_ptr());
  const int32_t* seqlens_ptr = cache_seqlens.data_ptr<int32_t>();
  const int32_t* cu_q_ptr = cu_seqlens_q.data_ptr<int32_t>();
  int32_t* pre_ptr = prefix_lens.data_ptr<int32_t>();
  const int64_t q_stride_t_v = q.stride(0) >> 3;  // in uint4 (8 bf16)
  const int64_t q_stride_h_v = q.stride(1) >> 3;  // 16
  const int total_vecs = B * num_heads_q_packed * (D >> 3);
  const int wg = 256;
  const int ng = (total_vecs + wg - 1) / wg;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<PackVerifyQPrefixName>(
        sycl::nd_range<1>(static_cast<size_t>(ng) * wg, wg),
        [=](sycl::nd_item<1> it) {
          const int gid = static_cast<int>(it.get_global_id(0));
          if (gid < B) {
            const int q_len = cu_q_ptr[gid + 1] - cu_q_ptr[gid];
            int p = seqlens_ptr[gid] - q_len - E + 1;
            if (p < 0) p = 0;
            pre_ptr[gid] = (p / block_size) * block_size;
          }
          if (gid >= total_vecs) return;
          const int v = gid & 15;  // 0..15 for D=128
          const int row_id = gid >> 4;
          const int p_head = row_id % num_heads_q_packed;
          const int b = row_id / num_heads_q_packed;
          const int qg = Q_MAX * G;
          const int kv_h = p_head / qg;
          const int rem = p_head % qg;
          const int tok = rem / G;
          const int g = rem % G;

          const int q_start = cu_q_ptr[b];
          const int q_len = cu_q_ptr[b + 1] - q_start;
          if (tok < q_len) {
            const int64_t src_idx =
                static_cast<int64_t>(q_start + tok) * q_stride_t_v +
                static_cast<int64_t>(kv_h * G + g) * q_stride_h_v + v;
            q_dst[gid] = q_src[src_idx];
          } else {
            q_dst[gid] = sycl::uint4{0u, 0u, 0u, 0u};
          }
        });
  });

  // Step 2: Launch CUTLASS Xe2 DPAS paged decode over [0, prefix_lens[b]).
  const int page_stride_elements =
      static_cast<int>(get_paged_kv_cache_page_stride_elements(key_cache));
  int total_seqlen_k = num_blocks * block_size;
  int64_t effective_total = get_paged_kv_cache_effective_total_seqlen(key_cache);
  if (effective_total > total_seqlen_k) {
    total_seqlen_k = static_cast<int>(effective_total);
  }

  vllm::xpu::xe2::paged_decode_args_t args{};
  args.query = q_packed.data_ptr();
  args.key = key_cache.data_ptr();
  args.value = value_cache.data_ptr();
  args.out = prefix_out.data_ptr();
  args.tem_out = temp_out.data_ptr();
  args.softmax_lse_accum = lse_accum.data_ptr();
  args.block_table = block_table.data_ptr();
  args.cu_seqlens_q = cu_q_1.data_ptr();
  args.cu_seqlens_k = prefix_lens.data_ptr();
  args.max_queries = 1;
  args.max_keys = total_seqlen_k;
  args.total_seqlen_q = B;
  args.total_seqlen_k = total_seqlen_k;
  args.k_scale = ones_scale.data_ptr();
  args.v_scale = ones_scale.data_ptr();
  args.sm_scale = static_cast<float>(softmax_scale_d);
  args.sm_sink = nullptr;
  args.batch_size = B;
  args.num_heads_q = num_heads_q_packed;
  args.num_heads_k = KV_H;
  args.head_size = D;
  args.v_head_size = D;
  args.max_blocks_per_seq = static_cast<int>(block_table.size(1));
  args.block_size = block_size;
  args.window_size_left = -1;
  args.window_size_right = -1;
  args.is_varlen = true;
  args.is_paged = true;
  args.is_causal = false;
  args.is_local = false;
  args.is_sink = false;
  args.num_kv_splits = num_splits;
  args.k_stride_page = key_cache.stride(0);
  args.k_stride_seq = key_cache.stride(1);
  args.k_stride_heads = key_cache.stride(2);
  args.v_stride_page = value_cache.stride(0);
  args.v_stride_seq = value_cache.stride(1);
  args.v_stride_heads = value_cache.stride(2);
  args.q_stride_seq = q_packed.stride(0);
  args.q_stride_heads = q_packed.stride(1);
  args.q_stride_batch = 0;
  args.page_stride_elements = page_stride_elements;
  args.softmax_lse = prefix_lse.data_ptr<float>();
  args.lse_stride = static_cast<int>(prefix_lse.size(1));

  using namespace cute;
  (void)variant_i;
  FastVerifyPrefixLauncher<
      Shape<_32, _16, _64>, Shape<_32, _32, _16>, Shape<_32, _128>,
      Layout<Shape<_4, _1, _1>>, 1, true>::launch(queue, args);
}

// Phase 3 Step 3.1: Fused single-workgroup SYCL MoE router + SLM counting sort
// for M <= 32, E == 128, topk == 8.
static inline void launch_router_sort_small(
    sycl::queue& queue,
    const float* logits_ptr,
    const float* bias_ptr,
    const bool* pad_ptr,
    int32_t* ids_ptr,
    float* weights_ptr,
    int32_t* cnt_ptr,
    int32_t* ord_ptr,
    int32_t* inv_ptr,
    int32_t* atm_ptr,
    int M,
    float route_scale) {
  constexpr int E = 128;
  constexpr int TOPK = 8;
  constexpr int SG_SIZE = 16;
  constexpr int WG_SIZE = 512;  // 32 subgroups x 16 lanes
  const int routes = M * TOPK;

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> sm_cnt(sycl::range<1>(E + 1), cgh);
    sycl::local_accessor<int32_t, 1> sm_off(sycl::range<1>(E + 1), cgh);
    sycl::local_accessor<int32_t, 1> sm_ids(sycl::range<1>(256), cgh);

    cgh.parallel_for<RouterSortFusedSmallName>(
        sycl::nd_range<1>(WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          const int tid = static_cast<int>(it.get_local_id(0));
          const auto sg = it.get_sub_group();
          const int sg_id = tid / SG_SIZE;  // token index m (0..31)
          const int lane = tid % SG_SIZE;   // 0..15

          if (tid < 2) atm_ptr[tid] = 0;
          if (tid <= E) sm_cnt[tid] = 0;

          if (sg_id < M) {
            float lg[8];
            float sc[8];
            bool used[8];
            const float* row_lg = logits_ptr + static_cast<int64_t>(sg_id) * E;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int e = lane * 8 + k;
              float x = row_lg[e];
              lg[k] = x;
              float sig = 1.0f / (1.0f + sycl::exp(-x));
              sc[k] = sig + bias_ptr[e];
              used[k] = false;
            }

            auto is_better = [](float va, int ia, float vb, int ib) -> bool {
              bool na = sycl::isnan(va);
              bool nb = sycl::isnan(vb);
              if (na != nb) return na;
              if (na && nb) return ia < ib;
              if (va != vb) return va > vb;
              return ia < ib;
            };

            int top_idx[TOPK];
            float top_ls[TOPK];

            for (int r = 0; r < TOPK; ++r) {
              float best_v = -std::numeric_limits<float>::infinity();
              int best_i = E;
              int best_k = -1;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                if (!used[k]) {
                  int e = lane * 8 + k;
                  if (best_k < 0 || is_better(sc[k], e, best_v, best_i)) {
                    best_v = sc[k];
                    best_i = e;
                    best_k = k;
                  }
                }
              }

              float cur_v = best_v;
              int cur_i = best_i;
#pragma unroll
              for (int mask = 8; mask >= 1; mask >>= 1) {
                float ov = sycl::permute_group_by_xor(sg, cur_v, static_cast<uint32_t>(mask));
                int oi = sycl::permute_group_by_xor(sg, cur_i, static_cast<uint32_t>(mask));
                if (is_better(ov, oi, cur_v, cur_i)) {
                  cur_v = ov;
                  cur_i = oi;
                }
              }

              int owner_lane = cur_i >> 3;
              int owner_k = cur_i & 7;
              float my_win_lg = 0.0f;
              if (lane == owner_lane) {
                used[owner_k] = true;
                my_win_lg = lg[owner_k];
              }
              float win_lg = sycl::select_from_group(sg, my_win_lg, static_cast<uint32_t>(owner_lane));

              float ls = (win_lg >= 0.0f) ? (-sycl::log1p(sycl::exp(-win_lg)))
                                          : (win_lg - sycl::log1p(sycl::exp(win_lg)));
              top_idx[r] = cur_i;
              top_ls[r] = ls;
            }

            if (lane == 0) {
              float mx = top_ls[0];
#pragma unroll
              for (int r = 1; r < TOPK; ++r) mx = sycl::fmax(mx, top_ls[r]);
              float ex[TOPK];
              float denom = 0.0f;
#pragma unroll
              for (int r = 0; r < TOPK; ++r) {
                ex[r] = sycl::exp(top_ls[r] - mx);
                denom += ex[r];
              }
              float inv_denom = route_scale / denom;
              const bool padded = (pad_ptr && pad_ptr[sg_id]);
#pragma unroll
              for (int r = 0; r < TOPK; ++r) {
                const int route_id = sg_id * TOPK + r;
                ids_ptr[route_id] = top_idx[r];
                weights_ptr[route_id] = ex[r] * inv_denom;
                sm_ids[route_id] = padded ? E : top_idx[r];
              }
            }
          }

          it.barrier(sycl::access::fence_space::local_space);

          int my_e = E;
          if (tid < routes) {
            int e = sm_ids[tid];
            if (e < 0 || e >= E) e = E;
            my_e = e;
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                             sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                a(sm_cnt[my_e]);
            a.fetch_add(1);
          }
          it.barrier(sycl::access::fence_space::local_space);

          if (tid == 0) {
            int acc = 0;
            for (int e = 0; e <= E; ++e) {
              int c = sm_cnt[e];
              sm_off[e] = acc;
              acc += c;
              if (e < E) cnt_ptr[e] = c;
            }
          }
          it.barrier(sycl::access::fence_space::local_space);

          if (tid < routes) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                             sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                a(sm_off[my_e]);
            int pos = a.fetch_add(1);
            ord_ptr[pos] = tid;
            inv_ptr[tid] = pos;
          }
        });
  });
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_router_sort_small(
    torch::Tensor logits,
    torch::Tensor bias,
    c10::optional<torch::Tensor> is_padding,
    double route_scale_d) {
  auto& queue = vllm::xpu::vllmGetQueue(logits.device().index());
  const int M = static_cast<int>(logits.size(0));
  constexpr int E = 128;
  constexpr int TOPK = 8;
  const int routes = M * TOPK;
  auto i32_opts = logits.options().dtype(at::kInt);
  auto f32_opts = logits.options().dtype(at::kFloat);

  torch::Tensor ids = torch::empty({M, TOPK}, i32_opts);
  torch::Tensor weights = torch::empty({M, TOPK}, f32_opts);
  torch::Tensor counts = torch::empty({E}, i32_opts);
  torch::Tensor order = torch::empty({routes}, i32_opts);
  torch::Tensor inv_order = torch::empty({routes}, i32_opts);
  torch::Tensor atomic2 = torch::empty({2}, i32_opts);

  launch_router_sort_small(
      queue,
      logits.data_ptr<float>(),
      bias.data_ptr<float>(),
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr,
      ids.data_ptr<int32_t>(),
      weights.data_ptr<float>(),
      counts.data_ptr<int32_t>(),
      order.data_ptr<int32_t>(),
      inv_order.data_ptr<int32_t>(),
      atomic2.data_ptr<int32_t>(),
      M,
      static_cast<float>(route_scale_d));

  return std::make_tuple(ids, weights, counts, order, inv_order, atomic2);
}

// Phase 3 Step 3.1 (full fusion): BF16->FP32 router GEMV [M<=32, K] @ [128, K].T
// across 128 WGs (1 WG per expert, 128 threads = 8 subgroups x 16 lanes, 128-bit coalesced loads)
// immediately followed by RouterSortFusedSmallName.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_gemv_router_sort_small(
    torch::Tensor x,                          // [M, K] bf16 contiguous, K % 8 == 0
    torch::Tensor weight,                     // [128, K] bf16 contiguous
    torch::Tensor bias,                       // [128] fp32
    c10::optional<torch::Tensor> is_padding,  // optional [M] bool
    double route_scale_d) {
  auto& queue = vllm::xpu::vllmGetQueue(x.device().index());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  constexpr int E = 128;
  constexpr int TOPK = 8;
  const int routes = M * TOPK;
  const int K_vec = K >> 3;  // uint4 = 8 bf16

  auto i32_opts = x.options().dtype(at::kInt);
  auto f32_opts = x.options().dtype(at::kFloat);

  torch::Tensor logits = torch::empty({M, E}, f32_opts);
  torch::Tensor ids = torch::empty({M, TOPK}, i32_opts);
  torch::Tensor weights = torch::empty({M, TOPK}, f32_opts);
  torch::Tensor counts = torch::empty({E}, i32_opts);
  torch::Tensor order = torch::empty({routes}, i32_opts);
  torch::Tensor inv_order = torch::empty({routes}, i32_opts);
  torch::Tensor atomic2 = torch::empty({2}, i32_opts);

  const sycl::uint4* x_ptr = reinterpret_cast<const sycl::uint4*>(x.data_ptr());
  const sycl::uint4* w_ptr = reinterpret_cast<const sycl::uint4*>(weight.data_ptr());
  float* lg_ptr = logits.data_ptr<float>();

  constexpr int SG_SIZE = 16;
  constexpr int NUM_SG = 8;
  constexpr int WG_SIZE = NUM_SG * SG_SIZE;  // 128 threads per expert

  auto unpack_bf16_dot = [](sycl::uint4 a, sycl::uint4 b, float acc) -> float {
    uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()};
    uint32_t bv[4] = {b.x(), b.y(), b.z(), b.w()};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a0 = sycl::bit_cast<float>((av[i] & 0xFFFFu) << 16);
      float b0 = sycl::bit_cast<float>((bv[i] & 0xFFFFu) << 16);
      float a1 = sycl::bit_cast<float>(av[i] & 0xFFFF0000u);
      float b1 = sycl::bit_cast<float>(bv[i] & 0xFFFF0000u);
      acc = sycl::fma(a0, b0, acc);
      acc = sycl::fma(a1, b1, acc);
    }
    return acc;
  };

  queue.submit([&](sycl::handler& cgh) {
    // 8 subgroups x 8 tokens per chunk = 64 floats in SLM
    sycl::local_accessor<float, 1> sm_red(sycl::range<1>(NUM_SG * 8), cgh);

    cgh.parallel_for<RouterGemvSmallName>(
        sycl::nd_range<1>(static_cast<size_t>(E) * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          const int e = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const auto sg = it.get_sub_group();
          const int sg_id = lid / SG_SIZE;
          const int lane = lid % SG_SIZE;
          const sycl::uint4* w_row = w_ptr + static_cast<int64_t>(e) * K_vec;

          for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = ((M - m0) < 8) ? (M - m0) : 8;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = lid; k < K_vec; k += WG_SIZE) {
              sycl::uint4 wv = w_row[k];
              for (int mi = 0; mi < mc; ++mi) {
                sycl::uint4 xv = x_ptr[static_cast<int64_t>(m0 + mi) * K_vec + k];
                acc[mi] = unpack_bf16_dot(xv, wv, acc[mi]);
              }
            }
            for (int mi = 0; mi < mc; ++mi) {
              float s = sycl::reduce_over_group(sg, acc[mi], sycl::plus<float>());
              if (lane == 0) {
                sm_red[mi * NUM_SG + sg_id] = s;
              }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (lid < mc) {
              float total = 0.0f;
#pragma unroll
              for (int s = 0; s < NUM_SG; ++s) {
                total += sm_red[lid * NUM_SG + s];
              }
              lg_ptr[static_cast<int64_t>(m0 + lid) * E + e] = total;
            }
            if (m0 + 8 < M) {
              it.barrier(sycl::access::fence_space::local_space);
            }
          }
        });
  });

  launch_router_sort_small(
      queue,
      lg_ptr,
      bias.data_ptr<float>(),
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr,
      ids.data_ptr<int32_t>(),
      weights.data_ptr<float>(),
      counts.data_ptr<int32_t>(),
      order.data_ptr<int32_t>(),
      inv_order.data_ptr<int32_t>(),
      atomic2.data_ptr<int32_t>(),
      M,
      static_cast<float>(route_scale_d));

  return std::make_tuple(ids, weights, counts, order, inv_order, atomic2);
}

}  // namespace InklingNVFP4
