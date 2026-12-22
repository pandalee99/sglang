// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {
namespace {
constexpr int kHeadWidth = 128;
constexpr int kRotaryHalf = 48;
constexpr int kWarpsPerBlock = 8;
constexpr int kLanes = 32;
constexpr int kValuesPerLane = 4;

static_assert(kLanes == 32, "warp reductions assume 32 lanes");
static_assert(kHeadWidth == kLanes * kValuesPerLane, "one lane owns kValuesPerLane contiguous values");
static_assert(kRotaryHalf % kValuesPerLane == 0, "rotation pairs whole lanes");
static_assert(2 * kRotaryHalf <= kHeadWidth, "partial RoPE stays inside the head");

using BFloat4 = device::AlignedVector<bf16_t, kValuesPerLane>;

template <typename Weight>
struct QkNormWeights {
  const Weight* q_gamma;
  const Weight* k_gamma;
  const int64_t* tags;
  int num_modalities;
  float q_eps;
  float k_eps;
};

template <typename Weight>
SGL_DEVICE BFloat4 norm_rope_head(
    const BFloat4 packed,
    const float* __restrict__ rope_row,
    const QkNormWeights<Weight>& weights,
    bool is_q,
    int64_t token,
    int lane) {
  float values[kValuesPerLane];
#pragma unroll
  for (int i = 0; i < kValuesPerLane; ++i) {
    values[i] = __bfloat162float(packed[i]);
  }
  // ATen mean for the contiguous FP32 squares uses four adjacent values per lane.
  float sum = values[0] * values[0] + values[1] * values[1];
  sum += values[2] * values[2];
  sum += values[3] * values[3];
  constexpr unsigned kMask = 0xffffffff;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(kMask, sum, offset);
  }
  const float eps = is_q ? weights.q_eps : weights.k_eps;
  const float inv_rms = rsqrtf(__shfl_sync(kMask, sum, 0) * (1.0f / kHeadWidth) + eps);
  const int64_t modality = weights.tags ? weights.tags[token] : 0;
  if (uint64_t(modality) >= uint64_t(weights.num_modalities)) {
    __trap();
  }
  const int channel = lane * kValuesPerLane;
  const Weight* gamma = (is_q ? weights.q_gamma : weights.k_gamma) + modality * kHeadWidth + channel;

  const int half_lanes = kRotaryHalf / kValuesPerLane;
  const bool first_half = lane < half_lanes;
  const int pair_lane = first_half ? lane + half_lanes : lane - half_lanes;
  const int rope_channel = (first_half ? lane : pair_lane) * kValuesPerLane;

  BFloat4 output;
#pragma unroll
  for (int i = 0; i < kValuesPerLane; ++i) {
    // magi-2-preview keeps Q/K in FP32 from RMSNorm through partial RoPE before BF16 cast.
    const float normed = (values[i] * inv_rms) * static_cast<float>(gamma[i]);
    const float paired = __shfl_sync(kMask, normed, pair_lane);
    float rotated = normed;
    if (channel < 2 * kRotaryHalf) {
      const float sin_v = rope_row[rope_channel + i];
      const float cos_v = rope_row[kRotaryHalf + rope_channel + i];
      rotated = normed * cos_v + (first_half ? -paired : paired) * sin_v;
    }
    output[i] = __float2bfloat16_rn(rotated);
  }
  return output;
}

template <typename Weight>
__global__ void preview_qk_norm_rope_kernel(
    const BFloat4* __restrict__ qkv,
    const float* __restrict__ rope,
    const QkNormWeights<Weight> weights,
    BFloat4* __restrict__ q_out,
    BFloat4* __restrict__ k_out,
    int64_t tokens,
    int num_heads) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int qk_heads = 2 * num_heads;
  const int64_t token = idx / qk_heads;
  if (token >= tokens) {
    return;
  }
  const int rem = int(idx % qk_heads);
  const bool is_q = rem < num_heads;
  const int head = is_q ? rem : rem - num_heads;
  const int lane = threadIdx.x;
  const BFloat4 packed = qkv[(token * (3 * num_heads) + rem) * kLanes + lane];
  const BFloat4 output = norm_rope_head(
      packed, rope + token * (2 * kRotaryHalf), weights, is_q, token, lane);
  if (is_q) {
    q_out[(token * num_heads + head) * kLanes + lane] = output;
  } else {
    k_out[(token * num_heads + head) * kLanes + lane] = output;
  }
}

template <typename Weight>
__global__ void preview_qkv_norm_rope_pack_kernel(
    const BFloat4* __restrict__ qkv,
    const float* __restrict__ rope,
    const QkNormWeights<Weight> weights,
    BFloat4* __restrict__ packed_out,
    int64_t tokens,
    int num_heads,
    int world_size,
    int groups) {
  const int total_heads = 3 * num_heads;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int64_t token = idx / total_heads;
  if (token >= tokens) {
    return;
  }
  const int rem = int(idx % total_heads);
  const int role = rem / num_heads;
  const int head = rem % num_heads;
  const int lane = threadIdx.x;

  const int heads_per_rank = num_heads / world_size;
  const int group_heads = heads_per_rank / groups;
  const int rank = head / heads_per_rank;
  const int head_in_rank = head % heads_per_rank;
  const int group = head_in_rank / group_heads;
  const int local_head = head_in_rank % group_heads;

  // Destination layout: [groups, world_size, tokens, group_heads, 3 * head_dim].
  const int64_t dst_slot =
      (((static_cast<int64_t>(group) * world_size + rank) * tokens + token) * group_heads + local_head) * 3 + role;
  const BFloat4 packed = qkv[(token * total_heads + rem) * kLanes + lane];

  if (role == 2) {
    packed_out[dst_slot * kLanes + lane] = packed;
    return;
  }
  packed_out[dst_slot * kLanes + lane] = norm_rope_head(
      packed, rope + token * (2 * kRotaryHalf), weights, role == 0, token, lane);
}

template <typename Weight>
QkNormWeights<Weight> verify_qk_norm_inputs(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView rope,
    tvm::ffi::TensorView q_gamma,
    tvm::ffi::TensorView k_gamma,
    const tvm::ffi::Optional<tvm::ffi::TensorView>& modalities,
    int64_t num_heads,
    host::SymbolicSize& tokens,
    host::SymbolicDevice& device,
    float q_eps,
    float k_eps) {
  using namespace host;
  CHECK_HOST(num_heads > 0) << "Expected positive num_heads";
  TensorMatcher({tokens, 3 * num_heads * kHeadWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(qkv);
  TensorMatcher({tokens, 2 * kRotaryHalf}).with_dtype<float>().with_device<kDLCUDA>(device).verify(rope);
  auto weight_size = SymbolicSize{"weight_size"};
  TensorMatcher({weight_size})
      .with_dtype<Weight>()
      .template with_device<kDLCUDA>(device)
      .verify(q_gamma)
      .verify(k_gamma);
  const auto size = weight_size.unwrap();
  CHECK_HOST(tokens.unwrap() >= 16) << "Expected at least 16 tokens";
  CHECK_HOST(size == kHeadWidth || (modalities.has_value() && size == 3 * kHeadWidth))
      << "Expected one or three modality weights";

  const int64_t* tags = nullptr;
  if (modalities.has_value()) {
    TensorMatcher({tokens}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(modalities.value());
    tags = static_cast<const int64_t*>(modalities.value().data_ptr());
  }
  return {
      static_cast<const Weight*>(q_gamma.data_ptr()),
      static_cast<const Weight*>(k_gamma.data_ptr()),
      tags,
      static_cast<int>(size / kHeadWidth),
      q_eps,
      k_eps};
}

template <typename Weight>
void magi2_preview_qk_norm_rope(
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView k_out,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView rope,
    tvm::ffi::TensorView q_gamma,
    tvm::ffi::TensorView k_gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    float q_eps,
    float k_eps) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto num_heads = SymbolicSize{"num_heads"};
  auto device = SymbolicDevice{};
  TensorMatcher({tokens, num_heads, kHeadWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(q_out)
      .verify(k_out);
  const int64_t heads = num_heads.unwrap();
  const auto weights =
      verify_qk_norm_inputs<Weight>(qkv, rope, q_gamma, k_gamma, modalities, heads, tokens, device, q_eps, k_eps);
  LaunchKernel(
      div_ceil(tokens.unwrap() * 2 * heads, int64_t(kWarpsPerBlock)), dim3(kLanes, kWarpsPerBlock), device.unwrap())(
      preview_qk_norm_rope_kernel<Weight>,
      static_cast<const BFloat4*>(qkv.data_ptr()),
      static_cast<const float*>(rope.data_ptr()),
      weights,
      static_cast<BFloat4*>(q_out.data_ptr()),
      static_cast<BFloat4*>(k_out.data_ptr()),
      tokens.unwrap(),
      int(heads));
}

template <typename Weight>
void magi2_preview_qkv_norm_rope_pack(
    tvm::ffi::TensorView packed_out,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView rope,
    tvm::ffi::TensorView q_gamma,
    tvm::ffi::TensorView k_gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    int64_t num_heads,
    int64_t world_size,
    int64_t groups,
    float q_eps,
    float k_eps) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  CHECK_HOST(num_heads > 0 && world_size > 0 && groups > 0) << "Expected positive head/world/group counts";
  CHECK_HOST(num_heads % (world_size * groups) == 0) << "num_heads must be divisible by world_size * groups";
  const int64_t group_heads = num_heads / (world_size * groups);
  const auto weights =
      verify_qk_norm_inputs<Weight>(qkv, rope, q_gamma, k_gamma, modalities, num_heads, tokens, device, q_eps, k_eps);
  TensorMatcher({groups, world_size, tokens, group_heads, 3 * kHeadWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(packed_out);
  LaunchKernel(
      div_ceil(tokens.unwrap() * 3 * num_heads, int64_t(kWarpsPerBlock)),
      dim3(kLanes, kWarpsPerBlock),
      device.unwrap())(
      preview_qkv_norm_rope_pack_kernel<Weight>,
      static_cast<const BFloat4*>(qkv.data_ptr()),
      static_cast<const float*>(rope.data_ptr()),
      weights,
      static_cast<BFloat4*>(packed_out.data_ptr()),
      tokens.unwrap(),
      int(num_heads),
      int(world_size),
      int(groups));
}

}  // namespace

}  // namespace sglang
