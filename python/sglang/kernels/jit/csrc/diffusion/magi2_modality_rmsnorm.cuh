// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/optional.h>

#include <cmath>
#include <cstdint>

namespace sglang {
namespace {
constexpr int kWidth = 3072;
constexpr int kLanes = 32;
constexpr int kRowsPerBlock = 4;
constexpr int kVectorSize = 4;
constexpr int kVectorsPerRow = kWidth / kVectorSize;
constexpr int kNumStreams = 4;

static_assert(kLanes == 32, "warp reductions assume 32 lanes");
static_assert(kVectorSize == 4, "the reduction folds four adjacent values per lane");
static_assert(kVectorsPerRow % kLanes == 0, "row loops assume whole-warp strides");
static_assert(kNumStreams == 4, "mhc mixes exactly four streams");

using BFloat4 = device::AlignedVector<bf16_t, kVectorSize>;

SGL_DEVICE float aten_warp_inv_rms(const float accum[kVectorSize], float eps) {
  // Match ATen FP32 mean: fold each lane's four accumulators, then the warp.
  float sum = accum[0] + accum[1];
  sum += accum[2];
  sum += accum[3];
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  return rsqrtf(__shfl_sync(0xffffffff, sum, 0) * (1.0f / kWidth) + eps);
}

template <typename Weight>
struct ModalityWeights {
  const Weight* gamma;
  const int64_t* tags;
  int num_modalities;
};

template <typename Weight>
SGL_DEVICE void store_normed_row(
    const BFloat4* __restrict__ cached,
    float inv_rms,
    const ModalityWeights<Weight>& weights,
    int64_t row,
    BFloat4* __restrict__ output,
    int lane) {
  const int64_t modality = weights.tags ? weights.tags[row] : 0;
  if (uint64_t(modality) >= uint64_t(weights.num_modalities)) {
    __trap();
  }
  const Weight* gamma_row = weights.gamma + modality * kWidth;
  BFloat4* output_row = output + row * kVectorsPerRow;
  for (int j = lane; j < kVectorsPerRow; j += kLanes) {
    const BFloat4 value = cached[j];
    BFloat4 out;
#pragma unroll
    for (int k = 0; k < kVectorSize; ++k) {
      const float scaled = __bfloat162float(value[k]) * inv_rms;
      out[k] = __float2bfloat16_rn(scaled * static_cast<float>(gamma_row[j * kVectorSize + k]));
    }
    output_row[j] = out;
  }
}

template <typename Weight>
__global__ void modality_rmsnorm_kernel(
    const BFloat4* __restrict__ input,
    const ModalityWeights<Weight> weights,
    BFloat4* __restrict__ output,
    int64_t rows,
    float eps) {
  __shared__ BFloat4 row_cache[kRowsPerBlock][kVectorsPerRow];
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + warp;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * kVectorsPerRow;
  float accum[kVectorSize] = {};
  for (int j = lane; j < kVectorsPerRow; j += kLanes) {
    const BFloat4 value = input[base + j];
    row_cache[warp][j] = value;
#pragma unroll
    for (int k = 0; k < kVectorSize; ++k) {
      const float f = __bfloat162float(value[k]);
      accum[k] += f * f;
    }
  }
  const float inv_rms = aten_warp_inv_rms(accum, eps);
  store_normed_row(row_cache[warp], inv_rms, weights, row, output, lane);
}

template <typename Weight>
__global__ void mhc_mix_input_rmsnorm_kernel(
    const BFloat4* __restrict__ streams,
    const float* __restrict__ h_pre,
    int64_t h_pre_stride0,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ bias_pre,
    const ModalityWeights<Weight> weights,
    BFloat4* __restrict__ output,
    int64_t rows,
    float matmul_scale,
    float eps) {
  __shared__ BFloat4 row_cache[kRowsPerBlock][kVectorsPerRow];
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + warp;
  if (row >= rows) {
    return;
  }

  const float scale = alpha_pre[0] * matmul_scale;
  float gate[kNumStreams];
#pragma unroll
  for (int s = 0; s < kNumStreams; ++s) {
    const float z = scale * h_pre[row * h_pre_stride0 + s] + bias_pre[s];
    // Match gate.to(streams.dtype) before the stream mix.
    gate[s] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-z))));
  }

  const int64_t sbase = row * kNumStreams * kVectorsPerRow;
  float accum[kVectorSize] = {};
  for (int j = lane; j < kVectorsPerRow; j += kLanes) {
    const BFloat4 s0 = streams[sbase + 0 * kVectorsPerRow + j];
    const BFloat4 s1 = streams[sbase + 1 * kVectorsPerRow + j];
    const BFloat4 s2 = streams[sbase + 2 * kVectorsPerRow + j];
    const BFloat4 s3 = streams[sbase + 3 * kVectorsPerRow + j];
    BFloat4 mixed;
#pragma unroll
    for (int k = 0; k < kVectorSize; ++k) {
      const float m = gate[0] * __bfloat162float(s0[k]) + gate[1] * __bfloat162float(s1[k]) +
                      gate[2] * __bfloat162float(s2[k]) + gate[3] * __bfloat162float(s3[k]);
      mixed[k] = __float2bfloat16_rn(m);
      const float rounded = __bfloat162float(mixed[k]);
      accum[k] += rounded * rounded;
    }
    row_cache[warp][j] = mixed;
  }
  const float inv_rms = aten_warp_inv_rms(accum, eps);
  store_normed_row(row_cache[warp], inv_rms, weights, row, output, lane);
}

template <typename Weight>
ModalityWeights<Weight> verify_modality_weights(
    tvm::ffi::TensorView gamma,
    const tvm::ffi::Optional<tvm::ffi::TensorView>& modalities,
    host::SymbolicSize& rows,
    host::SymbolicDevice& device) {
  using namespace host;
  auto weight_size = SymbolicSize{"weight_size"};
  TensorMatcher({weight_size}).with_dtype<Weight>().template with_device<kDLCUDA>(device).verify(gamma);
  const auto size = weight_size.unwrap();
  CHECK_HOST(size == kWidth || (modalities.has_value() && size == 3 * kWidth))
      << "Expected one or three modality weights";

  const int64_t* tags = nullptr;
  if (modalities.has_value()) {
    TensorMatcher({rows}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(modalities.value());
    tags = static_cast<const int64_t*>(modalities.value().data_ptr());
  }
  return {static_cast<const Weight*>(gamma.data_ptr()), tags, static_cast<int>(size / kWidth)};
}

template <typename Weight>
void magi2_modality_rmsnorm(
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    float eps) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(input)
      .verify(output);
  CHECK_HOST(rows.unwrap() >= 16) << "Expected at least 16 rows";
  const auto weights = verify_modality_weights<Weight>(gamma, modalities, rows, device);
  LaunchKernel(div_ceil(rows.unwrap(), int64_t(kRowsPerBlock)), dim3(kLanes, kRowsPerBlock), device.unwrap())(
      modality_rmsnorm_kernel<Weight>,
      static_cast<const BFloat4*>(input.data_ptr()),
      weights,
      static_cast<BFloat4*>(output.data_ptr()),
      rows.unwrap(),
      eps);
}

template <typename Weight>
void magi2_mhc_mix_input_rmsnorm(
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView streams,
    tvm::ffi::TensorView h_pre,
    tvm::ffi::TensorView alpha_pre,
    tvm::ffi::TensorView bias_pre,
    tvm::ffi::TensorView gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    float matmul_scale,
    float eps) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto h_pre_stride0 = SymbolicSize{"h_pre_stride0"};
  auto device = SymbolicDevice{};
  TensorMatcher({rows, kNumStreams, kWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(streams);
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(alignof(BFloat4))
      .verify(output);
  TensorMatcher({rows, kNumStreams})
      .with_strides({h_pre_stride0, 1})
      .with_dtype<float>()
      .with_device<kDLCUDA>(device)
      .verify(h_pre);
  TensorMatcher({1}).with_dtype<float>().with_device<kDLCUDA>(device).verify(alpha_pre);
  TensorMatcher({kNumStreams}).with_dtype<float>().with_device<kDLCUDA>(device).verify(bias_pre);
  CHECK_HOST(rows.unwrap() >= 16) << "Expected at least 16 rows";
  CHECK_HOST(h_pre_stride0.unwrap() >= kNumStreams) << "Expected h_pre row stride >= 4";
  const auto weights = verify_modality_weights<Weight>(gamma, modalities, rows, device);
  LaunchKernel(div_ceil(rows.unwrap(), int64_t(kRowsPerBlock)), dim3(kLanes, kRowsPerBlock), device.unwrap())(
      mhc_mix_input_rmsnorm_kernel<Weight>,
      static_cast<const BFloat4*>(streams.data_ptr()),
      static_cast<const float*>(h_pre.data_ptr()),
      h_pre_stride0.unwrap(),
      static_cast<const float*>(alpha_pre.data_ptr()),
      static_cast<const float*>(bias_pre.data_ptr()),
      weights,
      static_cast<BFloat4*>(output.data_ptr()),
      rows.unwrap(),
      matmul_scale,
      eps);
}

}  // namespace

}  // namespace sglang
