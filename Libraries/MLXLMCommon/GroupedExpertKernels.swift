// Grouped expert matrix-vector products for short speculative verifies.
//
// Ported from mlx-vlm pull request 2798, "Add grouped expert matvec kernel for Inkling 2 Mini"
// (Lucas Newman; `mlx_vlm/models/inkling2/grouped_experts.py`, MIT licence, Copyright (c) 2026
// Neywa Labs Inc, Abdur Rahim), itself adapted from mlx-serve. A verify of a few draft tokens
// sends several routes to the same expert; this kernel sorts the routes by expert and reads and
// decodes each expert's weight tile once for up to four routes, where `gather_qmm` reads it once
// per route.
//
// Every route keeps the pinned MLX one-vector `gather_qmv` reduction: the lane assignment, the
// values per lane (`qmv_fast` or `qmv`), the four-value dot grouping, the per-block scale (and
// affine bias) step, `simd_sum` and the output rounding, so each output equals the route's own
// `gather_qmm` product bit for bit. The MLX decode helpers are copied from mlx `fp4.h`, `fp8.h`,
// `fp_quantized.h` and `quantized.h` (MIT licence, Copyright (c) 2023-2026 Apple Inc.). Beyond
// mlx-vlm this port covers MXFP4 and 4/8-bit affine storage, and an optional per-expert float32
// product scale applied before rounding (NVFP4's tensor scale as a float32 product times
// `weight_scale_2` rounds it).

import Foundation
import MLX

private let groupedExpertHeader = """
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    // mlx fp4.h / fp8.h, decode only.
    struct gx_fp4_e2m1 {
      operator float16_t() thread {
        half converted = as_type<half>(ushort((bits & 7) << 9));
        converted *= 16384.0;
        return bits & 8 ? -converted : converted;
      }
      operator float() thread { return static_cast<float>(this->operator float16_t()); }
      uint8_t bits;
    };

    struct gx_fp8_e4m3 {
      operator float16_t() thread {
        uint16_t v = bits & 127;
        uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
        uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
        half converted = as_type<half>(u);
        return converted * 256.0;
      }
      operator float() thread { return static_cast<float>(this->operator float16_t()); }
      uint8_t bits;
    };

    struct gx_fp8_e8m0 {
      operator float() thread {
        uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
        return as_type<float>(out);
      }
      uint8_t bits;
    };

    // mlx fp_quantized.h Dequantize<bits> and dequantize_scale<float, group_size>.
    template <int bits>
    inline float gx_dequantize(uint8_t x) {
      if constexpr (bits == 8) {
        return float(*(thread gx_fp8_e4m3*)(&x));
      } else {
        return float(*(thread gx_fp4_e2m1*)(&x));
      }
    }

    template <int group_size>
    inline float gx_scale(uint8_t s) {
      if constexpr (group_size == 16) {
        return float(*(thread gx_fp8_e4m3*)(&s));
      } else {
        return float(*(thread gx_fp8_e8m0*)(&s));
      }
    }

    // V routes of one expert, four output rows of one SIMD group: fp_qmv(_fast)_impl per route.
    template <typename T, int V, int BITS, int GS, int P, int K, int N, bool HAS_SCALE>
    inline void gx_fp_tile(
        const device T* x, const device uint32_t* w, const device uint8_t* s, device T* out,
        thread const int* src, thread const int* dst, int expert, int row, uint lane,
        float factor) {
      constexpr int WB = K * BITS / 8;
      constexpr int SG = K / GS;
      const size_t channel = size_t(expert) * N + row;
      const device uint8_t* packed = (const device uint8_t*)w + channel * WB;
      const device uint8_t* scale = s + channel * SG;
      float result[V][4];
      for (int v = 0; v < V; ++v) {
        for (int r = 0; r < 4; ++r) { result[v][r] = 0.0f; }
      }
      for (int block = 0; block < K; block += 32 * P) {
        const int col = block + int(lane) * P;
        // A lane past K adds nothing, as MLX's guarded last block (K % P == 0).
        if (col >= K) { break; }
        float x_thread[V][P];
        for (int v = 0; v < V; ++v) {
          const device T* xv = x + size_t(src[v]) * K + col;
          for (int i = 0; i < P; ++i) { x_thread[v][i] = xv[i]; }
        }
        for (int r = 0; r < 4; ++r) {
          const device uint8_t* wl = packed + r * WB + col * BITS / 8;
          const float sc = gx_scale<GS>(scale[r * SG + col / GS]);
          float decoded[P];
          if constexpr (BITS == 4) {
            const device uint16_t* ws = (const device uint16_t*)wl;
            for (int i = 0; i < P / 4; ++i) {
              decoded[4 * i] = gx_dequantize<4>(ws[i]);
              decoded[4 * i + 1] = gx_dequantize<4>(ws[i] >> 4);
              decoded[4 * i + 2] = gx_dequantize<4>(ws[i] >> 8);
              decoded[4 * i + 3] = gx_dequantize<4>(ws[i] >> 12);
            }
          } else {
            for (int i = 0; i < P; ++i) { decoded[i] = gx_dequantize<8>(wl[i]); }
          }
          for (int v = 0; v < V; ++v) {
            float accum = 0;
            if constexpr (BITS == 4) {
              for (int i = 0; i < (P / 4); i++) {
                accum +=
                    (x_thread[v][4 * i] * decoded[4 * i] +
                     x_thread[v][4 * i + 1] * decoded[4 * i + 1] +
                     x_thread[v][4 * i + 2] * decoded[4 * i + 2] +
                     x_thread[v][4 * i + 3] * decoded[4 * i + 3]);
              }
            } else {
              for (int i = 0; i < P; i++) { accum += x_thread[v][i] * decoded[i]; }
            }
            result[v][r] += sc * accum;
          }
        }
      }
      for (int v = 0; v < V; ++v) {
        for (int r = 0; r < 4; ++r) {
          const float total = simd_sum(result[v][r]);
          if (lane == 0) {
            if constexpr (HAS_SCALE) {
              out[size_t(dst[v]) * N + row + r] = static_cast<T>(total * factor);
            } else {
              out[size_t(dst[v]) * N + row + r] = static_cast<T>(total);
            }
          }
        }
      }
    }

    // The affine analogue: qmv(_fast)_impl per route (load_vector's pre-scaled x and its sum,
    // qdot's masked weights, `scale * accum + sum * bias`).
    template <typename T, int V, int BITS, int GS, int P, int K, int N>
    inline void gx_affine_tile(
        const device T* x, const device uint32_t* w, const device T* s, const device T* b,
        device T* out, thread const int* src, thread const int* dst, int expert, int row,
        uint lane) {
      constexpr int WB = K * BITS / 8;
      constexpr int SG = K / GS;
      const size_t channel = size_t(expert) * N + row;
      const device uint8_t* packed = (const device uint8_t*)w + channel * WB;
      const device T* scale = s + channel * SG;
      const device T* bias = b + channel * SG;
      float result[V][4];
      for (int v = 0; v < V; ++v) {
        for (int r = 0; r < 4; ++r) { result[v][r] = 0.0f; }
      }
      for (int block = 0; block < K; block += 32 * P) {
        const int col = block + int(lane) * P;
        if (col >= K) { break; }
        float x_thread[V][P];
        float x_sum[V];
        for (int v = 0; v < V; ++v) {
          const device T* xv = x + size_t(src[v]) * K + col;
          float sum = 0;
          if constexpr (BITS == 4) {
            for (int i = 0; i < P; i += 4) {
              sum += float(xv[i]) + float(xv[i + 1]) + float(xv[i + 2]) + float(xv[i + 3]);
              x_thread[v][i] = xv[i];
              x_thread[v][i + 1] = xv[i + 1] / 16.0f;
              x_thread[v][i + 2] = xv[i + 2] / 256.0f;
              x_thread[v][i + 3] = xv[i + 3] / 4096.0f;
            }
          } else {
            for (int i = 0; i < P; i++) {
              sum += xv[i];
              x_thread[v][i] = xv[i];
            }
          }
          x_sum[v] = sum;
        }
        for (int r = 0; r < 4; ++r) {
          const device uint8_t* wl = packed + r * WB + col * BITS / 8;
          const float sc = scale[r * SG + col / GS];
          const float bi = bias[r * SG + col / GS];
          for (int v = 0; v < V; ++v) {
            float accum = 0;
            if constexpr (BITS == 4) {
              const device uint16_t* ws = (const device uint16_t*)wl;
              for (int i = 0; i < (P / 4); i++) {
                accum +=
                    (x_thread[v][4 * i] * (ws[i] & 0x000f) +
                     x_thread[v][4 * i + 1] * (ws[i] & 0x00f0) +
                     x_thread[v][4 * i + 2] * (ws[i] & 0x0f00) +
                     x_thread[v][4 * i + 3] * (ws[i] & 0xf000));
              }
            } else {
              for (int i = 0; i < P; i++) { accum += x_thread[v][i] * wl[i]; }
            }
            result[v][r] += sc * accum + x_sum[v] * bi;
          }
        }
      }
      for (int v = 0; v < V; ++v) {
        for (int r = 0; r < 4; ++r) {
          const float total = simd_sum(result[v][r]);
          if (lane == 0) { out[size_t(dst[v]) * N + row + r] = static_cast<T>(total); }
        }
      }
    }
    """

/// One threadgroup per sorted route; only the first route of each expert's run works, over the
/// run in chunks of up to four routes.
private func groupedExpertSource(preamble: String = "", tile: String) -> String {
    """
        const int first = int(threadgroup_position_in_grid.z);
        const int expert = int(experts[first]);
        if (first > 0 && int(experts[first - 1]) == expert) { return; }
        int end = first + 1;
        const int routes = int(experts_shape[0]);
        while (end < routes && int(experts[end]) == expert) { ++end; }
        const int row = int(threadgroup_position_in_grid.y) * 8
            + int(simdgroup_index_in_threadgroup) * 4;
        const uint lane = thread_index_in_simdgroup;
        \(preamble)
        for (int begin = first; begin < end; begin += 4) {
            const int count = min(4, end - begin);
            int src[4];
            int dst[4];
            for (int i = 0; i < count; ++i) {
                src[i] = int(source[begin + i]);
                dst[i] = int(destination[begin + i]);
            }
            switch (count) {
    """
        + (1 ... 4).map { "        case \($0): \(tile.replacingOccurrences(of: "{V}", with: "\($0)")) break;" }
        .joined(separator: "\n")
        + "\n        }\n    }\n"
}

private final class GroupedExpertKernels: @unchecked Sendable {
    static let shared = GroupedExpertKernels()

    let floatingPoint = MLXFast.metalKernel(
        name: "grouped_expert_fp_qmv",
        inputNames: ["x", "w", "s", "g", "experts", "source", "destination"],
        outputNames: ["out"],
        source: groupedExpertSource(
            preamble: "const float factor = HAS_SCALE ? float(g[expert]) : 1.0f;",
            tile:
                "gx_fp_tile<T, {V}, BITS, GS, P, K, N, HAS_SCALE>(x, w, s, out, src, dst, expert, row, lane, factor);"
        ),
        header: groupedExpertHeader)

    let affine = MLXFast.metalKernel(
        name: "grouped_expert_affine_qmv",
        inputNames: ["x", "w", "s", "b", "experts", "source", "destination"],
        outputNames: ["out"],
        source: groupedExpertSource(
            tile: "gx_affine_tile<T, {V}, BITS, GS, P, K, N>(x, w, s, b, out, src, dst, expert, row, lane);"),
        header: groupedExpertHeader)
}

/// Grouped expert matrix-vector products that equal `gatherQuantizedMM` route by route (see the
/// file comment). Callers fall back to `gatherQuantizedMM` when ``project`` returns nil.
public enum GroupedExpertMatvec {
    /// Routes per call the kernel takes: eight draft tokens at top-8.
    public static let maximumRoutes = 64

    /// The values each lane reduces per block in the pinned MLX `gather_qmv` for this projection
    /// (`qmv_fast` takes two packs, `qmv` one; `quantized.cpp` `qmv_fast_k_alignment`), or nil
    /// when the grouped kernel does not reproduce that kernel's reduction: other bit widths or
    /// modes, output rows not a multiple of 8 (the `qmv` last-tile shift), or a lane's values
    /// not whole inside the input (`load_vector_safe`) or inside one scale group.
    public static func valuesPerLane(
        mode: QuantizationMode, bits: Int, groupSize: Int, inputDims: Int, outputDims: Int
    ) -> Int? {
        switch (mode, bits, groupSize) {
        case (.nvfp4, 4, 16), (.mxfp4, 4, 32), (.mxfp8, 8, 32): break
        case (.affine, 4, _), (.affine, 8, _): break
        default: return nil
        }
        let pack = 32 / bits
        let perLane = inputDims % (pack * 2 * 32) == 0 ? 2 * pack : pack
        guard inputDims > 0, outputDims > 0, outputDims % 8 == 0, inputDims % perLane == 0,
            groupSize % perLane == 0, inputDims % groupSize == 0
        else { return nil }
        return perLane
    }

    /// `out[destination[i]] = x[source[i]] . W[experts[i]]^T` for every route `i`, `[routes, N]`
    /// in `x`'s dtype, or nil when the kernel does not cover the inputs.
    ///
    /// - Parameters:
    ///   - x: `[vectors, K]`.
    ///   - weight: `[experts, N, K * bits / 32]` uint32; `scales` `[experts, N, K / groupSize]`
    ///     (uint8 for the floating-point modes, `x`'s dtype for affine); `biases` the same, affine
    ///     only.
    ///   - productScale: floating-point modes only: a float32 `[experts]` factor the float32
    ///     product of each route's expert is multiplied by before it is rounded to `x`'s dtype.
    ///   - experts: the routes' experts, sorted ascending (`[routes]`); `source` the row of `x`
    ///     each route reads; `destination` the output row it writes. Destinations must be
    ///     distinct and cover `0 ..< routes`.
    public static func project(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?,
        productScale: MLXArray?, mode: QuantizationMode, bits: Int, groupSize: Int,
        experts: MLXArray, source: MLXArray, destination: MLXArray
    ) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, x.ndim == 2,
            [.bfloat16, .float16, .float32].contains(x.dtype),
            weight.ndim == 3, weight.dtype == .uint32, scales.ndim == 3
        else { return nil }
        let (k, n, count) = (x.dim(1), weight.dim(1), weight.dim(0))
        let routes = experts.size
        guard
            let perLane = valuesPerLane(
                mode: mode, bits: bits, groupSize: groupSize, inputDims: k, outputDims: n),
            weight.dim(2) * 32 == k * bits, scales.shape == [count, n, k / groupSize],
            (1 ... maximumRoutes).contains(routes), experts.ndim == 1,
            source.shape == [routes], destination.shape == [routes],
            n <= Int(Int32.max) / 8
        else { return nil }
        let template: [(String, any KernelTemplateArg)] = [
            ("T", x.dtype), ("BITS", bits), ("GS", groupSize), ("P", perLane), ("K", k), ("N", n),
        ]
        let grid = (32, n / 8 * 2, routes)
        let routing = [experts.asType(.int32), source.asType(.int32), destination.asType(.int32)]
        if mode == .affine {
            guard let biases, productScale == nil, scales.dtype == x.dtype, biases.dtype == x.dtype,
                biases.shape == scales.shape
            else { return nil }
            return GroupedExpertKernels.shared.affine(
                [x, weight, scales, biases] + routing, template: template, grid: grid,
                threadGroup: (32, 2, 1), outputShapes: [[routes, n]], outputDTypes: [x.dtype])[0]
        }
        guard biases == nil, scales.dtype == .uint8 else { return nil }
        if let productScale {
            guard productScale.shape == [count] else { return nil }
        }
        // An unread one-element factor when there is no product scale (an input array may not be
        // empty); a 1-D input is indexed as a pointer in either address space.
        let factor = productScale?.asType(.float32) ?? MLXArray([Float(1)])
        return GroupedExpertKernels.shared.floatingPoint(
            [x, weight, scales, factor] + routing,
            template: template + [("HAS_SCALE", productScale != nil)], grid: grid,
            threadGroup: (32, 2, 1), outputShapes: [[routes, n]], outputDTypes: [x.dtype])[0]
    }
}
