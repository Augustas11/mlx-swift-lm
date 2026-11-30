import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The grouped expert kernel of a speculative verify (``GroupedExpertMatvec``, ported from
/// mlx-vlm pull request 2798): every route must equal its own `gather_qmm` product bit for bit,
/// for each expert storage Inkling 2 serves (NVFP4 with its tensor scale, MXFP8, MXFP4, 4- and
/// 8-bit affine), at Mini's projection widths and at a width that takes MLX's `qmv_fast` lanes.
/// GPU only: set `INKLING2_GPU_TESTS=1`. ``testGroupedPathFallsBackWhereItDoesNotApply`` runs
/// anywhere.
final class Inkling2GroupedExpertsTests: XCTestCase {

    private func requireGPU() throws {
        guard ProcessInfo.processInfo.environment["INKLING2_GPU_TESTS"] == "1" else {
            throw XCTSkip("INKLING2_GPU_TESTS is not set")
        }
    }

    private static let formats: [Inkling2ExpertFormat] = [
        .nvfp4, .mxfp8, Inkling2ExpertFormat(mode: .mxfp4, bits: 4, groupSize: 32),
        Inkling2ExpertFormat(mode: .affine, bits: 4, groupSize: 64),
        Inkling2ExpertFormat(mode: .affine, bits: 8, groupSize: 32),
    ]

    private func name(_ format: Inkling2ExpertFormat) -> String {
        "\(format.mode.rawValue)\(format.bits)g\(format.groupSize)"
    }

    /// Random stacked weights for `projection`, quantized in its format, with a random positive
    /// NVFP4 tensor scale.
    private func fill(_ projection: Inkling2ExpertProjection, experts: Int) {
        let format = projection.format
        let dense = (MLXRandom.normal([experts, projection.outputDims, projection.inputDims]) * 0.05)
            .asType(.bfloat16)
        let (wq, scales, biases) = quantized(
            dense, groupSize: format.groupSize, bits: format.bits, mode: format.mode)
        var parameters: [String: MLXArray] = ["weight": wq, "scales": scales]
        if format.hasBiases { parameters["biases"] = biases }
        if format.hasGlobalScale {
            parameters["weight_scale_2"] = MLXRandom.uniform(Float(0.5) ..< Float(2), [experts])
        }
        projection.update(parameters: ModuleParameters.unflattened(parameters))
        eval(projection)
    }

    /// Top-`top` experts per token, distinct within a token, drawn from `pool` experts so that
    /// several tokens share experts (runs of one to `tokens` routes, longer than one 4-route tile).
    private func routes(tokens: Int, top: Int, pool: Int, stride: Int) -> MLXArray {
        let ids = (0 ..< tokens).flatMap { t in (0 ..< top).map { j in Int32((j * stride + t) % pool) } }
        return MLXArray(ids, [1, tokens, top])
    }

    private func assertEqual(_ a: MLXArray, _ b: MLXArray, _ note: String) {
        XCTAssertEqual(a.shape, b.shape, note)
        XCTAssertEqual(a.dtype, b.dtype, note)
        let same = arrayEqual(a, b).item(Bool.self)
        let diff = same ? 0 : abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        XCTAssertTrue(same, "\(note): max |d| \(diff)")
    }

    /// One projection: grouped routes against `gather_qmm` per route (the projection's own
    /// unsorted call), for 1 to 8 tokens at top-8 over 16 experts.
    func testGroupedProjectionMatchesGatherQuantizedMMPerRoute() throws {
        try requireGPU()
        try Device.withDefaultDevice(.gpu) {
            MLXRandom.seed(2798)
            let experts = 16
            // Mini's w13 and w2 (qmv lanes; w2's last block covers half the lanes), then a width
            // whose K takes qmv_fast's two packs per lane.
            for (inputs, outputs) in [(2304, 2304), (1152, 2304), (1024, 64)] {
                for format in Self.formats {
                    let projection = Inkling2ExpertProjection(
                        experts: experts, inputDims: inputs, outputDims: outputs, format: format)
                    fill(projection, experts: experts)
                    XCTAssertTrue(projection.supportsGrouped(.bfloat16), name(format))
                    for tokens in [1, 2, 3, 5, 8] {
                        let x = MLXRandom.normal([1, tokens, inputs]).asType(.bfloat16)
                        let indices = routes(tokens: tokens, top: 8, pool: 11, stride: 1)
                        let note = "\(name(format)) [\(outputs), \(inputs)] tokens \(tokens)"
                        let expected = projection(
                            x.expandedDimensions(axes: [-2, -3]), indices, sortedIndices: false
                        ).reshaped(tokens * 8, outputs)
                        let flat = indices.flattened().asType(.int32)
                        let order = argSort(flat).asType(.int32)
                        let grouped = try XCTUnwrap(
                            projection.grouped(
                                x.reshaped(tokens, inputs), experts: flat[order],
                                source: order.floorDivide(8), destination: order), note)
                        assertEqual(grouped, expected, note)
                    }
                }
            }
        }
    }

    /// The experts of a verify at Mini's widths (hidden 2304, intermediate 1152, top 8): the
    /// grouped path equals each token's one-token expert step, the parity a verify row needs.
    func testVerifyExpertsMatchOneTokenStepsAtMiniWidths() throws {
        try requireGPU()
        try Device.withDefaultDevice(.gpu) {
            let directory = try XCTUnwrap(
                Bundle.module.url(forResource: "inkling2", withExtension: nil))
            var json = try XCTUnwrap(
                JSONSerialization.jsonObject(
                    with: Data(contentsOf: directory.appendingPathComponent("oq4e-config.json")))
                    as? [String: Any])
            json["mtp_config"] = nil
            var text = try XCTUnwrap(json["text_config"] as? [String: Any])
            // Mini's widths with 32 experts: the expert count only offsets the weight reads.
            text["n_routed_experts"] = 32
            json["text_config"] = text
            let config = try JSONDecoder().decode(
                Inkling2Configuration.self, from: JSONSerialization.data(withJSONObject: json))
            XCTAssertEqual(config.text.hiddenSize, 2304)
            XCTAssertEqual(config.text.intermediateSize, 1152)
            XCTAssertEqual(config.text.expertsPerToken, 8)
            MLXRandom.seed(21)
            for format in [Inkling2ExpertFormat.nvfp4, .mxfp8,
                Inkling2ExpertFormat(mode: .affine, bits: 4, groupSize: 64)]
            {
                let moe = Inkling2Experts(config.text, gateUp: format, down: format)
                fill(moe.gateUp, experts: 32)
                fill(moe.down, experts: 32)
                for tokens in [2, 3, 5, 8] {
                    // Heavy sharing (12 experts for every token), then routes spread over all 32.
                    for (pool, stride) in [(12, 1), (32, 5)] {
                        let x = MLXRandom.normal([1, tokens, 2304]).asType(.bfloat16)
                        let indices = routes(tokens: tokens, top: 8, pool: pool, stride: stride)
                        let note = "\(name(format)) tokens \(tokens) pool \(pool)"
                        let alone = concatenated(
                            (0 ..< tokens).map { t in
                                moe(x[0..., t ..< (t + 1)], indices[0..., t ..< (t + 1)])
                            }, axis: 1)
                        let grouped = try XCTUnwrap(moe.grouped(x, indices), note)
                        assertEqual(grouped, alone, note)
                        assertEqual(moe(x, indices, verify: true), alone, "verify call: " + note)
                    }
                }
            }
        }
    }

    /// The grouped path is taken only for a 2- to 8-token verify on the GPU fast path with the
    /// lever on and covered storage; everything else returns nil and keeps `gather_qmm`.
    func testGroupedPathFallsBackWhereItDoesNotApply() throws {
        // MLX gather_qmv's values per lane, and the shapes the kernel refuses.
        XCTAssertEqual(
            GroupedExpertMatvec.valuesPerLane(
                mode: .nvfp4, bits: 4, groupSize: 16, inputDims: 2304, outputDims: 2304), 8)
        XCTAssertEqual(
            GroupedExpertMatvec.valuesPerLane(
                mode: .nvfp4, bits: 4, groupSize: 16, inputDims: 1024, outputDims: 64), 16)
        XCTAssertEqual(
            GroupedExpertMatvec.valuesPerLane(
                mode: .mxfp8, bits: 8, groupSize: 32, inputDims: 2304, outputDims: 2304), 8)
        XCTAssertEqual(
            GroupedExpertMatvec.valuesPerLane(
                mode: .affine, bits: 4, groupSize: 64, inputDims: 1152, outputDims: 2304), 8)
        for (mode, bits, group, inputs, outputs) in [
            (QuantizationMode.affine, 3, 64, 2304, 2304),  // bit width not covered
            (.affine, 2, 64, 2304, 2304),
            (.nvfp4, 4, 16, 2304, 2300),  // output rows not a multiple of 8
            (.nvfp4, 4, 16, 2308, 2304),  // a lane's values not whole inside K
            (.mxfp8, 8, 64, 2304, 2304),  // not an MLX format
            (.affine, 4, 4, 2304, 2304),  // a lane's values across two scale groups
        ] {
            XCTAssertNil(
                GroupedExpertMatvec.valuesPerLane(
                    mode: mode, bits: bits, groupSize: group, inputDims: inputs, outputDims: outputs),
                "\(mode) \(bits) g\(group) [\(outputs), \(inputs)]")
        }

        let directory = try XCTUnwrap(Bundle.module.url(forResource: "inkling2", withExtension: nil))
        var json = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("oq4e-config.json")))
                as? [String: Any])
        json["mtp_config"] = nil
        var text = try XCTUnwrap(json["text_config"] as? [String: Any])
        text["n_routed_experts"] = 16
        json["text_config"] = text
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: JSONSerialization.data(withJSONObject: json))
        let moe = Inkling2Experts(config.text, gateUp: .nvfp4, down: .nvfp4)
        func x(_ tokens: Int) -> MLXArray { MLXArray.zeros([1, tokens, 2304], dtype: .bfloat16) }
        func indices(_ tokens: Int) -> MLXArray { routes(tokens: tokens, top: 8, pool: 16, stride: 1) }

        // Off the GPU: never.
        Device.withDefaultDevice(.cpu) {
            XCTAssertNil(moe.grouped(x(4), indices(4)))
            XCTAssertNil(
                GroupedExpertMatvec.project(
                    x(4).reshaped(4, 2304), weight: moe.gateUp.weight, scales: moe.gateUp.scales,
                    biases: nil, productScale: moe.gateUp.tensorScale, mode: .nvfp4, bits: 4,
                    groupSize: 16, experts: MLXArray.zeros([32], dtype: .int32),
                    source: MLXArray.zeros([32], dtype: .int32),
                    destination: MLXArray.zeros([32], dtype: .int32)))
        }
        guard ProcessInfo.processInfo.environment["INKLING2_GPU_TESTS"] == "1" else { return }
        Device.withDefaultDevice(.gpu) {
            XCTAssertNotNil(moe.grouped(x(4), indices(4)))
            // One token (ordinary decode) and more than a verify's 8 rows.
            XCTAssertNil(moe.grouped(x(1), indices(1)))
            XCTAssertNil(moe.grouped(x(9), indices(9)))
            // A batch of rows (continuous batching) is not a verify.
            XCTAssertNil(
                moe.grouped(
                    MLXArray.zeros([2, 2, 2304], dtype: .bfloat16),
                    concatenated([indices(2), indices(2)], axis: 0)))
            // The lever off, and the whole fast path off (the portable oracle).
            let (enabled, off) = (Inkling2FastPath.enabled, Inkling2FastPath.off)
            defer { (Inkling2FastPath.enabled, Inkling2FastPath.off) = (enabled, off) }
            Inkling2FastPath.off = [.groupedExperts]
            XCTAssertNil(moe.grouped(x(4), indices(4)))
            Inkling2FastPath.off = []
            Inkling2FastPath.enabled = false
            XCTAssertNil(moe.grouped(x(4), indices(4)))
            Inkling2FastPath.enabled = true
            // Storage the kernel does not cover.
            let threeBit = Inkling2Experts(
                config.text, gateUp: Inkling2ExpertFormat(mode: .affine, bits: 3, groupSize: 64),
                down: .nvfp4)
            XCTAssertNil(threeBit.grouped(x(4), indices(4)))
        }
    }
}
