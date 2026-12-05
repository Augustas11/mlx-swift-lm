import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// Qwen4-35B-A3B (`qwen4_moe`): the mlx-lm checkpoint layout, on a tiny random
/// model. Everything runs on the CPU.
final class Qwen4MoETests: XCTestCase {

    // MARK: - Fixtures

    /// Three gated delta layers and one QSA layer, a PLE on layer 2 and an
    /// n-gram table of 420 rows (heads of 101, 103, 107 and 109) by 32.
    private let textJSON = """
        {
            "model_type": "qwen4_moe_text", "vocab_size": 64, "hidden_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "rms_norm_eps": 1e-6, "eos_token_id": 1,
            "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5,
                "rope_type": "default", "mrope_interleaved": true, "mrope_section": [2, 1, 1]},
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2, "hc_lowrank": 8,
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
            "indexer_budget": 8, "indexer_compress_ratio": 2,
            "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 100,
            "make_ngram_vocab_size_divisible_by": 4, "split_ngram_parts": 4,
            "ple_embed_dim": 128, "ple_layer_ids": [2],
            "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                "indexed_attention"],
            "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": false
        }
        """

    private var nestedJSON: String { #"{"model_type": "qwen4_moe", "text_config": \#(textJSON)}"# }

    private func configuration() throws -> Qwen4ExpConfiguration {
        let config = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(nestedJSON.utf8))
        try config.validateModelConfiguration()
        return config
    }

    private let tablePath = "model.layers.1.ple.ple_embedding.ngram_embedding"

    /// The same random 4-bit weights in our separate layout (row shards, block
    /// inject apart) and as mlx-lm saves them (one table per head, merged).
    private func checkpoints() throws -> (shards: [String: MLXArray], heads: [String: MLXArray]) {
        let model = Qwen4ExpTextModel(try configuration())
        let random: [(String, MLXArray)] = withRandomState(MLXRandom.RandomState(seed: 11)) {
            model.parameters().flattened().map { key, value in
                let noise = MLXRandom.normal(value.shape)
                return (key, key.hasSuffix("norm.weight") ? 1 + 0.1 * noise : 0.2 * noise)
            }
        }
        model.update(parameters: ModuleParameters.unflattened(random))
        quantize(model: model, groupSize: 32, bits: 4) { path, module in
            if let linear = module as? Linear {
                // The checkpoint leaves the router unquantized.
                return linear.weight.dim(-1) % 32 == 0 && !path.hasSuffix("mlp.gate")
            }
            return module is Embedding
                || (module is SwitchLinear && !path.hasSuffix("down_proj"))
        }

        var shards = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for (key, value) in shards
        where key.hasPrefix(tablePath) && !key.hasSuffix(".weight") {
            shards[key] = value.asType(.bfloat16)
        }

        var heads = shards
        let sizes = try XCTUnwrap(model.model.layers[1].ple?.pleEmbedding).headVocabSizes
        XCTAssertEqual(sizes, [101, 103, 107, 109])
        for name in ["weight", "scales", "biases"] {
            let table = concatenated(
                try (0 ..< 4).map {
                    try XCTUnwrap(heads.removeValue(forKey: "\(tablePath).shards.\($0).\(name)"))
                }, axis: 0)
            var start = 0
            for (head, size) in sizes.enumerated() {
                heads["\(tablePath).\(head).\(name)"] = table[start ..< (start + size)]
                start += size
            }
            for layer in 0 ..< 4 {
                for part in ["attn", "mlp"] {
                    let path = "model.layers.\(layer).\(part)_hyper_connection."
                    let down = path + "input_mix_weight_down.\(name)"
                    let inject = try XCTUnwrap(
                        heads.removeValue(forKey: path + "block_inject_weight.\(name)"))
                    heads[down] = concatenated([try XCTUnwrap(heads[down]), inject], axis: 0)
                    XCTAssertEqual(heads[down]?.dim(0), 10)
                }
            }
        }
        return (shards, heads)
    }

    /// Writes `weights` to a new directory and passes it to `body`.
    private func withCheckpoint<R>(_ weights: [String: MLXArray], _ body: (URL) throws -> R) throws
        -> R
    {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4moe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        return try body(directory)
    }

    /// Loads a checkpoint with the table's place forced by `setting`.
    private func load(_ directory: URL, table setting: String?) throws -> Qwen4ExpModel {
        if let setting { setenv(Qwen4ExpNGramStorage.environmentKey, setting, 1) }
        defer { unsetenv(Qwen4ExpNGramStorage.environmentKey) }
        let model = Qwen4ExpModel(try configuration())
        try loadWeights(
            modelDirectory: directory, model: model,
            quantization: .init(groupSize: 32, bits: 4))
        return model
    }

    private func table(_ model: Qwen4ExpModel) throws -> UnaryLayer {
        try XCTUnwrap(model.languageModel.model.layers[1].ple?.pleEmbedding).table
    }

    private var tokens: MLXArray {
        withRandomState(MLXRandom.RandomState(seed: 5)) {
            MLXRandom.randInt(0 ..< 64, [2, 20]).asType(.int32)
        }
    }

    private func assertIdentical(
        _ a: MLXArray, _ b: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        XCTAssertEqual(abs(a - b).max().item(Float.self), 0, file: file, line: line)
    }

    // MARK: - Tests

    func testBothModelTypesDecodeAndBuild() async throws {
        let nested = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(nestedJSON.utf8), modelType: "qwen4_moe")
        XCTAssertTrue(nested is Qwen4ExpModel)
        let flat = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(textJSON.utf8), modelType: "qwen4_moe_text")
        XCTAssertTrue(flat is Qwen4ExpTextModel)
    }

    func testIndexedAttentionIsFullAttention() throws {
        let config = try configuration()
        XCTAssertEqual(
            config.layerTypes,
            ["linear_attention", "linear_attention", "linear_attention", "full_attention"])
        let layers = Qwen4ExpTextModel(config).model.layers
        XCTAssertNotNil(layers[3].selfAttn)
        XCTAssertNil(layers[3].linearAttn)
    }

    /// The merged inject and the per-head tables give the output of the
    /// separate layout, bit for bit, with the table in memory or on disk.
    func testMLXLMLayoutMatchesSeparateLayoutInMemoryAndOnDisk() throws {
        try Device.withDefaultDevice(.cpu) {
            let (shards, heads) = try checkpoints()
            let separate = try withCheckpoint(shards) { try load($0, table: nil) }
            XCTAssertTrue(try table(separate) is Qwen4ExpShardedEmbedding)
            let expected = separate(tokens, cache: nil)
            XCTAssertFalse(isNaN(expected).any().item(Bool.self))

            try withCheckpoint(heads) { directory in
                let memory = try load(directory, table: nil)
                XCTAssertTrue(try table(memory) is Qwen4ExpHeadEmbedding)
                let disk = try load(directory, table: "disk")
                XCTAssertTrue(try table(disk) is Qwen4ExpFileEmbedding)
                XCTAssertTrue(try table(disk).parameters().flattened().isEmpty)

                for (a, b) in zip(
                    separate.languageModel.model.layers, memory.languageModel.model.layers)
                {
                    for (x, y) in [
                        (a.attnHyperConnection, b.attnHyperConnection),
                        (a.mlpHyperConnection, b.mlpHyperConnection),
                    ] {
                        let hyper = MLXArray(0 ..< 64).asType(.float32).reshaped(1, 1, 64) / 64
                        let (want, got) = (x.combine(hyper), y.combine(hyper))
                        assertIdentical(want.0, got.0)
                        assertIdentical(want.1, got.1)
                    }
                }

                // 101 rows of every head, then the whole model.
                let rows = MLXArray((0 ..< 101).flatMap { [$0, 101 + $0, 204 + $0, 311 + $0] })
                    .asType(.int64).reshaped(1, 101, 4)
                let want = try table(separate)(rows)
                assertIdentical(try table(memory)(rows), want)
                assertIdentical(try table(disk)(rows), want)
                XCTAssertEqual(try table(disk)(rows).dtype, want.dtype)
                assertIdentical(memory(tokens, cache: nil), expected)
                assertIdentical(disk(tokens, cache: nil), expected)
            }
        }
    }

    func testAFailedTableReadIsAnError() throws {
        try Device.withDefaultDevice(.cpu) {
            try withCheckpoint(try checkpoints().heads) { directory in
                let model = try load(directory, table: "disk")
                let file = try FileHandle(
                    forWritingTo: directory.appendingPathComponent("model.safetensors"))
                try file.truncate(atOffset: 0)
                try file.close()
                XCTAssertThrowsError(try withError { eval(model(tokens, cache: nil)) })
            }
        }
    }

    func testRowShardsRefuseToLoadFromDisk() throws {
        try Device.withDefaultDevice(.cpu) {
            try withCheckpoint(try checkpoints().shards) { directory in
                XCTAssertThrowsError(try load(directory, table: "disk")) {
                    XCTAssertTrue($0 is Qwen4ExpNGramTableError, "\($0)")
                }
            }
        }
    }

    func testTheTableStaysOnDiskOnlyWhenTheCheckpointIsLargeForTheMac() throws {
        func isOnDisk(gigabytes: UInt64, setting: String? = nil) throws -> Bool {
            try Qwen4ExpNGramStorage.isOnDisk(
                checkpointBytes: 31_261_491_440, physicalMemory: gigabytes << 30, setting: setting)
        }
        XCTAssertTrue(try isOnDisk(gigabytes: 32))
        XCTAssertTrue(try isOnDisk(gigabytes: 36))
        XCTAssertFalse(try isOnDisk(gigabytes: 48))
        XCTAssertFalse(try isOnDisk(gigabytes: 32, setting: "memory"))
        XCTAssertTrue(try isOnDisk(gigabytes: 512, setting: "disk"))
        XCTAssertThrowsError(try isOnDisk(gigabytes: 32, setting: "ssd"))
    }
}
