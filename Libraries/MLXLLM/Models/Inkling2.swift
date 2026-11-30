// Inkling 2 Mini (`inkling2_loop`) text model.
//
// Port of mlx-vlm's `models/inkling2` (Blaizzy/mlx-vlm@f1618d6d, which contains
// "Add Inkling 2 Mini model." 111ac668; Apache-2.0, adapted from Transformers' Inkling2) for
// thinkingmachines/Inkling-2-Mini (Apache-2.0).
//
// A 24-layer MoE decoder whose middle layers [core_start, core_end) run `num_passes` times on
// shared weights: Mini makes 48 layer visits per token. Every visit has its own attention cache
// and convolution states. Passes after the first start again from the prelude's state and read
// the previous pass's completed residual blocks as "messages" that low-rank controllers blend
// into each sublayer input.
//
// This file holds the configuration, the visit schedule, the loop driver, the module tree, the
// layer arithmetic and the checkpoint layouts. The module tree follows the oQ layout of
// mlx-community/Inkling-2-Mini-oQ4e-mtp (oMLX's runtime names, jundot/omlx@a0ed2f59
// `omlx/patches/inkling2/oq_layout.py`, Apache-2.0); `Inkling2WeightLayout` maps the source
// checkpoint (`model.llm.*`) onto it.
//
// The arithmetic follows mlx-vlm's portable (non-Metal-kernel) path operation by operation:
// each part of a fused projection is computed from its own rows, as the reference computes the
// separate projection; the short convolutions, residual mixes and controllers keep float32
// where the reference does. Not ported yet: padded batches (the reference's conv padding mask),
// speculative cache recording, and the reference's Metal kernels (band mask, decode short
// convolution, masked expert products), whose float32 accumulation order may differ in the last
// bit.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Inkling2LoopConfiguration: Codable, Sendable, Equatable {
    /// First looped layer.
    public let coreStart: Int
    /// One past the last looped layer.
    public let coreEnd: Int
    public let passes: Int
    /// Rank of the message controllers.
    public let gateRank: Int
    public let isVarloop: Bool

    enum CodingKeys: String, CodingKey {
        case coreStart = "core_start"
        case coreEnd = "core_end"
        case passes = "num_passes"
        case gateRank = "gate_rank"
        case isVarloop = "is_varloop"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        coreStart = try c.decode(Int.self, forKey: .coreStart)
        coreEnd = try c.decode(Int.self, forKey: .coreEnd)
        passes = try c.decode(Int.self, forKey: .passes)
        gateRank = try c.decode(Int.self, forKey: .gateRank)
        isVarloop = try c.decodeIfPresent(Bool.self, forKey: .isVarloop) ?? false
    }
}

public struct Inkling2TextConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let vocabularySize: Int
    /// Logits past this id are padding and are dropped.
    public let unpaddedVocabularySize: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let slidingAttentionHeads: Int
    public let slidingKVHeads: Int
    public let slidingHeadDim: Int
    public let slidingWindow: Int
    /// Layers with local (windowed) attention; the others attend to every key.
    public let localLayerIds: [Int]
    public let relativeDim: Int
    public let relativeExtent: Int
    public let logScalingFloor: Int?
    public let logScalingAlpha: Float
    public let rmsNormEps: Float
    public let useValueNorm: Bool
    public let qkClipThreshold: Float
    public let relativeClipThreshold: Float
    public let convolutionKernelSize: Int
    public let layersPerBlock: Int
    public let attentionResidualNormalizesValues: Bool
    public let experts: Int
    public let expertsPerToken: Int
    public let sharedExperts: Int
    public let intermediateSize: Int
    public let gateSoftcap: Float
    public let upSoftcap: Float
    public let routeScale: Float
    public let useGateBias: Bool
    public let finalLogitSoftcap: Float
    public let loop: Inkling2LoopConfiguration?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case vocabularySize = "vocab_size"
        case unpaddedVocabularySize = "unpadded_vocab_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case slidingAttentionHeads = "swa_num_attention_heads"
        case slidingKVHeads = "swa_num_key_value_heads"
        case slidingHeadDim = "swa_head_dim"
        case slidingWindow = "sliding_window_size"
        case localLayerIds = "local_layer_ids"
        case relativeDim = "d_rel"
        case relativeExtent = "rel_extent"
        case logScalingFloor = "log_scaling_n_floor"
        case logScalingAlpha = "log_scaling_alpha"
        case rmsNormEps = "rms_norm_eps"
        case useValueNorm = "use_value_norm_no_gamma"
        case qkClipThreshold = "qk_l2_clip_threshold"
        case relativeClipThreshold = "rel_l2_clip_threshold"
        case convolutionKernelSize = "sconv_kernel_size"
        case layersPerBlock = "n_layers_per_attn_res_block"
        case attentionResidualNormalizesValues = "attn_res_normalize_values"
        case experts = "n_routed_experts"
        case expertsPerToken = "num_experts_per_tok"
        case sharedExperts = "n_shared_experts"
        case intermediateSize = "intermediate_size"
        case gateSoftcap = "mlp_gate_softcap"
        case upSoftcap = "mlp_up_softcap"
        case routeScale = "route_scale"
        case useGateBias = "use_gate_bias"
        case finalLogitSoftcap = "final_logit_softcapping"
        case loop = "loop_config"
    }

    private enum LayerTypesKey: String, CodingKey {
        case layerTypes = "layer_types"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        unpaddedVocabularySize =
            try c.decodeIfPresent(Int.self, forKey: .unpaddedVocabularySize) ?? vocabularySize
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        slidingAttentionHeads =
            try c.decodeIfPresent(Int.self, forKey: .slidingAttentionHeads) ?? attentionHeads
        slidingKVHeads = try c.decodeIfPresent(Int.self, forKey: .slidingKVHeads) ?? kvHeads
        slidingHeadDim = try c.decodeIfPresent(Int.self, forKey: .slidingHeadDim) ?? headDim
        slidingWindow = try c.decode(Int.self, forKey: .slidingWindow)
        // The reference order of precedence: layer_types, then local_layer_ids, then every
        // sixth layer global.
        let types = try decoder.container(keyedBy: LayerTypesKey.self)
            .decodeIfPresent([String].self, forKey: .layerTypes)
        if let types {
            localLayerIds = types.indices.filter { types[$0] == "hybrid_sliding" }
        } else if let ids = try c.decodeIfPresent([Int].self, forKey: .localLayerIds) {
            localLayerIds = ids
        } else {
            localLayerIds = (0 ..< hiddenLayers).filter { ($0 + 1) % 6 != 0 }
        }
        relativeDim = try c.decode(Int.self, forKey: .relativeDim)
        relativeExtent = try c.decode(Int.self, forKey: .relativeExtent)
        logScalingFloor = try c.decodeIfPresent(Int.self, forKey: .logScalingFloor)
        logScalingAlpha = try c.decodeIfPresent(Float.self, forKey: .logScalingAlpha) ?? 0.1
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        useValueNorm = try c.decodeIfPresent(Bool.self, forKey: .useValueNorm) ?? true
        qkClipThreshold =
            try c.decodeIfPresent(Float.self, forKey: .qkClipThreshold) ?? 22.627416997969522
        relativeClipThreshold =
            try c.decodeIfPresent(Float.self, forKey: .relativeClipThreshold) ?? 8.0
        convolutionKernelSize =
            try c.decodeIfPresent(Int.self, forKey: .convolutionKernelSize) ?? 4
        layersPerBlock = try c.decodeIfPresent(Int.self, forKey: .layersPerBlock) ?? 6
        attentionResidualNormalizesValues =
            try c.decodeIfPresent(Bool.self, forKey: .attentionResidualNormalizesValues) ?? true
        experts = try c.decode(Int.self, forKey: .experts)
        expertsPerToken = try c.decode(Int.self, forKey: .expertsPerToken)
        sharedExperts = try c.decodeIfPresent(Int.self, forKey: .sharedExperts) ?? 0
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        gateSoftcap = try c.decodeIfPresent(Float.self, forKey: .gateSoftcap) ?? 4.0
        upSoftcap = try c.decodeIfPresent(Float.self, forKey: .upSoftcap) ?? 25.0
        routeScale = try c.decodeIfPresent(Float.self, forKey: .routeScale) ?? 8.0
        useGateBias = try c.decodeIfPresent(Bool.self, forKey: .useGateBias) ?? true
        finalLogitSoftcap = try c.decodeIfPresent(Float.self, forKey: .finalLogitSoftcap) ?? 30.0
        loop = try c.decodeIfPresent(Inkling2LoopConfiguration.self, forKey: .loop)
    }

    public func isSliding(_ layer: Int) -> Bool { localLayerIds.contains(layer) }

    /// A layer that closes an attention-residual block appends its input to the block list
    /// instead of adding the attention residual.
    public func closesBlock(_ layer: Int) -> Bool { layer % layersPerBlock == 0 }

    public func isCore(_ layer: Int) -> Bool {
        guard let loop else { return false }
        return loop.coreStart <= layer && layer < loop.coreEnd
    }

    /// The layer each visit runs, in order: the reference's `layer_indices`.
    public var layerVisits: [Int] {
        let layers = Array(0 ..< hiddenLayers)
        guard let loop else { return layers }
        return Array(layers[..<loop.coreStart])
            + Array(repeating: Array(layers[loop.coreStart ..< loop.coreEnd]), count: loop.passes)
            .flatMap { $0 }
            + Array(layers[loop.coreEnd...])
    }
}

/// The bundled DSpark draft (`mtp_config`).
public struct Inkling2DSparkConfiguration: Codable, Sendable {
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let maxPositionEmbeddings: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let localLayerIds: [Int]
    public let slidingWindow: Int
    /// One anchor plus `blockSize - 1` proposals.
    public let blockSize: Int
    public let markovRank: Int
    public let markovHeadType: String
    /// Target layer visits whose input the draft reads; the last is the final norm.
    public let targetLayerIds: [Int]
    public let queryBias: Bool
    public let outputBias: Bool

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case localLayerIds = "local_layer_ids"
        case slidingWindow = "sliding_window_size"
        case blockSize = "block_size"
        case markovRank = "markov_rank"
        case markovHeadType = "markov_head_type"
        case targetLayerIds = "target_layer_ids"
        case queryBias = "q_bias"
        case outputBias = "o_bias"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decode(Float.self, forKey: .ropeTheta)
        localLayerIds = try c.decode([Int].self, forKey: .localLayerIds)
        slidingWindow = try c.decode(Int.self, forKey: .slidingWindow)
        blockSize = try c.decode(Int.self, forKey: .blockSize)
        markovRank = try c.decode(Int.self, forKey: .markovRank)
        markovHeadType = try c.decode(String.self, forKey: .markovHeadType)
        targetLayerIds = try c.decode([Int].self, forKey: .targetLayerIds)
        queryBias = try c.decodeIfPresent(Bool.self, forKey: .queryBias) ?? false
        outputBias = try c.decodeIfPresent(Bool.self, forKey: .outputBias) ?? false
    }
}

public struct Inkling2Configuration: Codable, Sendable {
    public let modelType: String
    public let text: Inkling2TextConfiguration
    public let dspark: Inkling2DSparkConfiguration?
    public let eosTokenId: Int?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
        case dspark = "mtp_config"
        case eosTokenId = "eos_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        text = try c.decode(Inkling2TextConfiguration.self, forKey: .text)
        dspark = try c.decodeIfPresent(Inkling2DSparkConfiguration.self, forKey: .dspark)
        eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId)
    }
}

public struct Inkling2ConfigurationError: LocalizedError, Equatable {
    public let message: String
    public var errorDescription: String? { "Inkling 2 configuration: \(message)" }
}

extension Inkling2Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        func require(_ condition: Bool, _ message: String) throws {
            if !condition { throw Inkling2ConfigurationError(message: message) }
        }
        let t = text
        try require(
            modelType == "inkling2_loop" && t.modelType == "inkling2_loop_text",
            "only inkling2_loop (Inkling 2 Mini) is supported, got \(modelType)/\(t.modelType)")
        // The reference's loop checks (`TextConfig.__post_init__`).
        guard let loop = t.loop else { throw Inkling2ConfigurationError(message: "missing loop_config") }
        try require(
            0 < loop.coreStart && loop.coreStart < loop.coreEnd && loop.coreEnd <= t.hiddenLayers
                && t.layersPerBlock > 0 && loop.coreStart % t.layersPerBlock == 0
                && loop.coreEnd % t.layersPerBlock == 0 && loop.passes >= 1
                && loop.gateRank >= 1 && !loop.isVarloop,
            "unsupported loop_config")
        try require(
            Set(t.localLayerIds).count == t.localLayerIds.count
                && t.localLayerIds.allSatisfy { 0 <= $0 && $0 < t.hiddenLayers },
            "local_layer_ids must be distinct layer indices")
        try require(
            t.kvHeads > 0 && t.attentionHeads % t.kvHeads == 0 && t.slidingKVHeads > 0
                && t.slidingAttentionHeads % t.slidingKVHeads == 0,
            "attention heads must be a multiple of key/value heads")
        try require(
            t.hiddenSize > 0 && t.headDim > 0 && t.slidingHeadDim > 0 && t.relativeDim > 0,
            "dimensions must be positive")
        try require(
            t.slidingWindow > 0 && t.relativeExtent > 0, "window and relative extent must be positive")
        try require(t.convolutionKernelSize >= 1, "sconv_kernel_size must be positive")
        try require(
            t.experts > 0 && 0 < t.expertsPerToken && t.expertsPerToken <= t.experts,
            "num_experts_per_tok must be in 1...n_routed_experts")
        try require(t.sharedExperts == 0, "shared experts are not supported")
        try require(
            0 < t.unpaddedVocabularySize && t.unpaddedVocabularySize <= t.vocabularySize,
            "unpadded_vocab_size must not exceed vocab_size")
        if let d = dspark {
            let visits = Inkling2LoopSchedule(t).count
            try require(
                d.markovHeadType == "rnn_hidden" && !d.queryBias && !d.outputBias,
                "unsupported mtp_config head")
            try require(d.hiddenSize == t.hiddenSize, "mtp_config hidden_size must match the target")
            try require(d.blockSize >= 2 && d.hiddenLayers >= 1 && d.markovRank >= 1, "unsupported mtp_config")
            try require(
                d.kvHeads > 0 && d.attentionHeads % d.kvHeads == 0 && d.headDim % 2 == 0
                    && d.slidingWindow >= 1,
                "unsupported mtp_config attention")
            try require(
                d.localLayerIds.allSatisfy { 0 <= $0 && $0 < d.hiddenLayers },
                "mtp_config local_layer_ids out of range")
            let ids = d.targetLayerIds
            try require(
                ids.count >= 2 && ids == Array(Set(ids)).sorted() && ids[0] >= 0
                    && ids.last == visits,
                "mtp_config target_layer_ids must rise strictly and end at the visit count \(visits)")
        }
    }
}

// MARK: - Visit schedule

/// The order in which the decoder visits its layers, with each visit's role in the loop.
public struct Inkling2LoopSchedule: Sendable, Equatable {
    public struct Visit: Sendable, Equatable {
        /// Position in the schedule; the index of this visit's cache.
        public let index: Int
        public let layer: Int
        /// Pass through the looped core, from 0; 0 outside the core.
        public let pass: Int
        public let inCore: Bool
        public let isSliding: Bool
        public let closesBlock: Bool
    }

    public let visits: [Visit]
    public let coreStart: Int
    public let coreEnd: Int
    public let passes: Int

    public init(_ text: Inkling2TextConfiguration) {
        // Locals, not the stored properties: the closure below may not capture `self` before
        // `visits` is set.
        let start = text.loop?.coreStart ?? text.hiddenLayers
        let end = text.loop?.coreEnd ?? text.hiddenLayers
        coreStart = start
        coreEnd = end
        passes = text.loop?.passes ?? 1
        let coreLength = end - start
        visits = text.layerVisits.enumerated().map { index, layer in
            let inCore = text.isCore(layer)
            return Visit(
                index: index, layer: layer,
                pass: inCore ? (index - start) / coreLength : 0,
                inCore: inCore, isSliding: text.isSliding(layer),
                closesBlock: text.closesBlock(layer))
        }
    }

    public var count: Int { visits.count }

    /// The visits that run `layer`, in order.
    public func visits(ofLayer layer: Int) -> [Int] {
        visits.filter { $0.layer == layer }.map(\.index)
    }
}

// MARK: - Loop driver

/// Runs the visit schedule as the reference `TextModel.__call__` does, with the layer itself
/// supplied by the caller.
///
/// - At the first visit of the core the prelude's state and completed blocks are kept.
/// - At the start of each later pass the previous pass's core blocks (all but the first, which
///   is the prelude state the core's first layer appended) and its final state become the
///   message bank, RMS-normalised in float32; state and blocks go back to the prelude.
/// - Every core visit after the first pass gets one message per sublayer input
///   (`softmax(query . bank / sqrt(H)) . bank`, queries in the order attn, k, v, mlp).
public enum Inkling2LoopDriver {
    public struct Result {
        public let hidden: MLXArray
        public let blocks: [MLXArray]
        /// The state entering each captured visit; index `count` is not captured here.
        public let captures: [Int: MLXArray]
    }

    /// - Parameters:
    ///   - messageQuery: the `[4, H]` message queries of a core layer.
    ///   - visit: runs one visit: the visit, its input, the block list it may append to, and its
    ///     messages `[B, L, 4, H]` (nil in the first pass and outside the core).
    public static func run(
        schedule: Inkling2LoopSchedule, hidden: MLXArray, eps: Float = 1e-6,
        capturing: Set<Int> = [],
        messageQuery: (Int) -> MLXArray,
        visit: (Inkling2LoopSchedule.Visit, MLXArray, inout [MLXArray], MLXArray?) -> MLXArray
    ) -> Result {
        var x = hidden
        var blocks = [MLXArray]()
        var prelude: (hidden: MLXArray, blocks: [MLXArray])?
        var bank: MLXArray?
        // Fused residual mix (``Inkling2FastPath/Lever/residualMix``): the bank's states, which
        // the mix kernel normalises itself, instead of the bank.
        var bankStates: [MLXArray]?
        var captures = [Int: MLXArray]()
        for step in schedule.visits {
            if step.layer == schedule.coreStart && step.inCore {
                if let saved = prelude {
                    let states = Array(blocks[(saved.blocks.count + 1)...]) + [x]
                    if Inkling2FastPath.uses(.residualMix),
                        ResidualMixKernels.supports(states, query: messageQuery(step.layer))
                    {
                        bankStates = states
                        bank = nil
                    } else {
                        bankStates = nil
                        bank = Inkling2PhaseProfiler.measure(.messages) { messageBank(states, eps: eps) }
                    }
                    x = saved.hidden
                    blocks = saved.blocks
                } else {
                    prelude = (x, blocks)
                }
            }
            var messages: MLXArray?
            if let bankStates, step.inCore {
                // `softmax(query . rms(states) / sqrt(H)) . rms(states)`: the bank and the
                // messages in one kernel.
                messages = ResidualMixKernels.mix(
                    bankStates, query: messageQuery(step.layer), eps: eps,
                    scale: Float(pow(Double(x.dim(-1)), -0.5)))
            } else if let bank, step.inCore {
                messages = Inkling2PhaseProfiler.measure(.messages) {
                    Self.messages(query: messageQuery(step.layer), bank: bank)
                }
            }
            if capturing.contains(step.index) { captures[step.index] = x }
            x = visit(step, x, &blocks, messages)
        }
        return Result(hidden: x, blocks: blocks, captures: captures)
    }

    /// `rms_norm(stack(states, axis: -2), None, eps)` in float32: `[..., n, H]`.
    static func messageBank(_ states: [MLXArray], eps: Float) -> MLXArray {
        let states = MLX.stacked(states, axis: -2).asType(.float32)
        return MLXFast.rmsNorm(states, weight: MLXArray.mlxNone, eps: eps)
    }

    /// `softmax(query @ bank^T / sqrt(H)) @ bank` for `[4, H]` queries: `[..., 4, H]`.
    static func messages(query: MLXArray, bank: MLXArray) -> MLXArray {
        // `x.shape[-1] ** -0.5`: a double rounded once to float32.
        let scale = Float(pow(Double(bank.dim(-1)), -0.5))
        let scores = matmul(query, bank.swappedAxes(-1, -2)) * scale
        return matmul(softmax(scores, axis: -1), bank)
    }
}

// MARK: - Diagnostic phase timing

/// Wall time per phase of Inkling 2 forward passes: the decode time split of slice 5. Off unless
/// ``active`` is set. When it is set, every phase ends with an `eval` barrier, which removes the
/// overlap between phases and between host graph building and GPU work, so read the shares, not
/// the sum, against an unprofiled step. A phase's time includes building its graph on the host.
/// A nested phase (the K/V convolutions inside attention) is subtracted from the phase that
/// encloses it; its inputs are evaluated first, on the enclosing phase's clock. Lazy work outside
/// every phase (slices, casts, the residual add) runs in whichever barrier comes next.
/// Diagnostic only: never set it while serving.
public final class Inkling2PhaseProfiler {
    public enum Phase: String, CaseIterable, Sendable {
        case embed
        /// Attention residual mixes (sublayer inputs and the final input).
        case residualMix
        /// Sublayer input RMS norms.
        case norms
        /// Projections, clips, band mask, cache update and SDPA, output gate and projection.
        case attention
        /// Static and dynamic K/V convolutions and the two residual-path convolutions.
        case shortConvolutions
        case router
        /// Expert products, activation and route combine.
        case experts
        /// Message bank, message queries and the controllers that blend messages in.
        case messages
        /// Final norm, head product, softcap and vocabulary slice.
        case head
    }

    nonisolated(unsafe) public static var active: Inkling2PhaseProfiler?

    public private(set) var seconds = [Phase: Double]()
    public private(set) var calls = [Phase: Int]()
    private var nested = [Double]()

    public init() {}

    public func reset() {
        seconds = [:]
        calls = [:]
        nested = []
    }

    /// `inputs` is an autoclosure so that the unprofiled path allocates nothing.
    static func measure(
        _ phase: Phase, inputs: @autoclosure () -> [MLXArray] = [], _ body: () -> MLXArray
    ) -> MLXArray {
        measure(phase, inputs: inputs(), outputs: { [$0] }, body)
    }

    static func measure<T>(
        _ phase: Phase, inputs: @autoclosure () -> [MLXArray] = [], outputs: (T) -> [MLXArray],
        _ body: () -> T
    ) -> T {
        guard let profiler = active else { return body() }
        return profiler.run(phase, inputs: inputs(), outputs: outputs, body)
    }

    private func run<T>(
        _ phase: Phase, inputs: [MLXArray], outputs: (T) -> [MLXArray], _ body: () -> T
    ) -> T {
        if !inputs.isEmpty { eval(inputs) }
        nested.append(0)
        let start = DispatchTime.now().uptimeNanoseconds
        let result = body()
        eval(outputs(result))
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        let inner = nested.removeLast()
        seconds[phase, default: 0] += elapsed - inner
        calls[phase, default: 0] += 1
        if !nested.isEmpty { nested[nested.count - 1] += elapsed }
        return result
    }
}

// MARK: - Expert formats

/// Storage of one stacked expert projection.
public struct Inkling2ExpertFormat: Equatable, Sendable {
    public let mode: QuantizationMode
    public let bits: Int
    public let groupSize: Int

    public init(mode: QuantizationMode, bits: Int, groupSize: Int) {
        self.mode = mode
        self.bits = bits
        self.groupSize = groupSize
    }

    /// NVFP4 with a per-expert float32 tensor scale (layers 0-19 of every Mini build).
    public static let nvfp4 = Inkling2ExpertFormat(mode: .nvfp4, bits: 4, groupSize: 16)
    /// MXFP8 (layers 20-23 of the source checkpoint).
    public static let mxfp8 = Inkling2ExpertFormat(mode: .mxfp8, bits: 8, groupSize: 32)

    public var hasBiases: Bool { mode == .affine }
    public var hasGlobalScale: Bool { mode == .nvfp4 }

    /// The format a checkpoint's stacked projection `prefix` holds, read from which tensors exist
    /// and their shapes; nil when `prefix.weight` is absent.
    public static func detect(prefix: String, in weights: [String: MLXArray], inputDims: Int)
        throws -> Inkling2ExpertFormat?
    {
        guard let weight = weights["\(prefix).weight"] else { return nil }
        guard let scales = weights["\(prefix).scales"], weight.dtype == .uint32,
            weight.ndim == 3, scales.ndim == 3, inputDims % scales.dim(-1) == 0,
            (weight.dim(-1) * 32) % inputDims == 0
        else {
            throw Inkling2ConfigurationError(message: "\(prefix) is not a packed expert projection")
        }
        let bits = weight.dim(-1) * 32 / inputDims
        let groupSize = inputDims / scales.dim(-1)
        let hasBiases = weights["\(prefix).biases"] != nil
        let hasGlobalScale = weights["\(prefix).weight_scale_2"] != nil
        let format: Inkling2ExpertFormat
        if hasBiases {
            format = Inkling2ExpertFormat(mode: .affine, bits: bits, groupSize: groupSize)
        } else if hasGlobalScale {
            format = Inkling2ExpertFormat(mode: .nvfp4, bits: bits, groupSize: groupSize)
        } else if bits == 8 {
            format = Inkling2ExpertFormat(mode: .mxfp8, bits: bits, groupSize: groupSize)
        } else {
            format = Inkling2ExpertFormat(mode: .mxfp4, bits: bits, groupSize: groupSize)
        }
        guard format.hasBiases == hasBiases, format.hasGlobalScale == hasGlobalScale,
            format.mode == .affine || scales.dtype == .uint8,
            format.mode != .nvfp4 || (bits == 4 && groupSize == 16),
            format.mode != .mxfp8 || groupSize == 32, format.mode != .mxfp4 || groupSize == 32
        else {
            throw Inkling2ConfigurationError(
                message: "\(prefix): unsupported expert storage (bits \(bits), group \(groupSize))")
        }
        return format
    }
}

/// The source checkpoint's `hf_quant_config.json` (`quant_method` "inkling2"): parameter groups
/// with a `weight_transform` each. `nvfp4_nearest` and `mxfp8_nearest` name expert tensors
/// (`...layers.N.mlp.experts.w13_weight` / `w2_weight`); `cast` groups keep their stored dtype.
/// Read as mlx-vlm's `Model.quantization_from_metadata` reads it: a layer the file names for one
/// projection only keeps NVFP4 for the other.
public enum Inkling2QuantizationMetadata {
    public struct LayerFormats: Equatable, Sendable {
        public let gateUp: Inkling2ExpertFormat
        public let down: Inkling2ExpertFormat
    }

    /// Declared formats by layer, or nil when the file is not Inkling 2 metadata.
    public static func expertFormats(from data: Data, layers: Int) throws -> [Int: LayerFormats]? {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            root["quant_method"] as? String == "inkling2"
        else { return nil }
        guard let model = root["model"] as? [String: Any],
            let groups = model["parameter_groups"] as? [[String: Any]]
        else {
            throw Inkling2ConfigurationError(message: "hf_quant_config.json has no model.parameter_groups")
        }
        var gateUps = [Int: Inkling2ExpertFormat]()
        var downs = [Int: Inkling2ExpertFormat]()
        for group in groups {
            let transform = group["weight_transform"] as? String ?? "(none)"
            let format: Inkling2ExpertFormat
            switch transform {
            case "cast": continue
            case "nvfp4_nearest": format = .nvfp4
            case "mxfp8_nearest": format = .mxfp8
            default:
                throw Inkling2ConfigurationError(message: "unsupported Inkling 2 weight transform \(transform)")
            }
            for tensor in group["tensors"] as? [String] ?? [] {
                guard let marker = tensor.range(of: "layers."),
                    let layer = Int(tensor[marker.upperBound...].prefix { $0 != "." }),
                    (0 ..< layers).contains(layer)
                else {
                    throw Inkling2ConfigurationError(message: "hf_quant_config.json names \(tensor)")
                }
                if tensor.hasSuffix("w13_weight") {
                    gateUps[layer] = format
                } else {
                    downs[layer] = format
                }
            }
        }
        var result = [Int: LayerFormats]()
        for layer in Set(gateUps.keys).union(downs.keys) {
            result[layer] = LayerFormats(gateUp: gateUps[layer] ?? .nvfp4, down: downs[layer] ?? .nvfp4)
        }
        return result
    }
}

// MARK: - Arithmetic helpers

/// `mx.fast.rms_norm(x, None, eps)`: RMS normalisation without a gain. No weight array is
/// passed (the reference's call), so no ones vector is filled on the GPU on every call.
private func inkling2UnitRMSNorm(_ x: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x, weight: MLXArray.mlxNone, eps: eps)
}

/// `l2_clip`: scale rows whose L2 norm exceeds `threshold` down to it, in float32.
private func inkling2L2Clip(_ x: MLXArray, threshold: Float, scale: MLXArray? = nil) -> MLXArray {
    var v = x.asType(.float32)
    if let scale { v = v * scale.asType(.float32) }
    let norm = v.square().sum(axis: -1, keepDims: true).sqrt()
    return (v * minimum(MLXArray(threshold) / (norm + Float(1e-6)), Float(1))).asType(x.dtype)
}

/// `x ** -0.5` for an integer `x`: a double rounded once to float32, as a Python scalar is.
private func inkling2InverseSquareRoot(_ x: Int) -> Float {
    Float(pow(Double(x), -0.5))
}

/// Consecutive row ranges of a fused projection with outputs of the given widths.
private func inkling2Ranges(_ widths: [Int]) -> [Range<Int>] {
    var start = 0
    return widths.map { width in
        defer { start += width }
        return start ..< (start + width)
    }
}

/// Rows `rows` of a (possibly quantized) projection applied to `x`: one part of a fused
/// projection, computed from that part's rows alone as the reference computes the separate
/// projection. Quantization groups run along the input dimension, so row slices are exact.
func inkling2Project(_ linear: Linear, _ rows: Range<Int>, _ x: MLXArray) -> MLXArray {
    if rows.lowerBound == 0 && rows.upperBound == linear.weight.dim(0) {
        return linear(x)
    }
    let r = rows.lowerBound ..< rows.upperBound
    if let q = linear as? QuantizedLinear {
        return quantizedMM(
            x, q.weight[r], scales: q.scales[r], biases: q.biases?[r], transpose: true,
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
    }
    return matmul(x, linear.weight[r].transposed())
}

/// The rows of `x` (`[..., K]`) as a `[rows, 1, K]` batch whose entries are `2K` apart, so one
/// matrix product over it runs the one-row matrix-vector computation on every entry, in one
/// dispatch. MLX folds a contiguous `[rows, 1, K]` against a 2-D weight into one `rows`-row
/// product, which takes another kernel past a few rows; a strided batch is not folded, so each
/// entry is an `M = 1` product: the route and reduction of a one-row decode step. A
/// speculative verify (``Inkling2VerifyRows``) projects its rows this way.
func inkling2RowBatch(_ x: MLXArray) -> MLXArray {
    let k = x.dim(-1)
    let rows = x.reshaped(x.size / k, 1, k)
    return concatenated([rows, rows], axis: 1)[0..., ..<1, 0...]
}

/// The widest speculative verify (one bonus row plus the drafts) whose rows take the one-row
/// decode computations, so each verify row's logits are bit-identical to decoding that token
/// alone (exact greedy speculative decoding, SPEC-048 R005). megakernel-zoo's rule: each of the
/// K rows runs exactly the statements of the K = 1 step.
enum Inkling2VerifyRows {
    static let maximum = 8

    /// Whether this visit's `rows`-row forward is a speculative verify that must reproduce
    /// one-row decode per row: a staged round (its tail cache records) on the GPU fast path.
    /// Keyed on the round, not the row count, so ordinary prefill chunks keep their numerics.
    static func isVerify(_ rows: Int, cache: CacheList?) -> Bool {
        guard rows > 1, rows <= maximum, Inkling2FastPath.onGPU,
            Inkling2FastPath.uses(.sinkRing), let cache
        else { return false }
        return (cache[1] as? ConvolutionTailCache)?.isRecording ?? false
    }
}

/// MLX's vector attention route for one call with a float mask and sinks, query length 1 and
/// head dimension 128: one pass, or two passes with `blocks` key blocks (the fork core's
/// `ScaledDotProductAttention::eval_gpu` and `sdpa_vector_2pass`,
/// mlx/backend/metal/scaled_dot_product_attention.cpp). A verify folds its rows into one call
/// only where every row's one-row call takes the same route, since the block count sets which
/// keys each block sums.
enum Inkling2VerifyAttention {
    struct Route: Equatable {
        let twoPass: Bool
        let blocks: Int
    }

    /// The last letter of the GPU architecture name (`d` Ultra, `s` Max), as MLX reads it.
    static let device: Character = GPU.deviceInfo().architecture.last ?? " "
    /// `MLX_SDPA_BLOCKS`, rounded up to a multiple of 32 as MLX rounds it.
    static let blocksOverride: Int = {
        let value = Int(ProcessInfo.processInfo.environment["MLX_SDPA_BLOCKS"] ?? "") ?? 0
        return value > 0 ? (value + 31) / 32 * 32 : 0
    }()

    /// - Parameters: `keys`, the key count; `simds`, query heads per key head times query rows;
    ///   `grouped`, fewer key heads than query heads.
    static func route(keys n: Int, simds: Int, grouped: Bool) -> Route {
        let twoPass = ((device == "d" || device == "s") && n >= 1024) || (grouped && n >= 4096)
        guard twoPass else { return Route(twoPass: false, blocks: 0) }
        if blocksOverride > 0 { return Route(twoPass: true, blocks: blocksOverride) }
        var blocks: Int
        switch device {
        case "s":
            blocks = 64
            if n > 1024 && simds > 4 {
                blocks = n <= 8192 ? 128 : n <= 32768 ? 256 : n <= 65536 ? 512 : 1024
            }
        case "d":
            blocks = 128
            if simds <= 2 && n > 8192 {
                blocks = 256
            } else if simds >= 6 {
                if n >= 16384 && n < 65536 {
                    blocks = 512
                } else if n >= 65536 {
                    blocks = 1024
                }
            }
        default:
            blocks = simds >= 4 ? 64 : 32
        }
        return Route(twoPass: true, blocks: blocks)
    }
}

/// Row spans of fused projections computed once per attention visit
/// (``Inkling2FastPath/Lever/oneProjection``), so the parts that read one input come from one
/// product. Each output row of MLX's quantized matrix-vector product depends only on its own
/// weight rows (the kernel is chosen by the input size and the row count, which do not change),
/// so a part sliced from the span equals the part's own product. Only for quantized projections
/// and at most ``Inkling2VerifyRows/maximum`` input rows: one row is ordinary decode, and a
/// speculative verify of up to that many rows must take the same span product so each row gets
/// its one-row bits (the full-span widths miss the fork's batched small-row window and run the
/// per-row matrix-vector kernel at both sizes). A continuous batch of one-token rows takes the
/// span too (#2505): on the row-invariant small-M route each row of a quantized product holds the
/// bits it holds alone, so a batched row gets exactly the lone row's projection, where per-part
/// products would tile their reductions differently. Wider inputs project every part on its own.
///
/// Ported from the single projection per input in Ollama's Inkling 2 attention (Ollama pull
/// request 19843, `model/models/inkling2` `project`; MIT licence, Copyright (c) Ollama).
private final class Inkling2ProjectionSpans {
    private var spans: [(linear: Linear, input: MLXArray, rows: Range<Int>, out: MLXArray)] = []
    private let enabled: Bool
    private let perRow: Bool

    /// - Parameter verify: a speculative verify (``Inkling2VerifyRows``): every span is built
    ///   from one-row products over a strided row batch (``inkling2RowBatch``), the exact
    ///   computation each row's decode step makes, in one dispatch. One multi-row product can
    ///   leave the one-row kernel: past the GPU's batched matrix-vector limit (6 rows for wide
    ///   outputs on some M1/M2 GPUs) MLX switches to its matrix kernel.
    /// - Parameter oneToken: one-token decode rows (one row or a continuous batch, #2505).
    init(rows: Int, oneToken: Bool = false, verify: Bool = false) {
        enabled = (rows == 1 || oneToken || verify) && Inkling2FastPath.uses(.oneProjection)
        perRow = verify
    }

    /// Computes rows `rows` of `linear` on `x` once, for the parts inside them.
    func add(_ linear: Linear, _ rows: Range<Int>, _ x: MLXArray) {
        guard enabled, linear is QuantizedLinear else { return }
        let out =
            perRow
            ? inkling2Project(linear, rows, inkling2RowBatch(x)).reshaped(
                Array(x.shape.dropLast()) + [rows.count])
            : inkling2Project(linear, rows, x)
        spans.append((linear, x, rows, out))
    }

    /// Rows `rows` of `linear` on `x`: a slice of a span that holds them, else their own product.
    func project(_ linear: Linear, _ rows: Range<Int>, _ x: MLXArray) -> MLXArray {
        if let span = spans.first(where: {
            $0.linear === linear && $0.input === x && $0.rows.lowerBound <= rows.lowerBound
                && rows.upperBound <= $0.rows.upperBound
        }) {
            let start = rows.lowerBound - span.rows.lowerBound
            return span.out[.ellipsis, start ..< (start + rows.count)]
        }
        return inkling2Project(linear, rows, x)
    }
}

/// Report a convolution write to a staged round's tail cache, which keeps the padded input so
/// the round can commit any prefix of it (see ``ConvolutionTailCache``). A no-op outside a round.
@inline(__always)
private func inkling2RecordConvolution(
    _ state: ArraysCache?, slot: Int, previous: MLXArray, input: MLXArray
) {
    guard let tails = state as? ConvolutionTailCache, tails.isRecording else { return }
    tails.record(slot: slot, previous: previous, input: input)
}

/// The reference `ShortConvolution`: a depthwise causal convolution over the previous
/// `kernel - 1` inputs, with the residual added before the `1 / sqrt(kernel + 1)` scale, all in
/// float32. `state[slot]` holds the last `kernel - 1` inputs in float32.
private func inkling2ShortConvolution(
    _ x: MLXArray, taps: MLXArray, state: ArraysCache?, slot: Int
) -> MLXArray {
    if let out = inkling2KernelShortConvolution(x, taps: taps, state: state, slot: slot) {
        return out
    }
    let (batch, channels) = (x.dim(0), x.dim(2))
    let kernel = taps.dim(-1)
    let xf = x.asType(.float32)
    let previous = state?[slot] ?? MLXArray.zeros([batch, kernel - 1, channels], dtype: .float32)
    let context = concatenated([previous, xf], axis: 1)
    inkling2RecordConvolution(state, slot: slot, previous: previous, input: xf)
    state?[slot] = context[0..., (context.dim(1) - (kernel - 1))..., 0...]
    // `mx.conv1d(context, weight [C, K, 1], groups=C)`: tap K - 1 multiplies the current input.
    let weight = taps.asType(.float32).reshaped(channels, kernel, 1)
    let out = conv1d(context, weight, groups: channels)
    return ((out + xf) / Float(Double(kernel + 1).squareRoot())).asType(x.dtype)
}

/// The reference `DynamicShortConvolution`: static taps plus taps projected from the
/// sublayer input, one set per key/value head; `1 / sqrt(2 kernel + 1)` scale, float32.
///
/// - Parameters:
///   - dynamicTaps: the tap projection of the sublayer input, `[B, L, heads * kernel]`.
///   - staticTaps: `[kernel, channels]`.
private func inkling2DynamicShortConvolution(
    _ x: MLXArray, dynamicTaps: MLXArray, staticTaps: MLXArray, heads: Int,
    state: ArraysCache?, slot: Int,
    compiled: (
        @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray)
    )? = nil
) -> MLXArray {
    let (batch, length, channels) = (x.dim(0), x.dim(1), x.dim(2))
    let kernel = staticTaps.dim(0)
    if Inkling2FastPath.uses(.convAdd),
        ShortConvolutionKernels.supportsDynamic(
            x, dynamicTaps: dynamicTaps, staticTaps: staticTaps, heads: heads)
    {
        // One dispatch for the taps, the lag products in the reference's order and the state.
        let previous =
            state?[slot] ?? MLXArray.zeros([batch, kernel - 1, channels], dtype: .float32)
        let result = ShortConvolutionKernels.convolveDynamic(
            x, dynamicTaps: dynamicTaps, staticTaps: staticTaps, heads: heads, state: previous)
        inkling2RecordConvolution(state, slot: slot, previous: previous, input: x)
        state?[slot] = result.state
        return result.out
    }
    let xf = x.asType(.float32)
    let previous = state?[slot] ?? MLXArray.zeros([batch, kernel - 1, channels], dtype: .float32)
    let context = concatenated([previous, xf], axis: 1)
    inkling2RecordConvolution(state, slot: slot, previous: previous, input: xf)
    state?[slot] = context[0..., (context.dim(1) - (kernel - 1))..., 0...]
    if let compiled, kernel == 4 {
        let (p0, p1, p2, p3) = compiled(context, x, dynamicTaps, staticTaps)
        return inkling2CompiledDynamicSum(p0, p1, p2, p3, x)
    }
    let dynamic = dynamicTaps.asType(.float32).reshaped(batch, length, heads, 1, kernel)
    let weights = staticTaps.transposed().reshaped(heads, -1, kernel) + dynamic
    var out = MLXArray.zeros([batch, length, heads, channels / heads], dtype: .float32)
    for lag in 0 ..< kernel {
        let start = kernel - 1 - lag
        let values = context[0..., start ..< (start + length), 0...].reshaped(out.shape)
        out = out + values * weights[.ellipsis, lag]
    }
    return ((out.reshaped(x.shape) + xf) / Float(Double(2 * kernel + 1).squareRoot()))
        .asType(x.dtype)
}

/// The reference `banded_additive_mask` (portable path): `[B, H, L, S]` additive logits in the
/// dtype of `rel`. Backward distances below `extent` get `rel . proj[:, distance]`; farther keys
/// in context get 0; future keys, and keys at or beyond `sliding` when it is positive, get -1e30.
///
/// - Parameters:
///   - rel: `[B, L, H, d_rel]` relative queries.
///   - proj: `[d_rel, extent]`.
///   - queryOffset: position of the first query among the `keys` keys.
private func inkling2BandedMask(
    _ rel: MLXArray, _ proj: MLXArray, queryOffset: Int, keys: Int, sliding: Int, extent: Int
) -> MLXArray {
    let dtype = rel.dtype
    let (batch, length, heads) = (rel.dim(0), rel.dim(1), rel.dim(2))
    let logits = matmul(rel, proj).transposed(0, 2, 1, 3)
    let queryPositions = MLXArray((0 ..< length).map { Int32($0 + queryOffset) })
    let keyPositions = MLXArray((0 ..< keys).map { Int32($0) })
    let distance = queryPositions.reshaped(length, 1) - keyPositions.reshaped(1, keys)
    let index = broadcast(
        clip(distance, min: Int32(0), max: Int32(extent - 1)).reshaped(1, 1, length, keys),
        to: [batch, heads, length, keys])
    var bias = takeAlong(logits, index, axis: -1)
    bias = which(distance .>= Int32(extent), MLXArray(Float(0)).asType(dtype), bias)
    var masked = distance .< Int32(0)
    if sliding > 0 {
        masked = masked .|| (distance .>= Int32(sliding))
    }
    return which(masked, MLXArray(Float(-1e30)).asType(dtype), bias).asType(dtype)
}

// MARK: - Fast decode path

/// mlx-vlm f1618d6d's fast path for Inkling 2, mirrored where mlx-swift can express it:
///
/// - `mx.compile` functions: `l2_clip`, `_softcapped_swiglu`, `_route`, `_combine_routes` and
///   `_attention_residual` (non-shapeless, as `@mx.compile` traces each shape);
/// - the `inkling2_virtual_short_convolution` Metal kernel for bf16 static short convolutions
///   with kernel 4, at most 4 rows, 8 tokens and channels a multiple of 128 (the reference's
///   GPU condition);
/// - the `inkling_banded_mask_v2` Metal kernel for the band bias;
/// - the head's float32 unembedding kept once instead of promoted every step (plain `Linear`
///   heads, at most 15 rows, GPU).
///
/// Not mirrored: the NVFP4 tensor scale inside `gather_qmm` (the pinned mlx-swift binding has no
/// `global_scale` argument; the product is scaled after it, in one compiled multiply and cast).
///
/// The fast path is not the same op sequence as the portable path (fused kernels accumulate in
/// float32 where the portable mask runs a bf16 matmul), so the plain path stays as the parity
/// oracle: `INKLING2_COMPILED=0` in the environment, or ``enabled`` set to false, selects it.
public enum Inkling2FastPath {
    nonisolated(unsafe) public static var enabled: Bool =
        ProcessInfo.processInfo.environment["INKLING2_COMPILED"] != "0"

    /// Decode levers of the fast path beyond the reference's own fusions, all on by default.
    /// An exact lever (``isExact``) gives the same values in the same op order; the others
    /// (ports of Ollama's Inkling kernels, Ollama pull requests 19808 and 19843) reduce in another
    /// order and are gated on greedy token parity with the mlx-vlm oracle.
    public enum Lever: String, CaseIterable, Sendable {
        /// The short-convolution kernel also writes the next float32 state.
        case convState = "convstate"
        /// Float32 stacks of completed residual blocks, built once per forward pass.
        case blockStack = "blockstack"
        /// Compiled elementwise tails: message controllers, output gate, residual adds,
        /// dynamic convolutions, log scaling. No fused kernel adds a product it computes.
        case fusedTails = "tails"
        /// One kernel per attention-residual mix (sources, scores, softmax, mixture), with the
        /// following input RMS norm where no message controller sits between them; the message
        /// bank and messages of later passes use the same kernel.
        case residualMix = "mix"
        /// The message controllers in two kernels per launch (down product with the unit RMS
        /// norms folded in, then gain/forget and the blend); a visit's attn, k and v controllers
        /// share one launch.
        case controllers = "ctrl"
        /// The attention inputs in one kernel: query and relative-query clips with the global
        /// layers' log scaling, the key clip and the value norm, written in attention's layouts.
        case attentionInputs = "inputs"
        /// Short convolutions in one kernel each, with their next state: the static ones add the
        /// attention residual or the layer output's residual in the kernel, the global layers'
        /// dynamic ones compute their taps and lag products in the kernel.
        case convAdd = "convadd"
        /// One quantized product per (fused projection, input) at one-token decode (one row or a
        /// continuous batch of rows), sliced into the parts, instead of one product per part.
        case oneProjection = "oneproj"
        /// The router's top-k, gather of the chosen scores, at single-row decode in the fork's
        /// shared one-dispatch top-k kernel instead of the sort and gather.
        case router = "router"
        /// Single-row decode attention reads the sliding-window ring as stored, with the
        /// ordering in the band mask, and takes the query-dependent sink as the attention
        /// kernel's sink logit instead of a concatenated zero key and value.
        case sinkRing = "sinkring"
        /// A speculative verify's expert products sorted by expert, each expert's weight tile
        /// read and decoded once for up to four of its routes (``GroupedExpertMatvec``, mlx-vlm
        /// pull request 2798) instead of once per route; every route keeps its one-route
        /// `gather_qmm` reduction.
        case groupedExperts = "grouped"

        public var isExact: Bool {
            switch self {
            case .convState, .blockStack, .fusedTails, .convAdd, .router, .groupedExperts:
                return true
            // One wide quantized product tiles its reduction differently from the per-part
            // products (max |d| 1.53 on the real-weights check), so it is gated on token parity.
            case .residualMix, .controllers, .attentionInputs, .oneProjection, .sinkRing:
                return false
            }
        }
    }

    /// Levers switched off, for A/B measurement only: `INKLING2_FAST_OFF`, a comma list of
    /// ``Lever`` raw values. An unknown name stops the process, so a typo cannot leave a lever on
    /// while its A/B is read as off.
    nonisolated(unsafe) public static var off: Set<Lever> = levers(
        ProcessInfo.processInfo.environment["INKLING2_FAST_OFF"] ?? "")

    static func levers(_ list: String) -> Set<Lever> {
        Set(
            list.split(separator: ",").map { name in
                guard let lever = Lever(rawValue: String(name)) else {
                    fatalError(
                        "INKLING2_FAST_OFF: unknown lever \(name); known: "
                            + Lever.allCases.map(\.rawValue).joined(separator: ","))
                }
                return lever
            })
    }

    static func uses(_ lever: Lever) -> Bool { enabled && !off.contains(lever) }

    static var onGPU: Bool { Device.defaultDevice().deviceType == .gpu }
}

/// `l2_clip` without a scale, compiled.
private func inkling2CompiledL2Clip(threshold: Float) -> @Sendable (MLXArray) -> MLXArray {
    compile(shapeless: false) { x in
        let v = x.asType(.float32)
        let norm = v.square().sum(axis: -1, keepDims: true).sqrt()
        return (v * minimum(MLXArray(threshold) / (norm + Float(1e-6)), Float(1))).asType(x.dtype)
    }
}

/// `l2_clip` with a per-head scale, compiled.
private func inkling2CompiledScaledL2Clip(threshold: Float) -> @Sendable (MLXArray, MLXArray) -> MLXArray {
    compile(shapeless: false) { x, scale in
        let v = x.asType(.float32) * scale.asType(.float32)
        let norm = v.square().sum(axis: -1, keepDims: true).sqrt()
        return (v * minimum(MLXArray(threshold) / (norm + Float(1e-6)), Float(1))).asType(x.dtype)
    }
}

/// `_softcapped_swiglu(up, gate)`, compiled; returns the gate's dtype.
private func inkling2CompiledSoftcappedSwiGLU(gateCap: Float, upCap: Float)
    -> @Sendable (MLXArray, MLXArray) -> MLXArray
{
    compile(shapeless: false) { gate, up in
        let g = gate.asType(.float32)
        let u = up.asType(.float32)
        return (tanh(g / gateCap) * gateCap * sigmoid(g) * tanh(u / upCap) * upCap)
            .asType(gate.dtype)
    }
}

/// `_route(x, weight, bias, top_k, route_scale)`, compiled: (indices, weights).
private func inkling2CompiledRoute(topK: Int, routeScale: Float)
    -> @Sendable (MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray)
{
    compile(shapeless: false) { x, weight, bias in
        let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).transposed()))
        let indices = argPartition(-(scores + bias), kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        let chosen = takeAlong(scores, indices, axis: -1)
        let weights = chosen / (chosen.sum(axis: -1, keepDims: true) + Float(1e-20)) * routeScale
        return (indices, weights)
    }
}

/// The router's scores and bias-corrected selection values, compiled: `sigmoid(x W^T)` in
/// float32 and `scores + bias`, as ``inkling2CompiledRoute(topK:routeScale:)`` computes them.
private let inkling2CompiledRouteScores:
    @Sendable (MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray) =
        compile(shapeless: false) { x, weight, bias in
            let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).transposed()))
            return (scores, scores + bias)
        }

/// ``inkling2CompiledRouteScores`` for a batch of rows against a `[rows, K, experts]` weight
/// (``Inkling2SparseMoE/batchedScores(_:)``): the same sigmoid and bias.
private let inkling2CompiledBatchedRouteScores:
    @Sendable (MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray) =
        compile(shapeless: false) { x, weight, bias in
            let scores = sigmoid(matmul(x, weight))
            return (scores, scores + bias)
        }

/// The router's weights from the chosen scores, compiled: normalised over the chosen experts
/// and multiplied by `route_scale`, as ``inkling2CompiledRoute(topK:routeScale:)`` computes them.
private func inkling2CompiledRouteWeights(routeScale: Float) -> @Sendable (MLXArray) -> MLXArray {
    compile(shapeless: false) { chosen in
        chosen / (chosen.sum(axis: -1, keepDims: true) + Float(1e-20)) * routeScale
    }
}

/// `_combine_routes(out, weights)`, compiled.
private let inkling2CompiledCombineRoutes: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: false) { out, weights in
        (out.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(out.dtype)
    }

/// `_attention_residual(states, query, normalize_values)`, compiled; `states` is float32.
private func inkling2CompiledAttentionResidual(normalizesValues: Bool)
    -> @Sendable (MLXArray, MLXArray) -> MLXArray
{
    compile(shapeless: false) { states, query in
        let width = states.dim(-1)
        let keys = MLXFast.rmsNorm(states, weight: MLXArray.mlxNone, eps: 1e-6)
        let scores =
            matmul(keys, query.reshaped(-1, width).transposed()) * inkling2InverseSquareRoot(width)
        let weights = softmax(scores, axis: -2).swappedAxes(-1, -2)
        return matmul(weights, normalizesValues ? keys : states)
    }
}

/// The NVFP4 tensor scale after a float32 `gather_qmm`, compiled: `(product * factor)` cast to
/// the dtype of `like`.
private let inkling2CompiledScaleProduct: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: false) { product, factor, like in
        (product * factor).asType(like.dtype)
    }

// The fused tails (fast-path lever ``Inkling2FastPath/Lever/fusedTails``) keep the reference's
// ops in its order. No fused kernel holds a product that feeds an addition: the Metal compiler
// could contract the pair into one fused multiply-add, which rounds once where the reference's
// separate kernels round twice. Where the reference adds products, the products come out of one
// compiled function and the sum is a separate one.

/// `MessageController.__call__` up to its last addition, compiled: the two unit RMS norms, the
/// down/gain/forget products and `((1 - tanh(f)) x, tanh(g) m)`, which the caller adds. Four
/// elementwise kernels fewer than the op-by-op blend. `down` is `[2H, rank]`, `gainForget`
/// `[rank, 2H]` (gain, then forget).
private func inkling2CompiledBlendTerms(eps: Float)
    -> @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray)
{
    compile(shapeless: false) { x, message, down, gainForget in
        let width = x.dim(-1)
        let pair = concatenated(
            [
                MLXFast.rmsNorm(x, weight: MLXArray.mlxNone, eps: eps),
                MLXFast.rmsNorm(message, weight: MLXArray.mlxNone, eps: eps),
            ], axis: -1)
        let hidden = matmul(pair.asType(down.dtype), down).asType(.float32)
        let gain = tanh(matmul(hidden, gainForget[0..., ..<width]))
        let forget = tanh(matmul(hidden, gainForget[0..., width...]))
        return ((Float(1) - forget) * x, gain * message)
    }
}

/// The attention output gate, compiled: `(out * sigmoid(gate))` in float32, cast back to the
/// dtype of `out`.
private let inkling2CompiledOutputGate: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: false) { out, gate in
        (out.asType(.float32) * sigmoid(gate.asType(.float32))).asType(out.dtype)
    }

/// The attention residual of a layer that does not close a block, compiled: `conv + x` in
/// float32.
private let inkling2CompiledResidual: @Sendable (MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: false) { convolved, x in
        convolved.asType(.float32) + x.asType(.float32)
    }

/// A layer's output, compiled: `residual + conv` in float32, cast to the dtype of `like`.
private let inkling2CompiledLayerOutput: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray =
    compile(shapeless: false) { residual, convolved, like in
        (residual + convolved.asType(.float32)).asType(like.dtype)
    }

/// The global layers' log scaling applied to queries and relative queries, compiled: both
/// `(v * tau)` in float32, cast back. `tau` is `[L, 1, 1]`, computed op by op by the caller.
private let inkling2CompiledLogScaling:
    @Sendable (MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray) =
        compile(shapeless: false) { queries, relative, tau in
            (
                (queries.asType(.float32) * tau).asType(queries.dtype),
                (relative.asType(.float32) * tau).asType(relative.dtype)
            )
        }

/// The dynamic short convolution's lag products, compiled: the tap weights (static plus
/// dynamic) and `context[lag window] * weights[..., lag]` for each of the 4 lags, lag 0 first.
/// Kernel size 4 only.
private func inkling2CompiledDynamicProducts(heads: Int)
    -> @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray)
{
    compile(shapeless: false) { context, x, dynamicTaps, staticTaps in
        let (batch, length, channels) = (x.dim(0), x.dim(1), x.dim(2))
        let kernel = staticTaps.dim(0)
        let dynamic = dynamicTaps.asType(.float32).reshaped(batch, length, heads, 1, kernel)
        let weights = staticTaps.transposed().reshaped(heads, -1, kernel) + dynamic
        let shape = [batch, length, heads, channels / heads]
        let products = (0 ..< kernel).map { lag -> MLXArray in
            let start = kernel - 1 - lag
            return context[0..., start ..< (start + length), 0...].reshaped(shape)
                * weights[.ellipsis, lag]
        }
        return (products[0], products[1], products[2], products[3])
    }
}

/// The dynamic short convolution's sum, compiled: `0 + p0 + p1 + p2 + p3` in the reference's
/// order (from a broadcast zero, as `zeros_like` starts it), the residual, the
/// `1 / sqrt(2 kernel + 1)` scale and the cast to the dtype of `x`. Kernel size 4 only.
private let inkling2CompiledDynamicSum:
    @Sendable (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray =
        compile(shapeless: false) { p0, p1, p2, p3, x in
            var out = broadcast(MLXArray(Float(0)), to: p0.shape)
            for product in [p0, p1, p2, p3] { out = out + product }
            return ((out.reshaped(x.shape) + x.asType(.float32)) / Float(Double(9).squareRoot()))
                .asType(x.dtype)
        }

private final class Inkling2Kernels: @unchecked Sendable {
    static let shared = Inkling2Kernels()

    /// The short convolution's unread mask (`HAS_MASK` false) and its `sqrt(width + 1)` divisor
    /// for width 4, as the reference passes them, but held once: host data, so no fill kernel
    /// runs per call.
    let noMask = MLXArray([false], [1, 1])
    let divisor4 = MLXArray(Float(Double(5).squareRoot()))

    /// mlx-vlm `models/inkling2/kernels.py` `_short_convolution` (math mode safe, MLX's default).
    let shortConvolution = MLXFast.metalKernel(
        name: "inkling2_virtual_short_convolution",
        inputNames: ["state", "weight", "x", "mask", "divisor"],
        outputNames: ["out"],
        source: """
                uint i = thread_position_in_grid.x;
                int B = x_shape[0], L = x_shape[1], C = x_shape[2];
                if (i >= B * L * C) return;
                int c = i % C, t = (i / C) % L, b = i / (C * L);
                float value = 0;
                for (int j = 0; j < W; ++j) {
                    int p = t + j - W + 1;
                    float xv = p < 0
                        ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                                      + c * state_strides[2]])
                        : ((HAS_MASK && !mask[b * mask_strides[0] + p * mask_strides[1]])
                            ? 0.0f
                            : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]));
                    float w = weight[c * weight_strides[0] + j * weight_strides[1]];
                    value = value + xv * w;
                }
                out[i] = T((value + float(x[b * x_strides[0] + t * x_strides[1]
                                           + c * x_strides[2]])) / divisor);
            """,
        ensureRowContiguous: false)

    /// ``shortConvolution`` with a second output, `nstate [B, W - 1, C]` float32: the last
    /// `W - 1` rows of the virtual state/input concatenation, the reference's
    /// `concatenate([state, x], axis=1)[:, -(W - 1):]` (no mask). `out` is computed as in the
    /// reference kernel; the state rows are copies, so both outputs are exact. The thread of
    /// each channel's last token writes that channel's state.
    let shortConvolutionWithState = MLXFast.metalKernel(
        name: "inkling2_virtual_short_convolution_state",
        inputNames: ["state", "weight", "x", "mask", "divisor"],
        outputNames: ["out", "nstate"],
        source: """
                uint i = thread_position_in_grid.x;
                int B = x_shape[0], L = x_shape[1], C = x_shape[2];
                if (i >= B * L * C) return;
                int c = i % C, t = (i / C) % L, b = i / (C * L);
                float value = 0;
                for (int j = 0; j < W; ++j) {
                    int p = t + j - W + 1;
                    float xv = p < 0
                        ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                                      + c * state_strides[2]])
                        : ((HAS_MASK && !mask[b * mask_strides[0] + p * mask_strides[1]])
                            ? 0.0f
                            : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]));
                    float w = weight[c * weight_strides[0] + j * weight_strides[1]];
                    value = value + xv * w;
                }
                out[i] = T((value + float(x[b * x_strides[0] + t * x_strides[1]
                                           + c * x_strides[2]])) / divisor);
                if (t == L - 1) {
                    for (int s = 0; s < W - 1; ++s) {
                        int p = L + s - (W - 1);
                        nstate[(b * (W - 1) + s) * C + c] = p < 0
                            ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                                          + c * state_strides[2]])
                            : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]);
                    }
                }
            """,
        ensureRowContiguous: false)

    /// mlx-vlm `models/inkling/language.py` `_mask_v2_kernel`.
    let bandedMask = MLXFast.metalKernel(
        name: "inkling_banded_mask_v2",
        inputNames: ["rel", "proj", "kshape"],
        outputNames: ["out"],
        source: """
                const int B  = rel_shape[0];
                const int LQ = rel_shape[1];
                const int H  = rel_shape[2];
                const int S  = kshape_shape[2];
                uint j  = thread_position_in_grid.x;
                uint i  = thread_position_in_grid.y;
                uint bh = thread_position_in_grid.z;
                if ((int)i >= LQ || (int)j >= S || (int)bh >= B * H) return;
                uint b = bh / H, h = bh % H;
                int dist = ((int)i + (S - LQ)) - (int)j;
                T val;
                if (dist < 0) {
                    val = (T)(-1e30f);
                } else if (SLIDING > 0 && dist >= (int)SLIDING) {
                    val = (T)(-1e30f);
                } else if (dist < (int)REL_EXTENT) {
                    float acc = 0.0f;
                    const size_t rbase = (size_t)b * rel_strides[0]
                        + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
                    for (uint d = 0; d < D_REL; ++d)
                        acc += (float)rel[rbase + (size_t)d * rel_strides[3]]
                             * (float)proj[(size_t)d * proj_strides[0]
                                           + (size_t)dist * proj_strides[1]];
                    val = (T)acc;
                } else {
                    val = (T)0;
                }
                out[(((size_t)b * H + h) * LQ + i) * S + j] = val;
            """,
        ensureRowContiguous: false)
}

/// The reference's GPU short convolution: one kernel over the virtual state/input concatenation;
/// the state keeps the last `kernel - 1` inputs in float32. Nil when the reference's kernel
/// condition does not hold, so the caller takes the portable path.
private func inkling2KernelShortConvolution(
    _ x: MLXArray, taps: MLXArray, state: ArraysCache?, slot: Int
) -> MLXArray? {
    let kernel = taps.dim(-1)
    guard Inkling2FastPath.enabled, Inkling2FastPath.onGPU, x.dtype == .bfloat16, kernel == 4,
        x.ndim == 3, x.dim(0) <= 4, x.dim(1) <= 8, x.dim(2) % 128 == 0
    else { return nil }
    let (batch, channels) = (x.dim(0), x.dim(2))
    let previous = state?[slot] ?? MLXArray.zeros([batch, kernel - 1, channels], dtype: .float32)
    let kernels = Inkling2Kernels.shared
    let inputs: [any ScalarOrArray] = [previous, taps, x, kernels.noMask, kernels.divisor4]
    let template: [(String, any KernelTemplateArg)] = [
        ("T", x.dtype), ("W", kernel), ("HAS_MASK", false),
    ]
    if Inkling2FastPath.uses(.convState) {
        // One dispatch instead of the kernel plus a cast and a two-part concatenation.
        let results = kernels.shortConvolutionWithState(
            inputs, template: template, grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [x.shape, [batch, kernel - 1, channels]],
            outputDTypes: [x.dtype, .float32])
        inkling2RecordConvolution(state, slot: slot, previous: previous, input: x)
        state?[slot] = results[1]
        return results[0]
    }
    if let state {
        let context = concatenated([previous, x.asType(.float32)], axis: 1)
        inkling2RecordConvolution(state, slot: slot, previous: previous, input: x)
        state[slot] = context[0..., (context.dim(1) - (kernel - 1))..., 0...]
    }
    return kernels.shortConvolution(
        inputs, template: template, grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
        outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
}

/// The static short convolution with a residual added after its rounding, in one kernel
/// (``Inkling2FastPath/Lever/convAdd``): `residual + conv(x)` in float32, cast to
/// `outputDType`, or `conv(x)` cast to `outputDType` without a residual. Bit-identical to
/// ``inkling2ShortConvolution(_:taps:state:slot:)`` followed by the add. Nil when the lever is
/// off or the decode kernel's condition does not hold.
private func inkling2ShortConvolutionAdding(
    _ x: MLXArray, taps: MLXArray, state: ArraysCache?, slot: Int, residual: MLXArray?,
    outputDType: DType
) -> MLXArray? {
    guard Inkling2FastPath.uses(.convAdd), ShortConvolutionKernels.supportsStatic(x, taps: taps),
        residual.map({ $0.shape == x.shape }) ?? true
    else { return nil }
    let (batch, channels) = (x.dim(0), x.dim(2))
    let previous = state?[slot] ?? MLXArray.zeros([batch, 3, channels], dtype: .float32)
    let result = ShortConvolutionKernels.convolve(
        x, taps: taps, state: previous, residual: residual, outputDType: outputDType)
    inkling2RecordConvolution(state, slot: slot, previous: previous, input: x)
    state?[slot] = result.state
    return result.out
}

/// The reference's GPU band bias (`_mask_v2_kernel`): `[B, H, L, S]` in the dtype of `rel`, for
/// queries that are the last `L` of the `S` keys. Nil off the fast path.
private func inkling2KernelBandedMask(
    _ rel: MLXArray, _ proj: MLXArray, keys: MLXArray, sliding: Int, extent: Int
) -> MLXArray? {
    guard Inkling2FastPath.enabled, Inkling2FastPath.onGPU else { return nil }
    let (batch, length, heads, relativeDim) = (rel.dim(0), rel.dim(1), rel.dim(2), rel.dim(3))
    let size = keys.dim(2)
    func roundUp(_ a: Int) -> Int { (a + 7) / 8 * 8 }
    return Inkling2Kernels.shared.bandedMask(
        [rel, proj, keys],
        template: [
            ("T", rel.dtype), ("D_REL", relativeDim), ("REL_EXTENT", extent), ("SLIDING", sliding),
        ],
        grid: (roundUp(size), roundUp(length), batch * heads), threadGroup: (8, 8, 1),
        outputShapes: [[batch, heads, length, size]], outputDTypes: [rel.dtype])[0]
}

/// The head's float32 unembedding, converted once (mlx-vlm `_head_projection_cache`). Not a
/// module parameter.
final class Inkling2HeadProjectionCache {
    private var source: MLXArray?
    private var projected: MLXArray?

    func projection(of weight: MLXArray) -> MLXArray {
        if let source, source === weight, let projected { return projected }
        let converted = weight.asType(.float32)
        eval(converted)
        source = weight
        projected = converted
        return converted
    }
}

/// Constant zero arrays built and evaluated once per shape and dtype. Not a module parameter.
final class Inkling2Constants {
    private var arrays = [String: MLXArray]()

    func zeros(_ shape: [Int], _ dtype: DType) -> MLXArray {
        let key = "\(shape) \(dtype)"
        if let cached = arrays[key] { return cached }
        let value = MLXArray.zeros(shape, dtype: dtype)
        eval(value)
        arrays[key] = value
        return value
    }
}

/// Float32 stacks of completed residual blocks, `[B, L, n, H]`, for one forward pass.
///
/// Every residual mix stacks the completed blocks with the current partial state. The block list
/// only grows by appends and goes back to the prelude's list at each pass, so its stack is built
/// once per list (extending the longest cached prefix, by array identity) and every mix adds the
/// partial alone: two copies instead of a cast per bf16 block and a copy per block. The values
/// and their order are those of `stack([*blocks, partial])`.
final class Inkling2BlockStacks {
    private var entries = [(blocks: [MLXArray], stacked: MLXArray)]()

    /// `stack(blocks, axis: -2)` in float32; `blocks` must not be empty.
    func stacked(_ blocks: [MLXArray]) -> MLXArray {
        var prefix: (count: Int, stacked: MLXArray)?
        for entry in entries where entry.blocks.count <= blocks.count {
            if let prefix, entry.blocks.count <= prefix.count { continue }
            if zip(entry.blocks, blocks).allSatisfy({ $0 === $1 }) {
                prefix = (entry.blocks.count, entry.stacked)
            }
        }
        if let prefix, prefix.count == blocks.count { return prefix.stacked }
        let rest = blocks[(prefix?.count ?? 0)...].map {
            $0.asType(.float32).expandedDimensions(axis: -2)
        }
        let result = concatenated((prefix.map { [$0.stacked] } ?? []) + rest, axis: -2)
        entries.append((blocks, result))
        return result
    }
}

// MARK: - Modules

/// Softmax mix over completed blocks and the current partial state ("attention residual").
/// One query per output: 1 for most sublayer inputs, 3 for a global layer's Q/K/V inputs.
final class Inkling2AttentionResidual: Module {
    let normalizesValues: Bool
    private let compiled: @Sendable (MLXArray, MLXArray) -> MLXArray

    @ParameterInfo(key: "query") var query: MLXArray

    init(queries: Int, dimensions: Int, normalizesValues: Bool = true) {
        self.normalizesValues = normalizesValues
        compiled = inkling2CompiledAttentionResidual(normalizesValues: normalizesValues)
        _query.wrappedValue = MLXArray.zeros([queries, dimensions], dtype: .float32)
        super.init()
    }

    /// `_attention_residual(stack([*blocks, partial], axis=-2), query)`: `[B, L, queries, H]`,
    /// float32.
    ///
    /// - Parameter stacks: the forward pass's block stacks (fast path), or nil.
    func callAsFunction(
        _ blocks: [MLXArray], _ partial: MLXArray, stacks: Inkling2BlockStacks? = nil
    ) -> MLXArray {
        if let mixed = fused(blocks, partial) { return mixed }
        let states: MLXArray
        if let stacks, !blocks.isEmpty {
            states = concatenated(
                [stacks.stacked(blocks), partial.asType(.float32).expandedDimensions(axis: -2)],
                axis: -2)
        } else {
            states = stacked((blocks + [partial]).map { $0.asType(.float32) }, axis: -2)
        }
        if Inkling2FastPath.enabled { return compiled(states, query) }
        let width = states.dim(-1)
        let keys = inkling2UnitRMSNorm(states, eps: 1e-6)
        let scores =
            matmul(keys, query.reshaped(-1, width).transposed()) * inkling2InverseSquareRoot(width)
        let weights = softmax(scores, axis: -2).swappedAxes(-1, -2)
        return matmul(weights, normalizesValues ? keys : states)
    }

    /// Fast-path lever ``Inkling2FastPath/Lever/residualMix``: the mix in one kernel
    /// (``ResidualMixKernels``, ported from Ollama pull requests 19808 and 19843). With `norm`
    /// (`[queries, H]` RMS norm weights) each mixture also goes through its input norm and is
    /// rounded once to `dtype`. Nil where the lever is off or the kernel does not apply.
    func fused(
        _ blocks: [MLXArray], _ partial: MLXArray, norm: MLXArray? = nil, normEps: Float = 0,
        dtype: DType = .float32
    ) -> MLXArray? {
        guard Inkling2FastPath.uses(.residualMix), normalizesValues else { return nil }
        let sources = blocks + [partial]
        guard ResidualMixKernels.supports(sources, query: query) else { return nil }
        return ResidualMixKernels.mix(
            sources, query: query, eps: 1e-6, scale: inkling2InverseSquareRoot(partial.dim(-1)),
            norm: norm, normEps: normEps, outputDType: dtype)
    }
}

/// Norm weights stacked `[n, H]` for the fused residual mix, built and evaluated once per set of
/// weight arrays (by identity). Not a module parameter.
final class Inkling2StackedNormWeights {
    private var entries = [String: (weights: [MLXArray], stacked: MLXArray)]()

    func stacked(_ key: String, _ weights: [MLXArray]) -> MLXArray {
        if let entry = entries[key], entry.weights.count == weights.count,
            zip(entry.weights, weights).allSatisfy({ $0 === $1 })
        {
            return entry.stacked
        }
        let result = MLX.stacked(weights, axis: 0)
        eval(result)
        entries[key] = (weights, result)
        return result
    }
}

/// A core layer's four message queries (attn, k, v, mlp).
final class Inkling2LoopMessage: Module {
    @ParameterInfo(key: "query") var query: MLXArray

    init(dimensions: Int) {
        _query.wrappedValue = MLXArray.zeros([4, dimensions], dtype: .float32)
        super.init()
    }
}

/// Stacked, packed weights of one expert projection, `[experts, outputDims, packed inputs]`.
final class Inkling2ExpertProjection: Module {
    let format: Inkling2ExpertFormat
    let inputDims: Int
    let outputDims: Int

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "scales") var scales: MLXArray
    @ParameterInfo(key: "biases") var biases: MLXArray?
    /// NVFP4 only: the per-expert tensor scale the product is multiplied by, mlx-vlm's
    /// `weight_scale_2` (source: `amax / outer_scale_denominator`; oQ: `global_scale / 2688`).
    @ParameterInfo(key: "weight_scale_2") var tensorScale: MLXArray?

    init(experts: Int, inputDims: Int, outputDims: Int, format: Inkling2ExpertFormat) {
        self.format = format
        self.inputDims = inputDims
        self.outputDims = outputDims
        let groups = inputDims / format.groupSize
        _weight.wrappedValue = MLXArray.zeros(
            [experts, outputDims, inputDims * format.bits / 32], dtype: .uint32)
        let scaleType: DType = format.mode == .affine ? .bfloat16 : .uint8
        _scales.wrappedValue = MLXArray.zeros([experts, outputDims, groups], dtype: scaleType)
        _biases.wrappedValue =
            format.hasBiases
            ? MLXArray.zeros([experts, outputDims, groups], dtype: .bfloat16) : nil
        _tensorScale.wrappedValue =
            format.hasGlobalScale ? MLXArray.zeros([experts], dtype: .float32) : nil
        super.init()
    }

    /// `x [..., 1, inputDims]` through the experts `indices` names: `[..., 1, outputDims]`.
    ///
    /// NVFP4 follows the reference's `ScaledQuantizedSwitchLinear` portable path: the product is
    /// taken in float32, multiplied by the routed expert's `weight_scale_2` after the product,
    /// and rounded to the input dtype once. The pinned `gatherQuantizedMM` has no global-scale
    /// argument, so the reference's in-kernel scaling on the GPU is not reproduced.
    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool) -> MLXArray {
        if let tensorScale {
            let product = gatherQuantizedMM(
                x.asType(.float32), weight, scales: scales, biases: nil, rhsIndices: indices,
                transpose: true, groupSize: format.groupSize, bits: format.bits,
                mode: format.mode, sortedIndices: sortedIndices)
            let factor = tensorScale.asType(.float32)[indices].reshaped(indices.shape + [1, 1])
            if Inkling2FastPath.enabled { return inkling2CompiledScaleProduct(product, factor, x) }
            return (product * factor).asType(x.dtype)
        }
        return gatherQuantizedMM(
            x, weight, scales: scales, biases: biases, rhsIndices: indices, transpose: true,
            groupSize: format.groupSize, bits: format.bits, mode: format.mode,
            sortedIndices: sortedIndices)
    }

    /// Whether ``grouped(_:experts:source:destination:)`` covers this projection for inputs of
    /// `dtype`.
    func supportsGrouped(_ dtype: DType) -> Bool {
        GroupedExpertMatvec.valuesPerLane(
            mode: format.mode, bits: format.bits, groupSize: format.groupSize,
            inputDims: inputDims, outputDims: outputDims) != nil
            && (format.mode != .affine || (scales.dtype == dtype && biases?.dtype == dtype))
    }

    /// The sorted routes of a verify, `x [vectors, inputDims]` to `[routes, outputDims]`, through
    /// the grouped kernel: each route equals ``callAsFunction(_:_:sortedIndices:)`` for it alone
    /// (NVFP4's tensor scale multiplies the float32 product before the one rounding). Nil when
    /// the kernel does not cover the inputs.
    func grouped(_ x: MLXArray, experts: MLXArray, source: MLXArray, destination: MLXArray)
        -> MLXArray?
    {
        GroupedExpertMatvec.project(
            x, weight: weight, scales: scales, biases: biases, productScale: tensorScale,
            mode: format.mode, bits: format.bits, groupSize: format.groupSize, experts: experts,
            source: source, destination: destination)
    }
}

/// `w13` holds gate and up interleaved by output row (gate on even rows); `w2` is down.
final class Inkling2Experts: Module {
    let intermediateSize: Int
    let gateSoftcap: Float
    let upSoftcap: Float
    private let compiledActivation: @Sendable (MLXArray, MLXArray) -> MLXArray

    @ModuleInfo(key: "w13") var gateUp: Inkling2ExpertProjection
    @ModuleInfo(key: "w2") var down: Inkling2ExpertProjection

    init(_ config: Inkling2TextConfiguration, gateUp: Inkling2ExpertFormat, down: Inkling2ExpertFormat) {
        intermediateSize = config.intermediateSize
        gateSoftcap = config.gateSoftcap
        upSoftcap = config.upSoftcap
        compiledActivation = inkling2CompiledSoftcappedSwiGLU(
            gateCap: config.gateSoftcap, upCap: config.upSoftcap)
        _gateUp.wrappedValue = Inkling2ExpertProjection(
            experts: config.experts, inputDims: config.hiddenSize,
            outputDims: 2 * config.intermediateSize, format: gateUp)
        _down.wrappedValue = Inkling2ExpertProjection(
            experts: config.experts, inputDims: config.intermediateSize,
            outputDims: config.hiddenSize, format: down)
        super.init()
    }

    /// The reference `SwitchGLU` with `SoftcappedSwiGLU`: `[B, L, H]` and `[B, L, k]` routes to
    /// `[B, L, k, H]`. Gate and up come from one product over the interleaved `w13` rows; each
    /// output is the same dot product the reference's separate gate and up products take.
    /// - Parameter verify: a speculative verify (``Inkling2VerifyRows``): its routes take the
    /// grouped expert kernel where it covers them (``grouped(_:_:)``).
    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, verify: Bool = false) -> MLXArray {
        if verify, let out = grouped(x, indices) { return out }
        var h = x.expandedDimensions(axes: [-2, -3])
        let sorts = indices.size >= 64
        var routes = indices
        var inverseOrder: MLXArray?
        if sorts {
            let (sortedInput, sortedRoutes, inverse) = gatherSort(x: h, indices: indices)
            h = sortedInput
            routes = sortedRoutes
            inverseOrder = inverse
        }
        let fused = gateUp(h, routes, sortedIndices: sorts)
        let pairs = fused.reshaped(Array(fused.shape.dropLast()) + [intermediateSize, 2])
        let activated: MLXArray
        if Inkling2FastPath.enabled {
            activated = compiledActivation(pairs[.ellipsis, 0], pairs[.ellipsis, 1])
        } else {
            let gate = pairs[.ellipsis, 0].asType(.float32)
            let up = pairs[.ellipsis, 1].asType(.float32)
            // `_softcapped_swiglu`, in the reference's order of operations.
            activated =
                (tanh(gate / gateSoftcap) * gateSoftcap * sigmoid(gate) * tanh(up / upSoftcap)
                * upSoftcap).asType(fused.dtype)
        }
        var out = down(activated, routes, sortedIndices: sorts)
        if let inverseOrder {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }

    /// A verify's `[1, L, H]` rows (2 to 8) and `[1, L, k]` routes through the grouped expert
    /// kernel (mlx-vlm `grouped_expert_projections`): the routes sorted by expert, gate/up read
    /// each routed token, down writes each route back to its router position. Every route's
    /// products equal the one-route `gather_qmm` products of ``callAsFunction(_:_:verify:)``, and
    /// the activation is the same compiled function, so the result is bit-identical. Nil (the
    /// caller's path) off the fast path, off the GPU, or for storage the kernel does not cover.
    func grouped(_ x: MLXArray, _ indices: MLXArray) -> MLXArray? {
        guard Inkling2FastPath.uses(.groupedExperts), Inkling2FastPath.onGPU, x.ndim == 3,
            x.dim(0) == 1, (2 ... Inkling2VerifyRows.maximum).contains(x.dim(1)),
            indices.ndim == 3, Array(indices.shape.prefix(2)) == Array(x.shape.prefix(2)),
            indices.size <= GroupedExpertMatvec.maximumRoutes,
            gateUp.supportsGrouped(x.dtype), down.supportsGrouped(x.dtype)
        else { return nil }
        let top = indices.dim(-1)
        let routes = indices.flattened().asType(.int32)
        let order = argSort(routes).asType(.int32)
        let experts = routes[order]
        let identity = MLXArray(0 ..< routes.size).asType(.int32)
        guard
            let fused = gateUp.grouped(
                x.reshaped(x.dim(1), x.dim(2)), experts: experts, source: order.floorDivide(top),
                destination: identity)
        else { return nil }
        let pairs = fused.reshaped(routes.size, intermediateSize, 2)
        let activated = compiledActivation(pairs[.ellipsis, 0], pairs[.ellipsis, 1])
        guard
            let out = down.grouped(
                activated, experts: experts, source: identity, destination: order)
        else { return nil }
        return out.reshaped(indices.shape + [out.dim(-1)])
    }
}

final class Inkling2SparseMoE: Module {
    let topK: Int
    let routeScale: Float
    private let compiledRoute: @Sendable (MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray)
    private let compiledRouteWeights: @Sendable (MLXArray) -> MLXArray

    @ParameterInfo(key: "router_weight") var routerWeight: MLXArray
    @ParameterInfo(key: "router_bias") var routerBias: MLXArray
    @ModuleInfo(key: "experts") var experts: Inkling2Experts

    init(_ config: Inkling2TextConfiguration, gateUp: Inkling2ExpertFormat, down: Inkling2ExpertFormat) {
        topK = config.expertsPerToken
        routeScale = config.routeScale
        compiledRoute = inkling2CompiledRoute(topK: config.expertsPerToken, routeScale: config.routeScale)
        compiledRouteWeights = inkling2CompiledRouteWeights(routeScale: config.routeScale)
        _routerWeight.wrappedValue = MLXArray.zeros(
            [config.experts, config.hiddenSize], dtype: .float32)
        _routerBias.wrappedValue = MLXArray.zeros([config.experts], dtype: .float32)
        _experts.wrappedValue = Inkling2Experts(config, gateUp: gateUp, down: down)
        super.init()
    }

    /// `_route`: sigmoid scores in float32, top-k of the bias-corrected scores, weights
    /// normalised over the chosen experts and multiplied by `route_scale`.
    /// - Parameter verify: a speculative verify (``Inkling2VerifyRows``).
    func route(_ x: MLXArray, verify: Bool = false) -> (indices: MLXArray, weights: MLXArray) {
        let rows = x.size / x.dim(-1)
        if verify, rows > 1 {
            // A speculative verify: a multi-row float32 product takes a different kernel (and K
            // order) from the one-row matrix-vector product, so near-tie experts could swap. Each
            // row routes exactly as its one-row decode step does (oMLX `_row_matmul`). On the
            // GPU the scores and the top-k take one dispatch each: the scores over a strided row
            // batch against the weight broadcast to 3-D (``batchedScores(_:)``), so the product
            // stays one matrix-vector product per row, and the fused top-k runs one threadgroup
            // per row. The weights stay row by row: their sum over a row's experts is a
            // whole-array reduction on one row and a row reduction on several.
            if Inkling2FastPath.uses(.router), Inkling2FastPath.onGPU {
                let (scores, selection) = batchedScores(x)
                if supportsFusedRouterTopK(selection[0], k: topK) {
                    let top = fusedRouterTopK(
                        selection: selection, values: scores, k: topK, normalize: false,
                        order: .descending)
                    let weights = concatenated(
                        (0 ..< rows).map { compiledRouteWeights(top.scores[$0 ..< ($0 + 1)]) },
                        axis: 0)
                    let shape = Array(x.shape.dropLast()) + [topK]
                    return (top.indices.reshaped(shape), weights.reshaped(shape))
                }
            }
            // Each row in the rank and shape a one-row decode step routes.
            let one = Array(repeating: 1, count: x.ndim - 1) + [x.dim(-1)]
            let flat = x.reshaped(rows, x.dim(-1))
            let routed = (0 ..< rows).map { route(flat[$0].reshaped(one)) }
            let shape = Array(x.shape.dropLast())
            return (
                concatenated(routed.map(\.indices), axis: 0).reshaped(shape + [topK]),
                concatenated(routed.map(\.weights), axis: 0).reshaped(shape + [topK])
            )
        }
        if !verify, x.ndim == 3, x.dim(0) > 1, x.dim(1) == 1 {
            // A continuous batch of one-token rows (#2505): each row routes as it does alone. The
            // float32 score product of several rows runs a matrix-matrix kernel whose reduction
            // order differs from one row's matrix-vector kernel, and a low-bit score change can
            // swap a chosen expert, so batched rows would leave their serial tokens.
            let rows = (0 ..< x.dim(0)).map { route(x[$0 ..< ($0 + 1)]) }
            return (
                concatenated(rows.map(\.indices), axis: 0), concatenated(rows.map(\.weights), axis: 0)
            )
        }
        if Inkling2FastPath.uses(.router), Inkling2FastPath.onGPU, x.size == x.dim(-1) {
            // Single-row decode: the top-k and the gather in one dispatch. The shared kernel's
            // descending order is `argPartition(-selection, kth: K - 1)[..<K]`'s (stable, ties
            // in expert order), so indices and weights are bit-identical. Ported from Ollama's
            // Inkling 2 route top-k (Ollama pull request 19843, `mlx/route_topk.go`; MIT
            // licence, Copyright (c) Ollama), on the fork's shared router kernel.
            let (scores, selection) = inkling2CompiledRouteScores(x, routerWeight, routerBias)
            if supportsFusedRouterTopK(selection, k: topK) {
                let top = fusedRouterTopK(
                    selection: selection, values: scores, k: topK, normalize: false,
                    order: .descending)
                return (top.indices, compiledRouteWeights(top.scores))
            }
        }
        if Inkling2FastPath.enabled {
            let (indices, weights) = compiledRoute(x, routerWeight, routerBias)
            return (indices, weights)
        }
        let scores = sigmoid(
            matmul(x.asType(.float32), routerWeight.asType(.float32).transposed()))
        let indices = argPartition(-(scores + routerBias), kth: topK - 1, axis: -1)[
            .ellipsis, ..<topK]
        let chosen = takeAlong(scores, indices, axis: -1)
        let weights = chosen / (chosen.sum(axis: -1, keepDims: true) + Float(1e-20)) * routeScale
        return (indices, weights)
    }

    /// The router scores and selection (`[rows, 1, experts]`) of every row of `x`, each as its
    /// one-row decode step computes them, in one product. The rows are a `[rows, 1, K]` view
    /// `2K` apart and the weight is broadcast to `[rows, K, experts]`: against a 2-D weight the
    /// op folds a batch into one `rows`-row product (another kernel and K order), and a
    /// contiguous batch is folded at evaluation; this pair keeps one matrix-vector product per
    /// row. Then the compiled sigmoid and bias, elementwise like the one-row step's.
    func batchedScores(_ x: MLXArray) -> (scores: MLXArray, selection: MLXArray) {
        let k = x.dim(-1)
        let rows = x.size / k
        let flat = x.asType(.float32).reshaped(rows, 1, k)
        let view = asStrided(
            concatenated([flat, flat], axis: 1), [rows, 1, k], strides: [2 * k, k, 1])
        let weight = broadcast(
            routerWeight.asType(.float32).transposed().expandedDimensions(axis: 0),
            to: [rows, k, routerWeight.dim(0)])
        return inkling2CompiledBatchedRouteScores(view, weight, routerBias)
    }

    /// - Parameter verify: a speculative verify: each row routes as its one-row decode step does.
    func callAsFunction(_ x: MLXArray, verify: Bool = false) -> MLXArray {
        let (indices, weights) = Inkling2PhaseProfiler.measure(
            .router, outputs: { (r: (indices: MLXArray, weights: MLXArray)) in [r.indices, r.weights] }
        ) { route(x, verify: verify) }
        return Inkling2PhaseProfiler.measure(.experts) {
            let out = experts(x, indices, verify: verify)
            if Inkling2FastPath.enabled { return inkling2CompiledCombineRoutes(out, weights) }
            // `_combine_routes`.
            return (out.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2)
                .asType(out.dtype)
        }
    }
}

/// Relative-position attention with a sink, an output gate and short convolutions on K and V.
/// Local layers fuse every projection of `x` into `in_proj` and use static K/V taps; global
/// layers read separate Q, K and V inputs and add input-dependent taps to static ones.
final class Inkling2Attention: Module {
    let configuration: Inkling2TextConfiguration
    let isSliding: Bool
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    /// Output widths of the fused projections, in row order: local `in_proj` is
    /// (q, k, v, r, gate, sink); global `q_proj` is (q, r, gate, sink) and `k_proj` / `v_proj`
    /// are (k or v, taps).
    let querySplits: [Int]
    let keyValueSplits: [Int]
    let queryRanges: [Range<Int>]
    let keyValueRanges: [Range<Int>]
    private let queryClip: @Sendable (MLXArray, MLXArray) -> MLXArray
    private let keyClip: @Sendable (MLXArray) -> MLXArray
    private let relativeClip: @Sendable (MLXArray, MLXArray) -> MLXArray
    /// The sink's zero key/value row, filled once per shape instead of on every call.
    private let constants = Inkling2Constants()
    /// Fused tails (``Inkling2FastPath/Lever/fusedTails``): global layers' dynamic K/V
    /// convolutions and log scaling.
    private let dynamicProducts:
        @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray)

    @ModuleInfo(key: "in_proj") var inProj: Linear?
    @ModuleInfo(key: "q_proj") var queryProj: Linear?
    @ModuleInfo(key: "k_proj") var keyProj: Linear?
    @ModuleInfo(key: "v_proj") var valueProj: Linear?
    @ModuleInfo(key: "o_proj") var outputProj: Linear
    @ParameterInfo(key: "q_scale") var queryScale: MLXArray
    @ParameterInfo(key: "r_scale") var relativeScale: MLXArray
    @ParameterInfo(key: "rel_proj") var relativeProj: MLXArray
    /// Local layers: depthwise taps `[channels, kernel]`.
    @ParameterInfo(key: "k_conv") var keyConv: MLXArray?
    @ParameterInfo(key: "v_conv") var valueConv: MLXArray?
    /// Global layers: static taps `[kernel, channels]`.
    @ParameterInfo(key: "k_static") var keyStatic: MLXArray?
    @ParameterInfo(key: "v_static") var valueStatic: MLXArray?

    init(_ config: Inkling2TextConfiguration, layer: Int) {
        configuration = config
        let sliding = config.isSliding(layer)
        let heads = sliding ? config.slidingAttentionHeads : config.attentionHeads
        let kvHeads = sliding ? config.slidingKVHeads : config.kvHeads
        let headDim = sliding ? config.slidingHeadDim : config.headDim
        isSliding = sliding
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
        let h = config.hiddenSize
        let kernel = config.convolutionKernelSize
        let q = heads * headDim
        let kv = kvHeads * headDim
        let r = heads * config.relativeDim
        let querySplits = sliding ? [q, kv, kv, r, q, heads] : [q, r, q, heads]
        let keyValueSplits = sliding ? [] : [kv, kvHeads * kernel]
        self.querySplits = querySplits
        self.keyValueSplits = keyValueSplits
        queryRanges = inkling2Ranges(querySplits)
        keyValueRanges = inkling2Ranges(keyValueSplits)
        queryClip = inkling2CompiledScaledL2Clip(threshold: config.qkClipThreshold)
        keyClip = inkling2CompiledL2Clip(threshold: config.qkClipThreshold)
        relativeClip = inkling2CompiledScaledL2Clip(threshold: config.relativeClipThreshold)
        dynamicProducts = inkling2CompiledDynamicProducts(heads: kvHeads)
        if sliding {
            _inProj.wrappedValue = Linear(h, querySplits.reduce(0, +), bias: false)
            _keyConv.wrappedValue = MLXArray.zeros([kv, kernel], dtype: .bfloat16)
            _valueConv.wrappedValue = MLXArray.zeros([kv, kernel], dtype: .bfloat16)
        } else {
            _queryProj.wrappedValue = Linear(h, querySplits.reduce(0, +), bias: false)
            _keyProj.wrappedValue = Linear(h, keyValueSplits.reduce(0, +), bias: false)
            _valueProj.wrappedValue = Linear(h, keyValueSplits.reduce(0, +), bias: false)
            _keyStatic.wrappedValue = MLXArray.zeros([kernel, kv], dtype: .bfloat16)
            _valueStatic.wrappedValue = MLXArray.zeros([kernel, kv], dtype: .bfloat16)
        }
        _outputProj.wrappedValue = Linear(q, h, bias: false)
        _queryScale.wrappedValue = MLXArray.ones([heads, headDim], dtype: .bfloat16)
        _relativeScale.wrappedValue = MLXArray.ones([heads, config.relativeDim], dtype: .bfloat16)
        let extent = sliding ? config.slidingWindow : config.relativeExtent
        _relativeProj.wrappedValue = MLXArray.zeros([config.relativeDim, extent], dtype: .bfloat16)
        super.init()
    }

    /// Fast-path lever ``Inkling2FastPath/Lever/attentionInputs``: the query and relative-query
    /// clips (with the global layers' log scaling), the key clip and the value norm in one
    /// kernel (``ClippedAttentionInputKernels``, ported from Ollama pull request 19843), from
    /// the projections `[B, L, heads * D]`, `[B, L, heads * dRel]` and the convolved keys and
    /// values `[B, L, kvHeads * D]`. Returns queries `[B, heads, L, D]`, keys and values
    /// `[B, kvHeads, L, D]` and relative queries `[B, L, heads, dRel]`; nil where the lever is
    /// off or the kernel does not apply.
    private func fusedInputs(
        query: MLXArray, relative: MLXArray, keys: MLXArray, values: MLXArray, offsets: [Int]
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, r: MLXArray)? {
        guard Inkling2FastPath.uses(.attentionInputs) else { return nil }
        let c = configuration
        var tau: MLXArray?
        if !isSliding, let floor = c.logScalingFloor {
            // tau = 1 + alpha log(max(position / floor, 1)) op by op, positions counted from 1
            // as float32 straight from the host (exact below 2^24, as the cast is). Rows at
            // their own offsets (a batched cache) give `[B * L]`, row-major.
            let length = query.dim(1)
            let positions = MLXArray(
                offsets.flatMap { offset in (0 ..< length).map { Float(offset + 1 + $0) } })
            tau = Float(1) + c.logScalingAlpha * log(maximum(positions / Float(floor), Float(1)))
        }
        return ClippedAttentionInputKernels.prepare(
            q: query, r: relative, k: keys, v: values, queryScale: queryScale,
            relativeScale: relativeScale, temperature: tau, heads: heads, kvHeads: kvHeads,
            headDim: headDim, relativeDim: c.relativeDim, queryClip: c.qkClipThreshold,
            relativeClip: c.relativeClipThreshold, valueNormEps: c.useValueNorm ? c.rmsNormEps : nil)
    }

    /// Single-row decode on the GPU reads the ring as stored and takes the sink as the attention
    /// kernel's sink logit (``Inkling2FastPath/Lever/sinkRing``).
    private func usesSinkRing(batch: Int, length: Int) -> Bool {
        batch == 1 && length == 1 && Inkling2FastPath.uses(.sinkRing) && Inkling2FastPath.onGPU
    }

    /// Attention over keys already in the cache: the banded relative mask, the sink and SDPA,
    /// `[B, L, heads * D]`. `keys` hold every key of the query rows, the ring as stored from
    /// column `ringRotation` (zero when chronological).
    private func attend(
        queries: MLXArray, relative: MLXArray, sinkLogits: MLXArray, keys inKeys: MLXArray,
        values inValues: MLXArray, ringRotation: Int, dtype: DType
    ) -> MLXArray {
        let c = configuration
        let (batch, length) = (queries.dim(0), queries.dim(2))
        var keys = inKeys
        var values = inValues
        // Single-row decode on the GPU: the ring as stored and the sink as the kernel's sink
        // logit. Ported from Ollama's Inkling 2 relative attention and ordered window cache
        // (Ollama pull request 19843; MIT licence, Copyright (c) Ollama).
        let sinkRing = usesSinkRing(batch: batch, length: length)
        var rotation = 0
        if ringRotation > 0 {
            if sinkRing {
                rotation = ringRotation
            } else {
                // The chronological view the plain path reads.
                keys = concatenated(
                    [keys[0..., 0..., ringRotation..., 0...], keys[0..., 0..., ..<ringRotation, 0...]],
                    axis: 2)
                values = concatenated(
                    [values[0..., 0..., ringRotation..., 0...], values[0..., 0..., ..<ringRotation, 0...]],
                    axis: 2)
            }
        }
        let size = keys.dim(2)
        let sliding = isSliding ? c.slidingWindow : 0
        let extent = isSliding ? c.slidingWindow : c.relativeExtent
        var mask: MLXArray
        if rotation > 0 {
            mask = RingBandMaskKernels.mask(
                relative, relativeProj.asType(dtype), keys: keys, rotation: rotation,
                sliding: sliding, extent: extent)
        } else {
            mask =
                inkling2KernelBandedMask(
                    relative, relativeProj.asType(dtype), keys: keys, sliding: sliding,
                    extent: extent)
                ?? inkling2BandedMask(
                    relative, relativeProj.asType(dtype), queryOffset: size - length, keys: size,
                    sliding: sliding, extent: extent)
        }
        var sinks: MLXArray? = nil
        if sinkRing {
            // One query row: its per-head sink logit is the kernel's per-head sink, unscaled
            // like a mask logit, with no value.
            sinks = sinkLogits.reshaped(heads).asType(queries.dtype)
        } else {
            mask = concatenated(
                [mask, sinkLogits.transposed(0, 2, 1).expandedDimensions(axis: -1)], axis: -1)
            let row = [batch, kvHeads, 1, headDim]
            keys = concatenated([keys, constants.zeros(row, keys.dtype)], axis: 2)
            values = concatenated([values, constants.zeros(row, values.dtype)], axis: 2)
        }
        let out = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values,
            scale: inkling2InverseSquareRoot(headDim), mask: .array(mask), sinks: sinks)
        return out.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
    }

    /// The reference `Attention.__call__(x, key_input, value_input, cache)`: queries, relative
    /// queries, the gate and the sink read `query`; keys read `key` and values `value`.
    ///
    /// - Parameter cache: this visit's `(attention cache, ArraysCache(4))`; conv slots 0 and 1.
    func callAsFunction(
        query x: MLXArray, key keyInput: MLXArray, value valueInput: MLXArray, cache: CacheList?
    ) -> MLXArray {
        let c = configuration
        let (batch, length) = (x.dim(0), x.dim(1))
        let dtype = x.dtype
        let attentionCache = cache?[0]
        let conv = cache?[1] as? ArraysCache
        // A batched cache whose rows sit at their own offsets: every row takes its own
        // positions here and attends alone below, over the keys its one-row cache would hold.
        let rowCache = attentionCache as? KVCacheRowAttentionProtocol
        let offsets: [Int] = {
            if let rowCache {
                let rows = rowCache.rowOffsets
                precondition(rows.count == batch, "Inkling 2: one offset per batched row")
                // Rows at one offset take the one-row positions exactly.
                return Set(rows).count == 1 ? [rows[0]] : rows
            }
            return [attentionCache?.offset ?? 0]
        }()
        // Row parts of `in_proj` (local) or `q_proj` (global) that read the query input.
        let (q, r, g, s) = isSliding ? (0, 3, 4, 5) : (0, 1, 2, 3)
        let verify = batch == 1 && Inkling2VerifyRows.isVerify(length, cache: cache)
        let spans = Inkling2ProjectionSpans(rows: batch * length, oneToken: length == 1, verify: verify)
        if let inProj {
            if keyInput === x && valueInput === x {
                spans.add(inProj, 0 ..< inProj.weight.dim(0), x)
            } else {
                // Relative query, gate and sink rows are adjacent; the query rows come first.
                spans.add(inProj, queryRanges[q], x)
                spans.add(inProj, queryRanges[r].lowerBound ..< queryRanges[s].upperBound, x)
            }
        } else if let queryProj, let keyProj, let valueProj {
            spans.add(queryProj, 0 ..< queryProj.weight.dim(0), x)
            spans.add(keyProj, 0 ..< keyProj.weight.dim(0), keyInput)
            spans.add(valueProj, 0 ..< valueProj.weight.dim(0), valueInput)
        }

        var keys: MLXArray
        var values: MLXArray
        let projection: Linear
        if let inProj, let keyConv, let valueConv {
            projection = inProj
            let k = spans.project(inProj, queryRanges[1], keyInput)
            let v = spans.project(inProj, queryRanges[2], valueInput)
            keys = Inkling2PhaseProfiler.measure(.shortConvolutions, inputs: [k]) {
                inkling2ShortConvolution(k, taps: keyConv, state: conv, slot: 0)
            }
            values = Inkling2PhaseProfiler.measure(.shortConvolutions, inputs: [v]) {
                inkling2ShortConvolution(v, taps: valueConv, state: conv, slot: 1)
            }
        } else if let queryProj, let keyProj, let valueProj, let keyStatic, let valueStatic {
            projection = queryProj
            let k = spans.project(keyProj, keyValueRanges[0], keyInput)
            let kTaps = spans.project(keyProj, keyValueRanges[1], keyInput)
            let v = spans.project(valueProj, keyValueRanges[0], valueInput)
            let vTaps = spans.project(valueProj, keyValueRanges[1], valueInput)
            keys = Inkling2PhaseProfiler.measure(.shortConvolutions, inputs: [k, kTaps]) {
                inkling2DynamicShortConvolution(
                    k, dynamicTaps: kTaps, staticTaps: keyStatic, heads: kvHeads, state: conv,
                    slot: 0, compiled: Inkling2FastPath.uses(.fusedTails) ? dynamicProducts : nil)
            }
            values = Inkling2PhaseProfiler.measure(.shortConvolutions, inputs: [v, vTaps]) {
                inkling2DynamicShortConvolution(
                    v, dynamicTaps: vTaps, staticTaps: valueStatic, heads: kvHeads, state: conv,
                    slot: 1, compiled: Inkling2FastPath.uses(.fusedTails) ? dynamicProducts : nil)
            }
        } else {
            fatalError("Inkling 2 attention has neither the local nor the global projections")
        }
        let queryPart = spans.project(projection, queryRanges[q], x)
        let relativePart = spans.project(projection, queryRanges[r], x)
        var queries: MLXArray
        var relative: MLXArray
        if let prepared = fusedInputs(
            query: queryPart, relative: relativePart, keys: keys, values: values, offsets: offsets)
        {
            // Fused clips, value norm and log scaling, already in attention's layouts.
            queries = prepared.q
            keys = prepared.k
            values = prepared.v
            relative = prepared.r
        } else {
            let fast = Inkling2FastPath.enabled
            let queryInput = queryPart.reshaped(batch, length, heads, headDim)
            queries =
                fast
                ? queryClip(queryInput, queryScale)
                : inkling2L2Clip(queryInput, threshold: c.qkClipThreshold, scale: queryScale)
            keys = keys.reshaped(batch, length, kvHeads, headDim)
            keys = fast ? keyClip(keys) : inkling2L2Clip(keys, threshold: c.qkClipThreshold)
            values = values.reshaped(batch, length, kvHeads, headDim)
            if c.useValueNorm {
                values = inkling2UnitRMSNorm(values.asType(.float32), eps: c.rmsNormEps).asType(dtype)
            }
            let relativeInput = relativePart.reshaped(batch, length, heads, c.relativeDim)
            relative =
                fast
                ? relativeClip(relativeInput, relativeScale)
                : inkling2L2Clip(
                    relativeInput, threshold: c.relativeClipThreshold, scale: relativeScale)
            if !isSliding, let floor = c.logScalingFloor {
                // tau = 1 + alpha log(max(position / floor, 1)), positions counted from 1;
                // `[L, 1, 1]`, or `[B, L, 1, 1]` for rows at their own offsets.
                let fused =
                    Inkling2FastPath.uses(.fusedTails) && queries.dtype == dtype
                    && relative.dtype == dtype
                let ordinals = offsets.flatMap { offset in (0 ..< length).map { offset + 1 + $0 } }
                // Fused: float32 positions straight from the host, exact below 2^24 as the cast is.
                let positions =
                    fused
                    ? MLXArray(ordinals.map { Float($0) })
                    : MLXArray(ordinals.map { Int32($0) }).asType(.float32)
                let tauShape = offsets.count == 1 ? [length, 1, 1] : [offsets.count, length, 1, 1]
                let tau =
                    (Float(1)
                    + c.logScalingAlpha * log(maximum(positions / Float(floor), Float(1))))
                    .reshaped(tauShape)
                if fused {
                    (queries, relative) = inkling2CompiledLogScaling(queries, relative, tau)
                } else {
                    queries = (queries.asType(.float32) * tau).asType(dtype)
                    relative = (relative.asType(.float32) * tau).asType(dtype)
                }
            }
            queries = queries.transposed(0, 2, 1, 3)
            keys = keys.transposed(0, 2, 1, 3)
            values = values.transposed(0, 2, 1, 3)
        }
        // A query-dependent sink: its own logit against a zero key and value.
        let sinkLogits = spans.project(projection, queryRanges[s], x)
        var out: MLXArray
        if let rowCache, !verify {
            out = rowCache.updateAndAttendRows(keys: keys, values: values) { row, view in
                let r = row ..< row + 1
                return attend(
                    queries: queries[r], relative: relative[r], sinkLogits: sinkLogits[r],
                    keys: view.keys, values: view.values, ringRotation: view.ringRotation,
                    dtype: dtype)
            }
        } else {
            var ringRotation = 0
            if let attentionCache {
                (keys, values) = attentionCache.update(keys: keys, values: values)
                // Relative logits index backward distance, so a ring is read in chronological
                // order. A multi-token update already returns it so; a one-token update can
                // return the ring as stored.
                if length == 1, let ring = attentionCache as? RotatingKVCache {
                    if usesSinkRing(batch: batch, length: length), let rotation = ring.ringRotation {
                        ringRotation = rotation
                    } else if let window = ring.maxSize, let view = ring.logicalView(tail: window) {
                        (keys, values) = view
                    }
                }
            }
            if verify {
                let size = keys.dim(2)
                let sliding = isSliding ? c.slidingWindow : 0
                let extent = isSliding ? c.slidingWindow : c.relativeExtent
                // A speculative verify: each row attends exactly as its one-row decode step does --
                // the keys up to and including its own position, its banded mask, and its sink as
                // the kernel's sink logit -- so its output is bit-identical to decoding it alone. One
                // multi-row call would put the sink at a key index that moves with the row count and
                // reduce over a different key split. Within the sliding window the one-row step
                // reads the same chronological keys; past it, it reads the ring as stored, which
                // this does not reproduce yet.
                let projected = relativeProj.asType(dtype)
                let group = heads / kvHeads
                let folded = Inkling2VerifyAttention.route(
                    keys: size, simds: group * length, grouped: kvHeads < heads * length)
                let foldable = (0 ..< length).allSatisfy {
                    Inkling2VerifyAttention.route(
                        keys: size - length + $0 + 1, simds: group, grouped: kvHeads < heads)
                        == folded
                }
                if foldable,
                    let mask = inkling2KernelBandedMask(
                        relative, projected, keys: keys, sliding: sliding, extent: extent)
                {
                    // The rows folded into the head axis, one dispatch: query head h's row r is head
                    // h * length + r, which still maps to key head h / group, with its own banded
                    // mask row and sink. Each (head, row) attends as its one-row step does: the
                    // vector kernel assigns key i to a fixed simdgroup or block whatever the key
                    // count, reads one sink per query head, and gives the keys past a row's
                    // position (masked by the band's causal edge) no weight; the pass and block
                    // count match by the check above (``Inkling2VerifyAttention``).
                    let rows = heads * length
                    out = MLXFast.scaledDotProductAttention(
                        queries: queries.reshaped(batch, rows, 1, headDim), keys: keys,
                        values: values, scale: inkling2InverseSquareRoot(headDim),
                        mask: .array(mask.reshaped(batch, rows, 1, size)),
                        sinks: sinkLogits.reshaped(length, heads).transposed().reshaped(rows)
                            .asType(queries.dtype)
                    ).reshaped(batch, heads, length, headDim)
                } else {
                    out = concatenated(
                        (0 ..< length).map { row -> MLXArray in
                            let count = size - length + row + 1
                            let k = keys[0..., 0..., ..<count, 0...]
                            let v = values[0..., 0..., ..<count, 0...]
                            let rel = relative[0..., row ..< (row + 1)]
                            let mask =
                                inkling2KernelBandedMask(
                                    rel, projected, keys: k, sliding: sliding, extent: extent)
                                ?? inkling2BandedMask(
                                    rel, projected, queryOffset: count - 1, keys: count,
                                    sliding: sliding, extent: extent)
                            return MLXFast.scaledDotProductAttention(
                                queries: queries[0..., 0..., row ..< (row + 1), 0...], keys: k, values: v,
                                scale: inkling2InverseSquareRoot(headDim), mask: .array(mask),
                                sinks: sinkLogits[0..., row, 0...].reshaped(heads).asType(queries.dtype))
                        }, axis: 2)
                }
                out = out.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
            } else {
                out = attend(
                    queries: queries, relative: relative, sinkLogits: sinkLogits, keys: keys,
                    values: values, ringRotation: ringRotation, dtype: dtype)
            }
        }
        let gate = spans.project(projection, queryRanges[g], x)
        if Inkling2FastPath.uses(.fusedTails), out.dtype == dtype {
            out = inkling2CompiledOutputGate(out, gate)
        } else {
            out = (out.asType(.float32) * sigmoid(gate.asType(.float32))).asType(dtype)
        }
        return outputProj(out)
    }
}

final class Inkling2DecoderLayer: Module {
    let layer: Int
    let isSliding: Bool
    let closesBlock: Bool
    let eps: Float

    @ModuleInfo(key: "attn") var attention: Inkling2Attention
    @ModuleInfo(key: "mlp") var mlp: Inkling2SparseMoE
    /// Depthwise taps `[hidden, kernel]` after attention and after the MLP.
    @ParameterInfo(key: "attn_conv") var attentionConv: MLXArray
    @ParameterInfo(key: "mlp_conv") var mlpConv: MLXArray
    /// Absent on layer 0, which reads the embeddings directly.
    @ModuleInfo(key: "attn_input") var attentionInput: Inkling2AttentionResidual?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2AttentionResidual
    @ModuleInfo(key: "attn_norm") var attentionNorm: RMSNorm?
    @ModuleInfo(key: "q_input_norm") var queryInputNorm: RMSNorm?
    @ModuleInfo(key: "k_input_norm") var keyInputNorm: RMSNorm?
    @ModuleInfo(key: "v_input_norm") var valueInputNorm: RMSNorm?
    @ModuleInfo(key: "mlp_norm") var mlpNorm: RMSNorm
    /// Core layers: message controllers for (attn, k, v, mlp). `loop_down` is
    /// `[4, 2 (input, message), H, rank]`; `loop_gain_forget` is `[4, rank, 2H]` (gain, then forget).
    @ParameterInfo(key: "loop_down") var loopDown: MLXArray?
    @ParameterInfo(key: "loop_gain_forget") var loopGainForget: MLXArray?
    @ModuleInfo(key: "loop_message") var loopMessage: Inkling2LoopMessage?
    /// Fused tails (``Inkling2FastPath/Lever/fusedTails``): the message controller.
    private let compiledBlendTerms:
        @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> (MLXArray, MLXArray)
    /// Fused residual mix (``Inkling2FastPath/Lever/residualMix``): the input norms' weights.
    private let normWeights = Inkling2StackedNormWeights()

    init(
        _ config: Inkling2TextConfiguration, layer: Int,
        gateUp: Inkling2ExpertFormat, down: Inkling2ExpertFormat
    ) {
        self.layer = layer
        let sliding = config.isSliding(layer)
        isSliding = sliding
        closesBlock = config.closesBlock(layer)
        eps = config.rmsNormEps
        compiledBlendTerms = inkling2CompiledBlendTerms(eps: config.rmsNormEps)
        let h = config.hiddenSize
        let normalizes = config.attentionResidualNormalizesValues
        _attention.wrappedValue = Inkling2Attention(config, layer: layer)
        _mlp.wrappedValue = Inkling2SparseMoE(config, gateUp: gateUp, down: down)
        _attentionConv.wrappedValue = MLXArray.zeros([h, config.convolutionKernelSize], dtype: .bfloat16)
        _mlpConv.wrappedValue = MLXArray.zeros([h, config.convolutionKernelSize], dtype: .bfloat16)
        _attentionInput.wrappedValue =
            layer == 0
            ? nil
            : Inkling2AttentionResidual(
                queries: sliding ? 1 : 3, dimensions: h, normalizesValues: normalizes)
        _mlpInput.wrappedValue = Inkling2AttentionResidual(
            queries: 1, dimensions: h, normalizesValues: normalizes)
        if sliding {
            _attentionNorm.wrappedValue = RMSNorm(dimensions: h, eps: config.rmsNormEps)
        } else {
            _queryInputNorm.wrappedValue = RMSNorm(dimensions: h, eps: config.rmsNormEps)
            _keyInputNorm.wrappedValue = RMSNorm(dimensions: h, eps: config.rmsNormEps)
            _valueInputNorm.wrappedValue = RMSNorm(dimensions: h, eps: config.rmsNormEps)
        }
        _mlpNorm.wrappedValue = RMSNorm(dimensions: h, eps: config.rmsNormEps)
        if config.isCore(layer), let rank = config.loop?.gateRank {
            _loopDown.wrappedValue = MLXArray.zeros([4, 2, h, rank], dtype: .float32)
            _loopGainForget.wrappedValue = MLXArray.zeros([4, rank, 2 * h], dtype: .float32)
            _loopMessage.wrappedValue = Inkling2LoopMessage(dimensions: h)
        }
        super.init()
    }

    /// The reference `MessageController` `m` (0 attn, 1 k, 2 v, 3 mlp): blends the previous
    /// pass's message into one float32 sublayer input.
    func blend(_ x: MLXArray, _ message: MLXArray, controller m: Int) -> MLXArray {
        guard let loopDown, let loopGainForget else {
            fatalError("Inkling 2 layer \(layer) has messages but no controllers")
        }
        let width = x.dim(-1)
        if Inkling2FastPath.uses(.fusedTails) {
            let (kept, added) = compiledBlendTerms(
                x, message, loopDown[m].reshaped(2 * width, -1), loopGainForget[m])
            return kept + added
        }
        let pair = concatenated(
            [inkling2UnitRMSNorm(x, eps: eps), inkling2UnitRMSNorm(message, eps: eps)], axis: -1)
        // `[2, H, rank]` reshaped to `[2H, rank]` is `down_weight.T`.
        let down = loopDown[m].reshaped(2 * width, -1)
        let hidden = matmul(pair.asType(down.dtype), down).asType(.float32)
        let gainForget = loopGainForget[m]
        let gain = tanh(matmul(hidden, gainForget[0..., ..<width]))
        let forget = tanh(matmul(hidden, gainForget[0..., width...]))
        return (Float(1) - forget) * x + gain * message
    }

    /// Fast-path lever ``Inkling2FastPath/Lever/residualMix`` for a visit without messages: the
    /// attention-input mix and its input norms (the local norm, or the global Q/K/V norms) in one
    /// kernel, `[B, L, 1 or 3, H]` in the hidden dtype. Nil where it does not apply (layer 0 reads
    /// the embeddings directly).
    private func fusedAttentionInputs(_ blocks: [MLXArray], _ x: MLXArray) -> MLXArray? {
        guard Inkling2FastPath.uses(.residualMix), let attentionInput else { return nil }
        let norms: [RMSNorm?] =
            isSliding ? [attentionNorm] : [queryInputNorm, keyInputNorm, valueInputNorm]
        let weights = norms.compactMap { $0?.weight }
        guard weights.count == norms.count, attentionInput.query.dim(0) == norms.count else {
            return nil
        }
        return attentionInput.fused(
            blocks, x, norm: normWeights.stacked("attn", weights), normEps: eps, dtype: x.dtype)
    }

    /// Fast-path lever ``Inkling2FastPath/Lever/controllers``: message controllers
    /// `first ..< first + count` blended in two kernels (``LowRankGateKernels``, ported from
    /// Ollama pull request 19843), `[count, B * L, H]` float32. `inputs` is `[B, L, inputCount, H]`
    /// or `[B, L, H]`. Nil where the lever is off or the kernels do not apply.
    private func fusedBlend(
        _ inputs: MLXArray, inputCount: Int, messages: MLXArray, first: Int, count: Int
    ) -> MLXArray? {
        guard Inkling2FastPath.uses(.controllers), let loopDown, let loopGainForget,
            LowRankGateKernels.supports(
                inputs: inputs, inputCount: inputCount, messages: messages, first: first,
                count: count, down: loopDown, gainForget: loopGainForget)
        else { return nil }
        return Inkling2PhaseProfiler.measure(.messages) {
            LowRankGateKernels.blend(
                inputs: inputs, inputCount: inputCount, messages: messages, first: first,
                count: count, down: loopDown, gainForget: loopGainForget, eps: eps)
        }
    }

    /// One visit of this layer (the reference `DecoderLayer.__call__`).
    ///
    /// - Parameters:
    ///   - blocks: completed residual blocks; a block-closing layer appends its input.
    ///   - cache: this visit's `(attention cache, ArraysCache(4))`.
    ///   - messages: `[B, L, 4, H]` in passes after the first through the core, else nil.
    ///   - stacks: the forward pass's block stacks (fast path), or nil.
    func callAsFunction(
        _ x: MLXArray, blocks: inout [MLXArray], cache: CacheList?, messages: MLXArray?,
        stacks: Inkling2BlockStacks? = nil
    ) -> MLXArray {
        let dtype = x.dtype
        let conv = cache?[1] as? ArraysCache
        let attended: MLXArray
        if messages == nil, let normalized = fusedAttentionInputs(blocks, x) {
            // Fused residual mix and input norms: `[B, L, 1 or 3, H]` in the hidden dtype. A local
            // layer's one input serves all three projections, as the graph's does.
            let parts =
                normalized.dim(-2) == 1
                ? Array(repeating: normalized[.ellipsis, 0, 0...], count: 3)
                : (0 ..< 3).map { normalized[.ellipsis, $0, 0...] }
            attended = Inkling2PhaseProfiler.measure(.attention) {
                attention(query: parts[0], key: parts[1], value: parts[2], cache: cache)
            }
        } else if isSliding, messages == nil, let attentionNorm {
            let mixed = Inkling2PhaseProfiler.measure(.residualMix) {
                attentionInput.map { $0(blocks, x, stacks: stacks) } ?? x.expandedDimensions(axis: -2)
            }
            let input = Inkling2PhaseProfiler.measure(.norms) {
                attentionNorm(mixed[.ellipsis, 0, 0...]).asType(dtype)
            }
            attended = Inkling2PhaseProfiler.measure(.attention) {
                attention(query: input, key: input, value: input, cache: cache)
            }
        } else {
            let mixed = Inkling2PhaseProfiler.measure(.residualMix) {
                attentionInput.map { $0(blocks, x, stacks: stacks) } ?? x.expandedDimensions(axis: -2)
            }
            let count = mixed.dim(-2)
            var parts = (0 ..< 3).map { mixed[.ellipsis, Swift.min($0, count - 1), 0...] }
            if let messages {
                if let blended = fusedBlend(mixed, inputCount: count, messages: messages, first: 0, count: 3) {
                    let shape = parts[0].shape
                    parts = (0 ..< 3).map { blended[$0].reshaped(shape) }
                } else {
                    parts = parts.enumerated().map { (i, part) -> MLXArray in
                        Inkling2PhaseProfiler.measure(.messages) {
                            blend(part, messages[.ellipsis, i, 0...], controller: i)
                        }
                    }
                }
            }
            let norms: [RMSNorm?] =
                isSliding
                ? [attentionNorm, attentionNorm, attentionNorm]
                : [queryInputNorm, keyInputNorm, valueInputNorm]
            parts = zip(norms, parts).map { (norm, part) -> MLXArray in
                guard let norm else { fatalError("Inkling 2 layer \(layer) has no input norm") }
                return Inkling2PhaseProfiler.measure(.norms) { norm(part).asType(dtype) }
            }
            attended = Inkling2PhaseProfiler.measure(.attention) {
                attention(query: parts[0], key: parts[1], value: parts[2], cache: cache)
            }
        }
        let fused = Inkling2FastPath.uses(.fusedTails)
        let residual: MLXArray
        if let added = Inkling2PhaseProfiler.measure(
            .shortConvolutions, outputs: { $0.map { [$0] } ?? [] },
            {
                inkling2ShortConvolutionAdding(
                    attended, taps: attentionConv, state: conv, slot: 2,
                    residual: closesBlock ? nil : x, outputDType: .float32)
            })
        {
            // Convolution and attention residual in one dispatch.
            residual = added
            if closesBlock { blocks.append(x) }
        } else if closesBlock {
            let attentionConvolved = Inkling2PhaseProfiler.measure(.shortConvolutions) {
                inkling2ShortConvolution(attended, taps: attentionConv, state: conv, slot: 2)
            }
            residual = attentionConvolved.asType(.float32)
            blocks.append(x)
        } else {
            let attentionConvolved = Inkling2PhaseProfiler.measure(.shortConvolutions) {
                inkling2ShortConvolution(attended, taps: attentionConv, state: conv, slot: 2)
            }
            residual =
                fused
                ? inkling2CompiledResidual(attentionConvolved, x)
                : attentionConvolved.asType(.float32) + x.asType(.float32)
        }
        let normalized: MLXArray
        if messages == nil, Inkling2FastPath.uses(.residualMix),
            let fusedInput = mlpInput.fused(
                blocks, residual, norm: normWeights.stacked("mlp", [mlpNorm.weight]), normEps: eps,
                dtype: dtype)
        {
            // Fused residual mix and MLP input norm.
            normalized = fusedInput[.ellipsis, 0, 0...]
        } else {
            var hidden = Inkling2PhaseProfiler.measure(.residualMix) {
                mlpInput(blocks, residual, stacks: stacks)[.ellipsis, 0, 0...]
            }
            if let messages {
                if let blended = fusedBlend(hidden, inputCount: 1, messages: messages, first: 3, count: 1) {
                    hidden = blended[0].reshaped(hidden.shape)
                } else {
                    hidden = Inkling2PhaseProfiler.measure(.messages) {
                        blend(hidden, messages[.ellipsis, 3, 0...], controller: 3)
                    }
                }
            }
            normalized = Inkling2PhaseProfiler.measure(.norms) { mlpNorm(hidden).asType(dtype) }
        }
        let hidden = mlp(
            normalized,
            verify: x.dim(0) == 1 && Inkling2VerifyRows.isVerify(x.dim(1), cache: cache))
        let out: MLXArray
        if let added = Inkling2PhaseProfiler.measure(
            .shortConvolutions, outputs: { $0.map { [$0] } ?? [] },
            {
                inkling2ShortConvolutionAdding(
                    hidden, taps: mlpConv, state: conv, slot: 3, residual: residual,
                    outputDType: x.dtype)
            })
        {
            // Convolution and layer output in one dispatch.
            out = added
        } else {
            let convolved = Inkling2PhaseProfiler.measure(.shortConvolutions) {
                inkling2ShortConvolution(hidden, taps: mlpConv, state: conv, slot: 3)
            }
            out =
                fused
                ? inkling2CompiledLayerOutput(residual, convolved, x)
                : (residual + convolved.asType(.float32)).asType(dtype)
        }
        conv?.advance(x.dim(1))
        return out
    }
}

public final class Inkling2TextModel: Module {
    @ModuleInfo(key: "embed") var embed: Embedding
    @ModuleInfo(key: "embed_norm") var embedNorm: RMSNorm
    @ModuleInfo(key: "layers") var layers: [Inkling2DecoderLayer]
    @ModuleInfo(key: "final_input") var finalInput: Inkling2AttentionResidual
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: Inkling2TextConfiguration, expertFormats: [(Inkling2ExpertFormat, Inkling2ExpertFormat)]) {
        _embed.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _embedNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            Inkling2DecoderLayer(
                config, layer: $0, gateUp: expertFormats[$0].0, down: expertFormats[$0].1)
        }
        _finalInput.wrappedValue = Inkling2AttentionResidual(
            queries: 1, dimensions: config.hiddenSize,
            normalizesValues: config.attentionResidualNormalizesValues)
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    /// The reference `TextModel.__call__(..., skip_final_norm=True)`: the final mix before the
    /// norm, `[B, L, H]` float32.
    ///
    /// - Parameter cache: one `CacheList` per visit (48 for Mini), or nil. A flat layout of
    /// twice as many entries, each visit's attention cache followed by its convolution-tail
    /// `ArraysCache`, is the same caches unwrapped (``Inkling2Model/flatCacheLayout(_:)``), as a
    /// paged batch keeps them.
    func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, schedule: Inkling2LoopSchedule
    ) -> MLXArray {
        forward(inputs, cache: cache, schedule: schedule, capturing: []).hidden
    }

    /// ``callAsFunction(_:cache:schedule:)`` that also returns the state entering each visit in
    /// `capturing` (the DSpark draft's target taps; the loop driver records them, nothing else
    /// changes in the pass).
    func forward(
        _ inputs: MLXArray, cache: [KVCache]?, schedule: Inkling2LoopSchedule,
        capturing: Set<Int>
    ) -> (hidden: MLXArray, captures: [Int: MLXArray]) {
        let cache = cache.map { Inkling2Model.visitCaches($0, visits: schedule.count) }
        precondition(
            cache == nil || cache?.count == schedule.count,
            "Inkling 2 requires a separate cache for every layer visit")
        let x = Inkling2PhaseProfiler.measure(.embed) { embedNorm(embed(inputs)) }
        let stacks = Inkling2FastPath.uses(.blockStack) ? Inkling2BlockStacks() : nil
        let result = Inkling2LoopDriver.run(
            schedule: schedule, hidden: x, capturing: capturing,
            messageQuery: { (layer: Int) -> MLXArray in
                guard let message = layers[layer].loopMessage else {
                    fatalError("Inkling 2 core layer \(layer) has no message queries")
                }
                return message.query
            }
        ) { step, hidden, blocks, messages in
            let visitCache = cache.map { caches -> CacheList in
                guard let list = caches[step.index] as? CacheList else {
                    fatalError("Inkling 2 visit \(step.index) needs a CacheList cache")
                }
                return list
            }
            return layers[step.layer](
                hidden, blocks: &blocks, cache: visitCache, messages: messages, stacks: stacks)
        }
        let hidden = Inkling2PhaseProfiler.measure(.residualMix) {
            finalInput(result.blocks, result.hidden, stacks: stacks)[.ellipsis, 0, 0...]
        }
        return (hidden, result.captures)
    }
}

/// The text model and head.
public final class Inkling2Model: Module, LLMModel, SuppressedTokensProviding {
    public let configuration: Inkling2Configuration
    public let schedule: Inkling2LoopSchedule

    @ModuleInfo(key: "model") var model: Inkling2TextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    /// Fast path: the float32 unembedding of a plain `Linear` head, converted once.
    private let headProjection = Inkling2HeadProjectionCache()

    /// - Parameter quantization: the checkpoint's per-layer quantization map. It names the
    ///   expert format of each layer (`model.layers.N.mlp.experts.w13` / `.w2`); layers it does
    ///   not name take its default, and without a map every layer starts as NVFP4.
    ///   ``sanitize(weights:)`` sets each layer to the format the checkpoint holds.
    public init(
        _ configuration: Inkling2Configuration,
        quantization: BaseConfiguration.PerLayerQuantization? = nil
    ) {
        self.configuration = configuration
        let text = configuration.text
        schedule = Inkling2LoopSchedule(text)
        func format(_ path: String) -> Inkling2ExpertFormat {
            guard let q = quantization?.quantization(layer: path) else { return .nvfp4 }
            return Inkling2ExpertFormat(mode: q.mode, bits: q.bits, groupSize: q.groupSize)
        }
        let formats = (0 ..< text.hiddenLayers).map {
            (format("model.layers.\($0).mlp.experts.w13"), format("model.layers.\($0).mlp.experts.w2"))
        }
        _model.wrappedValue = Inkling2TextModel(text, expertFormats: formats)
        _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        super.init()
    }

    public var vocabularySize: Int { configuration.text.unpaddedVocabularySize }

    /// See `SuppressedTokensProviding` in MLXLMCommon; ``verifyLogits(fromNormalized:)`` ranks
    /// a verify row's logits without these ids, as the iterator's suppressor does.
    public var suppressedTokenIds: Set<Int> = []

    /// One entry per layer visit (48 for Mini), not per layer.
    public var kvHeads: [Int] {
        schedule.visits.map { $0.isSliding ? configuration.text.slidingKVHeads : configuration.text.kvHeads }
    }

    public var loraLayers: [Module] { model.layers }

    /// Logits `[B, L, unpadded vocabulary]` for token ids `[B, L]`.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let hidden = model(inputs, cache: cache, schedule: schedule)
        return Inkling2PhaseProfiler.measure(.head) { logits(fromNormalized: model.norm(hidden)) }
    }

    /// The forward the MTP iterator calls. With ``mtpEmitFlagKey`` set it also writes the DSpark
    /// draft's target taps to ``mtpLastHiddenStatesKey``: for each id of
    /// ``mtpTargetLayerIdsKey``, in that order, the state entering that layer visit, or for the
    /// id equal to the visit count the final-norm output (oMLX `omlx/patches/inkling2/model.py`
    /// `TextModel.__call__(capture=)`, Apache-2.0). `[B, L, taps * H]` in the embedding dtype,
    /// bf16, the dtype oMLX's drafter keeps its context in. The logits are those of the plain forward.
    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let emit = state?[mtpEmitFlagKey] ?? false
        let ids = emit ? (state?[mtpTargetLayerIdsKey] ?? []) : []
        precondition(
            Set(ids).count == ids.count && ids.allSatisfy { (0 ... schedule.count).contains($0) },
            "Inkling 2 draft taps must be distinct visit indices in 0...\(schedule.count)")
        let verify =
            input.tokens.ndim == 2 && input.tokens.dim(0) == 1
            && Inkling2VerifyRows.isVerify(input.tokens.dim(1), cache: cache?.first as? CacheList)
        let output = model.forward(
            input.tokens, cache: cache, schedule: schedule,
            capturing: Set(ids.filter { $0 < schedule.count }))
        let normalized = model.norm(output.hidden)
        // A continuous batch of one-token rows (#2505) takes the verify head too: its multi-row
        // head product can leave a near-tie row's greedy token, as a verify's can.
        let batchedDecode =
            input.tokens.ndim == 2 && input.tokens.dim(0) > 1 && input.tokens.dim(1) == 1
            && Inkling2FastPath.onGPU
        let head = Inkling2PhaseProfiler.measure(.head) {
            verify || batchedDecode
                ? self.verifyLogits(fromNormalized: normalized)
                : self.logits(fromNormalized: normalized)
        }
        guard emit else { return LMOutput(logits: head) }

        var out = state ?? LMOutput.State()
        out[mtpLastHiddenStatesKey] = Self.draftTaps(
            ids, output, normalized: normalized, visits: schedule.count)
        // The draft reads target features, not target K/V.
        out[mtpSharedKVStatesKey] = [:]
        out[mtpSharedKVOffsetsKey] = [:]
        out[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: head, state: out)
    }

    /// The smallest gap between a verify row's two largest unsuppressed logits that lets the
    /// row keep the multi-row head product. That product takes the matrix kernel, whose sums can
    /// differ from the one-row (matrix-vector) product in the last bits; a greedy verify reads
    /// only each row's argmax, which such differences cannot move while the two largest logits
    /// are further apart than twice the difference. Float32 rounding over the 2304-term product
    /// of a normalised state is far below this, and the softcap only shrinks it.
    static let verifyHeadMargin: Float = 0.05

    /// The head of a speculative verify (``Inkling2VerifyRows``) or of a continuous batch of
    /// one-token rows: one multi-row product, with every row whose two largest unsuppressed
    /// logits are closer than ``verifyHeadMargin`` recomputed by the one-row product, so each
    /// row's greedy token is the one a one-row decode step picks. Reads the gaps back from the
    /// GPU once per forward. Rows are the `[B, L]` positions in order.
    func verifyLogits(fromNormalized normalized: MLXArray) -> MLXArray {
        let logits = logits(fromNormalized: normalized)
        var ranked = logits
        let vocabulary = logits.dim(-1)
        let suppressed = suppressedTokenIds.filter { (0 ..< vocabulary).contains($0) }
        if !suppressed.isEmpty {
            var mask = [Bool](repeating: false, count: vocabulary)
            for id in suppressed { mask[id] = true }
            ranked = which(MLXArray(mask), MLXArray(-Float.infinity), ranked)
        }
        let best = top(ranked, k: 2, axis: -1)
        let gaps = abs(best[.ellipsis, 0] - best[.ellipsis, 1]).reshaped(-1).asArray(Float.self)
        // A NaN gap fails the comparison and is recomputed too.
        let close = gaps.indices.filter { !(gaps[$0] >= Self.verifyHeadMargin) }
        guard !close.isEmpty else { return logits }
        let (batch, length) = (normalized.dim(0), normalized.dim(1))
        return concatenated(
            (0 ..< batch).map { b -> MLXArray in
                let rows = (0 ..< length).map { l -> MLXArray in
                    let (bs, ls) = (b ..< (b + 1), l ..< (l + 1))
                    return close.contains(b * length + l)
                        ? self.logits(fromNormalized: normalized[bs, ls])
                        : logits[bs, ls]
                }
                return length == 1 ? rows[0] : concatenated(rows, axis: 1)
            }, axis: 0)
    }

    /// The reference `_logits_from_norm`: the normalised state rounded to the embedding dtype,
    /// a float32 head product, the final softcap, and the padding vocabulary dropped.
    func logits(fromNormalized normalized: MLXArray) -> MLXArray {
        let h = normalized.asType(model.embedNorm.weight.dtype).asType(.float32)
        var logits: MLXArray
        if Inkling2FastPath.enabled, Inkling2FastPath.onGPU, type(of: lmHead) == Linear.self,
            lmHead.bias == nil, h.ndim == 3, h.dim(0) * h.dim(1) <= 15
        {
            // mlx-vlm `_head_projection_cache`: the same float32 values, read without converting
            // the bf16 matrix again on every decode step.
            logits = matmul(h, headProjection.projection(of: lmHead.weight).transposed())
        } else {
            logits = lmHead(h)
        }
        let cap = configuration.text.finalLogitSoftcap
        if cap != 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits[.ellipsis, ..<configuration.text.unpaddedVocabularySize]
    }

    /// One `(attention cache, ArraysCache(4))` per layer visit: nothing is shared between
    /// passes through the core, only weights. Local visits keep the architecture's ring (window
    /// 1024 for Mini); global visits keep every key.
    public func newCache(parameters: GenerateParameters? = nil) throws -> [KVCache] {
        let window = configuration.text.slidingWindow
        return schedule.visits.map { visit in
            let attention: KVCache =
                visit.isSliding ? RotatingKVCache(maxSize: window, keep: 0) : KVCacheSimple()
            return CacheList(attention, ConvolutionTailCache(size: 4))
        }
    }

    /// Each visit's `CacheList` unwrapped into its attention cache and its convolution-tail
    /// `ArraysCache`, in visit order: the layout a paged batch keeps, where attention pages and
    /// the tails are per-row recurrent state. The model reads either layout.
    public static func flatCacheLayout(_ caches: [KVCache]) -> [KVCache] {
        caches.flatMap { cache -> [KVCache] in
            guard let list = cache as? CacheList else { return [cache] }
            var children: [KVCache] = []
            list.mapChildren { children.append($0); return $0 }
            return children
        }
    }

    /// `caches` as one `CacheList` per visit: unchanged when they already are, else a flat
    /// layout of `2 * visits` entries paired (attention, tail).
    static func visitCaches(_ caches: [KVCache], visits: Int) -> [KVCache] {
        guard caches.count == 2 * visits, !(caches.first is CacheList) else { return caches }
        return (0 ..< visits).map { CacheList(caches[2 * $0], caches[2 * $0 + 1]) }
    }

    /// Fills the cache through the decoder only, so the 201K-wide head runs for the last token
    /// alone. The default chunk is the reference's 2048; the chunk size changes greedy output,
    /// so parity runs fix it on both sides.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        let y = input.text
        guard y.tokens.size > 0 else {
            return .tokens(y)
        }
        if state?[mtpEmitFlagKey] ?? false {
            return try prepareEmittingTaps(y, cache: cache, state: state!, prefill: prefill)
        }
        let processed = try prefill.forEachChunk(
            total: y.tokens.size,
            defaultStepSize: Self.defaultPrefillChunkSize
        ) { range in
            _ = model(y[.newAxis, range].tokens, cache: cache, schedule: schedule)
            asyncEval(cache)
        }
        return .tokens(y[processed...])
    }

    private static let defaultPrefillChunkSize = 2048

    /// The prompt prefill of a speculative stream: the DSpark draft needs the taps of every
    /// prompt position, which the default path never materialises.
    ///
    /// The cache sees exactly what ordinary decode gives it: the prompt but its last token in the
    /// caller's chunks (default ``defaultPrefillChunkSize``; the chunk size changes greedy output,
    /// so the model is an ``MTPChunkedPromptHiddenModel`` and the iterator keeps them), then the
    /// last token as a
    /// one-row forward whose logits are returned. Only that row goes through the head, so the
    /// prompt costs no `[L, vocabulary]` logits.
    private func prepareEmittingTaps(
        _ y: LMInput.Text, cache: [KVCache], state: LMOutput.State, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let ids = state[mtpTargetLayerIdsKey] ?? []
        precondition(
            Set(ids).count == ids.count && ids.allSatisfy { (0 ... schedule.count).contains($0) },
            "Inkling 2 draft taps must be distinct visit indices in 0...\(schedule.count)")
        var chunks = [MLXArray]()
        // The caller's own step size and chunking, exactly as ordinary `prepare` runs them: the
        // iterator keeps them for an ``MTPChunkedPromptHiddenModel``.
        let processed = try prefill.forEachChunk(
            total: y.tokens.size, defaultStepSize: Self.defaultPrefillChunkSize
        ) { range in
            let output = model.forward(
                y[.newAxis, range].tokens, cache: cache, schedule: schedule,
                capturing: Set(ids.filter { $0 < schedule.count }))
            chunks.append(Self.draftTaps(ids, output, normalized: model.norm(output.hidden), visits: schedule.count))
            asyncEval(cache)
            asyncEval(chunks.last!)
        }
        let last = callAsFunction(y[processed...][text: .newAxis], cache: cache, state: state)
        guard let lastTaps = last.state?[mtpLastHiddenStatesKey] else {
            preconditionFailure("Inkling 2 emitted no draft taps")
        }
        var out = last.state ?? state
        out[mtpLastHiddenStatesKey] = concatenated(chunks + [lastTaps], axis: 1)
        // The iterator's `.logits` branch reports nothing, so report completion here.
        prefill.progress?(y.tokens.size, y.tokens.size)
        return .logits(LMOutput(logits: last.logits, state: out))
    }

    /// The taps of `ids` from one forward, `[B, L, taps * H]` bf16 (the dtype oMLX keeps its
    /// draft context in): the state entering each visit, or the final-norm output for the id
    /// equal to `visits`.
    static func draftTaps(
        _ ids: [Int], _ output: (hidden: MLXArray, captures: [Int: MLXArray]),
        normalized: MLXArray, visits: Int
    ) -> MLXArray {
        let taps = ids.map { id -> MLXArray in
            if id == visits { return normalized.asType(.bfloat16) }
            guard let tap = output.captures[id] else {
                preconditionFailure("Inkling 2 visit \(id) was not captured")
            }
            return tap.asType(.bfloat16)
        }
        return taps.isEmpty ? normalized.asType(.bfloat16) : concatenated(taps, axis: -1)
    }

    /// Text weights in the oQ layout. A source checkpoint is converted; vision and draft tensors
    /// are dropped. A checkpoint the converter rejects is returned unchanged, so the loader's
    /// key check reports it.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        guard let converted = try? Inkling2WeightLayout.convert(weights, configuration: configuration.text)
        else { return weights }
        // A layer whose tensors contradict the declared formats leaves the checkpoint unconverted,
        // so the loader's key check reports it.
        do { try setExpertFormats(from: converted) } catch { return weights }
        return converted
    }

    /// The expert formats the source checkpoint's `hf_quant_config.json` declares, by layer.
    private(set) var declaredExpertFormats = [Int: Inkling2QuantizationMetadata.LayerFormats]()

    /// Reads `hf_quant_config.json` from `directory` when it is there (the source checkpoint) and
    /// sets each layer it names to the declared expert formats, as mlx-vlm's
    /// `quantization_from_metadata` does. ``sanitize(weights:)`` then refuses tensors that hold
    /// another format. Without the file the formats come from the tensors alone.
    public func applyQuantizationMetadata(directory: URL) throws {
        let url = directory.appendingPathComponent("hf_quant_config.json")
        guard FileManager.default.fileExists(atPath: url.path),
            let formats = try Inkling2QuantizationMetadata.expertFormats(
                from: Data(contentsOf: url), layers: configuration.text.hiddenLayers)
        else { return }
        declaredExpertFormats = formats
        try rebuildExperts(formats)
    }

    /// Rebuilds each layer's experts whose checkpoint storage differs from the module's.
    func setExpertFormats(from weights: [String: MLXArray]) throws {
        let text = configuration.text
        var detected = [Int: Inkling2QuantizationMetadata.LayerFormats]()
        for index in model.layers.indices {
            let prefix = "model.layers.\(index).mlp.experts"
            guard
                let gateUp = try Inkling2ExpertFormat.detect(
                    prefix: "\(prefix).w13", in: weights, inputDims: text.hiddenSize),
                let down = try Inkling2ExpertFormat.detect(
                    prefix: "\(prefix).w2", in: weights, inputDims: text.intermediateSize)
            else { continue }
            if let declared = declaredExpertFormats[index],
                declared.gateUp != gateUp || declared.down != down
            {
                throw Inkling2ConfigurationError(
                    message: "layer \(index): hf_quant_config.json declares other expert formats than its tensors hold")
            }
            detected[index] = Inkling2QuantizationMetadata.LayerFormats(gateUp: gateUp, down: down)
        }
        try rebuildExperts(detected)
    }

    private func rebuildExperts(_ formats: [Int: Inkling2QuantizationMetadata.LayerFormats]) throws {
        let text = configuration.text
        for (index, wanted) in formats {
            let layer = model.layers[index]
            let experts = layer.mlp.experts
            if experts.gateUp.format != wanted.gateUp || experts.down.format != wanted.down {
                try layer.mlp.update(
                    modules: ModuleChildren(values: [
                        "experts": .value(
                            Inkling2Experts(text, gateUp: wanted.gateUp, down: wanted.down))
                    ]), verify: [])
            }
        }
    }

    /// The expert format each layer currently holds: (w13, w2).
    public var expertFormats: [(gateUp: Inkling2ExpertFormat, down: Inkling2ExpertFormat)] {
        model.layers.map { ($0.mlp.experts.gateUp.format, $0.mlp.experts.down.format) }
    }
}

// MARK: - Checkpoint layouts

/// Maps the source checkpoint (thinkingmachines/Inkling-2-Mini, `model.llm.*`) onto the oQ
/// layout, as oMLX's `oq_layout.sanitizer` and `loader.sanitize_weights` do. The oQ layout
/// (mlx-community/Inkling-2-Mini-oQ4e-mtp) passes through. Only key renames, row
/// concatenations, reshapes, transposes, dtype views and the NVFP4 tensor scale (mlx-vlm's
/// `weight_scale_2` expression for each layout) run.
public enum Inkling2WeightLayout {
    /// ModelOpt stores the NVFP4 tensor scale as amax / (E4M3 max x E2M1 max); the oQ layout keeps
    /// amax rescaled to this denominator.
    static let nvfp4Denominator: Float = 448.0 * 6.0
    static let sourcePrefix = "model.llm."

    public enum Kind: Equatable, Sendable {
        case oq
        case source
    }

    public static func kind(of keys: some Sequence<String>) throws -> Kind {
        var oq = false
        var source = false
        for key in keys {
            if key.hasPrefix(sourcePrefix) { source = true }
            if key.hasPrefix("model.layers.") || key == "lm_head.weight" { oq = true }
            if key.hasPrefix("model.language_model.") || key.hasPrefix("language_model.") {
                throw Inkling2ConfigurationError(
                    message: "the mlx-lm #2086 layout (\(key)) is not supported; use the source or oQ layout")
            }
        }
        switch (oq, source) {
        case (true, false): return .oq
        case (false, true): return .source
        case (true, true): throw Inkling2ConfigurationError(message: "checkpoint mixes source and oQ keys")
        case (false, false): throw Inkling2ConfigurationError(message: "no Inkling 2 text weights")
        }
    }

    /// Vision and draft tensors, which the text model does not load.
    static func isDropped(_ key: String) -> Bool {
        key.hasPrefix("vision_tower.") || key.hasPrefix("model.visual.")
            || key.hasPrefix("model.mtp.") || key.hasPrefix("mtp.")
    }

    public static func convert(_ weights: [String: MLXArray], configuration: Inkling2TextConfiguration)
        throws -> [String: MLXArray]
    {
        let kept = weights.filter { !isDropped($0.key) }
        switch try kind(of: kept.keys) {
        case .oq: return convertOQ(kept)
        case .source: return try convertSource(kept, configuration: configuration)
        }
    }

    /// The oQ layout as loaded: each NVFP4 `global_scale` (amax rescaled to 2688) becomes the
    /// tensor scale the product is multiplied by, `global_scale / 2688` in float32, the value an
    /// mlx-vlm reading of the oQ bytes uses as `weight_scale_2`.
    static func convertOQ(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = [String: MLXArray]()
        for (key, value) in weights {
            if key.hasSuffix(".global_scale") {
                let prefix = String(key.dropLast(".global_scale".count))
                out[prefix + ".weight_scale_2"] = value.asType(.float32) / nvfp4Denominator
            } else {
                out[key] = value
            }
        }
        return out
    }

    static func convertSource(_ weights: [String: MLXArray], configuration c: Inkling2TextConfiguration)
        throws -> [String: MLXArray]
    {
        let h = c.hiddenSize
        var out = [String: MLXArray]()
        var perLayer = [Int: [String: MLXArray]]()
        var crossPass = [String: MLXArray]()
        for (key, value) in weights {
            guard key.hasPrefix(sourcePrefix) else {
                throw Inkling2ConfigurationError(message: "unmapped tensor \(key)")
            }
            let name = String(key.dropFirst(sourcePrefix.count))
            switch name {
            case "embed.weight": out["model.embed.weight"] = value
            case "embed_norm.weight": out["model.embed_norm.weight"] = value
            case "norm.weight": out["model.norm.weight"] = value
            case "unembed.weight": out["lm_head.weight"] = value
            case "attn_res.output_query":
                out["model.final_input.query"] = value.reshaped(-1, h).asType(.float32)
            case "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries":
                crossPass[name] = value
            default:
                if name.hasPrefix("attn_res.attn_queries.") {
                    // attn_queries[i] belongs to layer i + 1; layer 0 has none.
                    let index = try layerIndex(name, prefix: "attn_res.attn_queries.") + 1
                    out["model.layers.\(index).attn_input.query"] = value.reshaped(-1, h).asType(.float32)
                } else if name.hasPrefix("attn_res.mlp_queries.") {
                    let index = try layerIndex(name, prefix: "attn_res.mlp_queries.")
                    out["model.layers.\(index).mlp_input.query"] = value.reshaped(-1, h).asType(.float32)
                } else if name.hasPrefix("layers.") {
                    let rest = name.dropFirst("layers.".count)
                    guard let dot = rest.firstIndex(of: "."), let index = Int(rest[..<dot]) else {
                        throw Inkling2ConfigurationError(message: "unmapped tensor \(key)")
                    }
                    perLayer[index, default: [:]][String(rest[rest.index(after: dot)...])] = value
                } else {
                    throw Inkling2ConfigurationError(message: "unmapped tensor \(key)")
                }
            }
        }
        for (index, tensors) in perLayer {
            try mapLayer(tensors, layer: index, configuration: c, into: &out)
        }
        if let loop = c.loop {
            guard let q = crossPass["middle_cycle_cross_pass_queries"],
                let kv = crossPass["middle_cycle_cross_pass_kv_queries"],
                q.dim(0) == 2 * (loop.coreEnd - loop.coreStart), kv.dim(0) == q.dim(0)
            else {
                throw Inkling2ConfigurationError(message: "missing or mis-sized cross-pass queries")
            }
            // Row 2i of each table serves core layer i's attn (or k) input, row 2i + 1 its MLP
            // (or v) input; the oQ order is attn, k, v, mlp.
            for (i, layer) in (loop.coreStart ..< loop.coreEnd).enumerated() {
                out["model.layers.\(layer).loop_message.query"] = stacked(
                    [q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]].map { $0.asType(.float32) })
            }
        } else if !crossPass.isEmpty {
            throw Inkling2ConfigurationError(message: "cross-pass queries without loop_config")
        }
        return out
    }

    private static func layerIndex(_ name: String, prefix: String) throws -> Int {
        guard let index = Int(name.dropFirst(prefix.count)) else {
            throw Inkling2ConfigurationError(message: "bad layer index in \(name)")
        }
        return index
    }

    static func mapLayer(
        _ source: [String: MLXArray], layer: Int, configuration c: Inkling2TextConfiguration,
        into out: inout [String: MLXArray]
    ) throws {
        var d = source
        func take(_ name: String) throws -> MLXArray {
            guard let value = d.removeValue(forKey: name) else {
                throw Inkling2ConfigurationError(message: "layer \(layer) has no \(name)")
            }
            return value
        }
        let pre = "model.layers.\(layer)."
        let h = c.hiddenSize
        let kernel = c.convolutionKernelSize
        if c.isSliding(layer) {
            out[pre + "attn.in_proj.weight"] = concatenated(
                try ["wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"].map {
                    try take("attn.\($0).weight")
                }, axis: 0)
            out[pre + "attn.k_conv"] = try take("attn.k_sconv.weight").reshaped(-1, kernel)
            out[pre + "attn.v_conv"] = try take("attn.v_sconv.weight").reshaped(-1, kernel)
            out[pre + "attn_norm.weight"] = try take("attn_norm.weight")
        } else {
            out[pre + "attn.q_proj.weight"] = concatenated(
                try ["wq_du", "wr_du", "gate_attn", "attn_sink_proj"].map {
                    try take("attn.\($0).weight")
                }, axis: 0)
            out[pre + "attn.k_proj.weight"] = concatenated(
                [try take("attn.wk_dv.weight"), try take("attn.k_sconv.weight_proj")], axis: 0)
            out[pre + "attn.v_proj.weight"] = concatenated(
                [try take("attn.wv_dv.weight"), try take("attn.v_sconv.weight_proj")], axis: 0)
            out[pre + "attn.k_static"] = try take("attn.k_sconv.static_w")
            out[pre + "attn.v_static"] = try take("attn.v_sconv.static_w")
            for n in ["q", "k", "v"] {
                out[pre + "\(n)_input_norm.weight"] = try take("\(n)_input_norm.weight")
            }
        }
        out[pre + "attn.o_proj.weight"] = try take("attn.wo_ud.weight")
        out[pre + "attn.q_scale"] = try take("attn.q_l2_clip.scale")
        out[pre + "attn.r_scale"] = try take("attn.rel_l2_clip.scale")
        out[pre + "attn.rel_proj"] = try take("attn.rel_logits_proj.proj")
        out[pre + "attn_conv"] = try take("attn_sconv.weight").reshaped(h, kernel)
        out[pre + "mlp_conv"] = try take("mlp_sconv.weight").reshaped(h, kernel)
        out[pre + "mlp_norm.weight"] = try take("mlp_norm.weight")
        out[pre + "mlp.router_weight"] = try take("mlp.gate.weight").asType(.float32)
        out[pre + "mlp.router_bias"] = try take("mlp.gate.bias").asType(.float32)
        for which in ["w13", "w2"] {
            let base = pre + "mlp.experts.\(which)"
            // Packed bytes (FP4 pairs or FP8 values) become uint32 words; scales keep their bytes.
            out[base + ".weight"] = try take("mlp.experts.\(which)_weight").view(dtype: .uint32)
            out[base + ".scales"] = try take("mlp.experts.\(which)_weight_scale")
            if let amax = d.removeValue(forKey: "mlp.experts.\(which)_weight_amax") {
                // mlx-vlm's `amax / outer_scale_denominator`, both float32 in the checkpoint.
                // Going through the oQ `global_scale` (x 2688, then / 2688) can be one ulp off.
                let denominator = try take("mlp.experts.\(which)_weight_outer_scale_denominator")
                out[base + ".weight_scale_2"] = amax.asType(.float32) / denominator.asType(.float32)
            }
        }
        if c.isCore(layer) {
            var downs = [MLXArray]()
            var gates = [MLXArray]()
            for m in ["attn", "k", "v", "mlp"] {
                // The reference multiplies in the stored dtype (`pair.astype(down_weight.dtype)`),
                // so the down projection keeps it; gain and forget multiply a float32 input,
                // which promotes them exactly.
                let down = try take("controllers.\(m).down_weight")
                let rank = down.dim(0)
                downs.append(down.reshaped(rank, 2, -1).transposed(1, 2, 0))
                let gain = try take("controllers.\(m).gain_weight").asType(.float32)
                let forget = try take("controllers.\(m).forget_weight").asType(.float32)
                gates.append(concatenated([gain.transposed(), forget.transposed()], axis: 1))
            }
            out[pre + "loop_down"] = stacked(downs)
            out[pre + "loop_gain_forget"] = stacked(gates)
        }
        guard d.isEmpty else {
            throw Inkling2ConfigurationError(
                message: "unmapped tensors in layer \(layer): \(d.keys.sorted())")
        }
    }
}

/// The emit prefill collects draft taps chunk by chunk under the caller's prefill parameters.
extension Inkling2Model: MTPChunkedPromptHiddenModel {}

/// Verify rows reproduce one-row decode only while no sliding layer's ring has wrapped: past the
/// window a one-row step reads the ring as stored (``Inkling2FastPath/Lever/sinkRing``) and a
/// verify reads it in time order, which reduce in different orders. So a verify ends where the
/// window does, and decoding goes on one token at a time.
extension Inkling2Model: MTPExactVerifyLimitModel {
    public func exactVerifyPositions(remainingIn cache: [KVCache]) -> Int? {
        guard Inkling2FastPath.onGPU else { return nil }
        // The verify computations that reproduce one-row decode (``Inkling2VerifyRows``,
        // ``Inkling2ProjectionSpans``, the batched router) exist only with these levers on; with
        // any of them off a verify is an ordinary multi-row forward, so none is exact.
        guard Inkling2FastPath.uses(.sinkRing), Inkling2FastPath.uses(.oneProjection),
            Inkling2FastPath.uses(.router)
        else { return 0 }
        var remaining: Int?
        for entry in cache {
            guard let list = entry as? CacheList,
                let ring = list[0] as? RotatingKVCache, let window = ring.maxSize
            else { continue }
            let left = Swift.max(0, window - ring.offset)
            remaining = Swift.min(remaining ?? left, left)
        }
        return remaining
    }
}
