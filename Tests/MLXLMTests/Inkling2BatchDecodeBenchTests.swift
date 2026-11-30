import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// One-row caches attended per row, as a paged continuous batch does (the reference batch of
/// `Inkling2BatchRowTests`).
private final class BenchRowCachesBatch: BaseKVCache, KVCacheRowAttentionProtocol {
    let rows: [KVCache]

    init(rows: [KVCache]) {
        self.rows = rows
        super.init()
    }

    var rowOffsets: [Int] { rows.map(\.offset) }

    override var state: [MLXArray] {
        get { [] }
        set {}
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError("Inkling 2 attends batched rows through updateAndAttendRows")
    }

    func updateAndAttendRows(
        keys: MLXArray, values: MLXArray,
        attend: (Int, KVCacheRowAttentionView) -> MLXArray
    ) -> MLXArray {
        let length = keys.dim(2)
        let outputs = rows.enumerated().map { row, cache -> MLXArray in
            let r = row ..< row + 1
            let (k, v) = cache.update(keys: keys[r], values: values[r])
            let rotation = length == 1 ? (cache as? RotatingKVCache)?.ringRotation ?? 0 : 0
            return attend(row, KVCacheRowAttentionView(keys: k, values: v, ringRotation: rotation))
        }
        return concatenated(outputs, axis: 0)
    }
}

/// #2533: Inkling 2 continuous-batching decode at several row counts, and where a batched step's
/// time goes. Needs `INKLING2_BENCH_MODEL`; skipped otherwise. Run it alone in a Studio window,
/// GPU.
///
/// For each row count in `INKLING2_BATCH_ROWS` (default `1,4,8,16`): each row prefills its own
/// seeded `INKLING2_BATCH_CONTEXT`-token prompt (default 1024) alone, then the rows decode
/// together as one-token rows through a row-attention cache with packed convolution tails (the
/// #2505 batch shape). It measures
///
/// 1. pipelined decode (the next step's graph is built while the GPU runs the current one):
///    aggregate tokens/s = rows x steps / seconds;
/// 2. synchronous decode (`item` every step): host graph-build and eval-wait milliseconds per
///    step, the CPU/GPU split the issue asks for;
/// 3. ``Inkling2PhaseProfiler`` with an `eval` barrier after every phase: milliseconds per step
///    and share per phase (router, experts, attention, ...).
///
/// It also checks that every row's batched greedy tokens equal its tokens decoded alone over the
/// first `INKLING2_BATCH_PARITY_STEPS` (default 32) steps. Lines: `BATCH_ROW`, `BATCH_PHASE`,
/// `BATCH_PARITY`; `INKLING2_BENCH_REPORT` writes JSON. `INKLING2_BENCH_PATHS` (default
/// `compiled`) picks ``Inkling2FastPath`` as in `Inkling2DecodeBenchTests`.
final class Inkling2BatchDecodeBenchTests: XCTestCase {
    private struct PhaseTime: Encodable {
        let phase: String
        let millisecondsPerStep: Double
        let callsPerStep: Double
        let share: Double
    }

    private struct Row: Encodable {
        let path: String
        let rows: Int
        let context: Int
        let steps: Int
        let aggregateTokensPerSecond: Double
        let perRowTokensPerSecond: Double
        let synchronousAggregateTokensPerSecond: Double
        let buildMillisecondsPerStep: Double
        let evalMillisecondsPerStep: Double
        let profiledMillisecondsPerStep: Double
        let unattributedMillisecondsPerStep: Double
        let phases: [PhaseTime]
        let parityRows: Int
        let parityIdenticalRows: Int
        let parityFirstDivergence: [Int?]
    }

    private static let prefillStep = 512

    private func seconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    }

    /// Ordinary text ids below the special-token range, seeded per row.
    private func prompt(length: Int, row: Int) -> [Int] {
        var state: UInt64 = 2533 &+ UInt64(length) &* 31 &+ UInt64(row)
        return (0 ..< length).map { _ -> Int in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % 199_998)
        }
    }

    /// The row's cache after prefilling `prompt` alone, in the serving stride.
    private func prefill(_ model: Inkling2Model, _ prompt: [Int]) throws -> [KVCache] {
        let cache = try model.newCache(parameters: nil)
        var rest = prompt[...]
        while !rest.isEmpty {
            let n = min(Self.prefillStep, rest.count)
            eval(model(MLXArray(rest.prefix(n).map(Int32.init)).reshaped(1, n), cache: cache))
            eval(cache)
            rest = rest.dropFirst(n)
        }
        return cache
    }

    private func batch(_ rowCaches: [[KVCache]]) -> [KVCache] {
        let flatRows = rowCaches.map { Inkling2Model.flatCacheLayout($0) }
        return (0 ..< flatRows[0].count).map { index in
            if index % 2 == 0 {
                return BenchRowCachesBatch(rows: flatRows.map { $0[index] })
            }
            let tails = flatRows.map { $0[index] as! ArraysCache }
            let packed = ArraysCache(size: 4)
            for slot in 0 ..< 4 {
                packed[slot] = concatenated(tails.map { $0[slot]! }, axis: 0)
            }
            return packed
        }
    }

    func testBatchedDecodeSpeedAndSplit() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["INKLING2_BENCH_MODEL"] else {
            throw XCTSkip("INKLING2_BENCH_MODEL is not set")
        }
        let rowCounts = (environment["INKLING2_BATCH_ROWS"] ?? "1,4,8,16")
            .split(separator: ",").compactMap { Int($0) }
        let context = Int(environment["INKLING2_BATCH_CONTEXT"] ?? "") ?? 1024
        let paths = (environment["INKLING2_BENCH_PATHS"] ?? "compiled")
            .split(separator: ",").map(String.init)
        let steps = Int(environment["INKLING2_BENCH_STEPS"] ?? "") ?? 64
        let profiledSteps = Int(environment["INKLING2_BENCH_PROFILE_STEPS"] ?? "") ?? 8
        let paritySteps = Int(environment["INKLING2_BATCH_PARITY_STEPS"] ?? "") ?? 32
        let wasEnabled = Inkling2FastPath.enabled
        let wasOff = Inkling2FastPath.off
        defer {
            Inkling2FastPath.enabled = wasEnabled
            Inkling2FastPath.off = wasOff
        }

        try Device.withDefaultDevice(.gpu) {
            let directory = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath)
            let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
            let configuration = try JSONDecoder().decode(Inkling2Configuration.self, from: data)
            try configuration.validateModelConfiguration()
            let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
            let model = Inkling2Model(configuration, quantization: base.perLayerQuantization)
            try model.applyQuantizationMetadata(directory: directory)
            try loadWeights(
                modelDirectory: directory, model: model,
                perLayerQuantization: base.perLayerQuantization)
            model.train(false)

            var report = [Row]()
            for path in paths {
                let parts = path.split(separator: "~").map(String.init)
                let off = parts.dropFirst().compactMap(Inkling2FastPath.Lever.init(rawValue:))
                XCTAssertTrue(
                    ["compiled", "plain"].contains(parts.first ?? "")
                        && off.count == parts.count - 1 && (off.isEmpty || parts[0] == "compiled"),
                    "unknown path \(path)")
                Inkling2FastPath.enabled = parts.first == "compiled"
                Inkling2FastPath.off = Set(off)
                let maxRows = rowCounts.max() ?? 1
                let prompts = (0 ..< maxRows).map { prompt(length: context, row: $0) }

                // Each row's tokens decoded alone (the parity reference), once per path.
                var alone = [[Int]]()
                for p in prompts {
                    let cache = try prefill(model, Array(p.dropLast()))
                    var token = p.last!
                    var tokens = [Int]()
                    for _ in 0 ..< paritySteps {
                        let next = argMax(
                            model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)[0, -1], axis: -1)
                        token = next.item(Int.self)
                        tokens.append(token)
                    }
                    alone.append(tokens)
                    Memory.clearCache()
                }

                for rows in rowCounts {
                    let mine = Array(prompts.prefix(rows))
                    let cache = batch(try mine.map { try prefill(model, Array($0.dropLast())) })
                    var current = MLXArray(mine.map { Int32($0.last!) }).reshaped(rows, 1)
                    func next(_ input: MLXArray) -> MLXArray {
                        argMax(model(input, cache: cache)[0..., -1], axis: -1).reshaped(rows, 1)
                    }

                    // Parity (also the warm-up): batched greedy tokens vs each row alone.
                    var batched = Array(repeating: [Int](), count: rows)
                    for _ in 0 ..< paritySteps {
                        current = next(current)
                        let ids = current.asArray(Int.self)
                        for r in 0 ..< rows { batched[r].append(ids[r]) }
                    }
                    let divergence: [Int?] = (0 ..< rows).map { r in
                        zip(batched[r], alone[r]).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                    }
                    let identical = divergence.filter { $0 == nil }.count
                    print(
                        "BATCH_PARITY path=\(path) rows=\(rows) ctx=\(context) steps=\(paritySteps)",
                        "identical_rows=\(identical)/\(rows)",
                        "first_divergence=\(divergence.map { $0.map(String.init) ?? "-" }.joined(separator: ","))")

                    // 1. Pipelined decode.
                    var y = next(current)
                    asyncEval(y)
                    var start = DispatchTime.now().uptimeNanoseconds
                    for _ in 0 ..< steps {
                        let n = next(y)
                        asyncEval(n)
                        _ = y.asArray(Int.self)
                        y = n
                    }
                    _ = y.asArray(Int.self)
                    let pipelinedSeconds = seconds(since: start)
                    current = y

                    // 2. Synchronous decode: host build vs eval wait.
                    var build = 0.0
                    var wait = 0.0
                    for _ in 0 ..< steps {
                        start = DispatchTime.now().uptimeNanoseconds
                        let n = next(current)
                        build += seconds(since: start)
                        let built = DispatchTime.now().uptimeNanoseconds
                        _ = n.asArray(Int.self)
                        wait += seconds(since: built)
                        current = n
                    }

                    // 3. Phase split.
                    let profiler = Inkling2PhaseProfiler()
                    Inkling2PhaseProfiler.active = profiler
                    start = DispatchTime.now().uptimeNanoseconds
                    for _ in 0 ..< profiledSteps {
                        current = next(current)
                        eval(current)
                    }
                    let profiledSeconds = seconds(since: start)
                    Inkling2PhaseProfiler.active = nil
                    let perStep = 1000 / Double(max(1, profiledSteps))
                    let phases = Inkling2PhaseProfiler.Phase.allCases.map { phase in
                        PhaseTime(
                            phase: phase.rawValue,
                            millisecondsPerStep: (profiler.seconds[phase] ?? 0) * perStep,
                            callsPerStep: Double(profiler.calls[phase] ?? 0) / Double(max(1, profiledSteps)),
                            share: (profiler.seconds[phase] ?? 0) / profiledSeconds)
                    }

                    let aggregate = Double(rows * steps) / pipelinedSeconds
                    let row = Row(
                        path: path, rows: rows, context: context, steps: steps,
                        aggregateTokensPerSecond: aggregate,
                        perRowTokensPerSecond: aggregate / Double(rows),
                        synchronousAggregateTokensPerSecond: Double(rows * steps) / (build + wait),
                        buildMillisecondsPerStep: build * 1000 / Double(steps),
                        evalMillisecondsPerStep: wait * 1000 / Double(steps),
                        profiledMillisecondsPerStep: profiledSeconds * perStep,
                        unattributedMillisecondsPerStep:
                            (profiledSeconds - profiler.seconds.values.reduce(0, +)) * perStep,
                        phases: phases, parityRows: rows, parityIdenticalRows: identical,
                        parityFirstDivergence: divergence)
                    report.append(row)
                    print(
                        "BATCH_ROW path=\(path) rows=\(rows) ctx=\(context)",
                        "aggregate_tps=\(row.aggregateTokensPerSecond)",
                        "per_row_tps=\(row.perRowTokensPerSecond)",
                        "sync_aggregate_tps=\(row.synchronousAggregateTokensPerSecond)",
                        "build_ms=\(row.buildMillisecondsPerStep) eval_ms=\(row.evalMillisecondsPerStep)",
                        "profiled_ms=\(row.profiledMillisecondsPerStep)",
                        "unattributed_ms=\(row.unattributedMillisecondsPerStep)")
                    for phase in phases {
                        print(
                            "BATCH_PHASE path=\(path) rows=\(rows) phase=\(phase.phase)",
                            "ms_per_step=\(phase.millisecondsPerStep)",
                            "calls_per_step=\(phase.callsPerStep) share=\(phase.share)")
                    }
                    XCTAssertEqual(identical, rows, "rows=\(rows): batched greedy tokens vs alone")
                    Memory.clearCache()
                }
            }

            if let path = environment["INKLING2_BENCH_REPORT"] {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(report).write(to: URL(fileURLWithPath: path))
            }
        }
    }
}
