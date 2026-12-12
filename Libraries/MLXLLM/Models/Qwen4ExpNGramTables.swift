//
//  Qwen4ExpNGramTables.swift
//  mlx-swift-lm
//
//  The n-gram table as mlx-lm converts it: one table per hash head, held in
//  memory or read from the checkpoint files row by row.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let logger = MLXLogger(label: "Qwen4ExpNGramTables")

struct Qwen4ExpNGramTableError: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
        errorDescription = "qwen4 n-gram table: " + message
    }
}

/// One table per hash head, in memory. Looks every head up without reading the
/// row numbers on the host.
final class Qwen4ExpHeadEmbedding: Module, UnaryLayer {
    let headOffsets: [Int]

    @ModuleInfo(key: "heads") var heads: [Embedding]

    init(headSizes: [Int], headOffsets: [Int], dimensions: Int) {
        self.headOffsets = headOffsets
        _heads.wrappedValue = headSizes.map {
            Embedding(embeddingCount: $0, dimensions: dimensions)
        }
        super.init()
    }

    /// `indices` is `[..., heads]`, in rows of the whole table.
    func callAsFunction(_ indices: MLXArray) -> MLXArray {
        let local = (indices - MLXArray(headOffsets.map { Int64($0) })).asType(.int32)
        return stacked(heads.enumerated().map { $1(local[.ellipsis, $0]) }, axis: -2)
    }
}

/// One quantized table per hash head, left in the safetensors files: each call
/// reads only its rows. The files stay open as long as the module lives.
final class Qwen4ExpFileEmbedding: Module, UnaryLayer {
    typealias Tensor = (url: URL, span: SafetensorSpan)

    /// The `weight`, `scales` or `biases` of every head.
    private struct Part: Sendable {
        let files: [FileHandle]
        /// Where each head's first row starts in its file.
        let offsets: [Int64]
        let columns: Int
        let dtype: DType
        var rowBytes: Int { columns * dtype.size }
    }

    let headOffsets: [Int]
    let headSizes: [Int]
    let dimensions: Int
    let groupSize: Int
    let bits: Int
    private let parts: [Part]

    /// `tensor` finds a head's `weight`, `scales` or `biases` in the checkpoint.
    init(
        headSizes: [Int], headOffsets: [Int], dimensions: Int,
        tensor: (_ head: Int, _ name: String) -> Tensor?
    ) throws {
        let dtypes: [String: DType] = [
            "U32": .uint32, "BF16": .bfloat16, "F16": .float16, "F32": .float32,
        ]
        var files = [URL: FileHandle]()
        let parts = try ["weight", "scales", "biases"].map { name -> Part in
            let tensors = try headSizes.enumerated().map { head, rows in
                guard let found = tensor(head, name) else {
                    throw Qwen4ExpNGramTableError(
                        "reading it from disk needs affine quantization; head \(head) has no \(name)"
                    )
                }
                let span = found.span
                guard span.shape.count == 2, span.shape[0] == rows,
                    let dtype = dtypes[span.dtype], (dtype == .uint32) == (name == "weight"),
                    span.byteCount == Int64(rows * span.shape[1] * dtype.size)
                else {
                    throw Qwen4ExpNGramTableError(
                        "\(span.name) is \(span.dtype) \(span.shape), expected \(rows) rows")
                }
                // A short file would otherwise load and fail on the first read.
                let fileSize = (try? found.url.resourceValues(forKeys: [.fileSizeKey]).fileSize)
                    .flatMap { $0 }.map(Int64.init) ?? -1
                guard span.fileOffset >= 0, span.fileOffset + span.byteCount <= fileSize else {
                    throw Qwen4ExpNGramTableError(
                        "\(span.name) ends past the end of \(found.url.lastPathComponent)")
                }
                if files[found.url] == nil {
                    files[found.url] = try FileHandle(forReadingFrom: found.url)
                }
                return (file: files[found.url]!, span: span, dtype: dtype)
            }
            let part = Part(
                files: tensors.map { $0.file }, offsets: tensors.map { $0.span.fileOffset },
                columns: tensors[0].span.shape[1], dtype: tensors[0].dtype)
            guard
                tensors.allSatisfy({ $0.span.shape[1] == part.columns && $0.dtype == part.dtype })
            else {
                throw Qwen4ExpNGramTableError("the heads' \(name) differ in width or type")
            }
            return part
        }
        // The widths of the packed weight and the scales give the format.
        bits = parts[0].columns * 32 / dimensions
        groupSize = dimensions / max(parts[1].columns, 1)
        guard bits * dimensions == parts[0].columns * 32,
            groupSize * parts[1].columns == dimensions, parts[2].columns == parts[1].columns
        else {
            throw Qwen4ExpNGramTableError(
                "the table's width does not match \(dimensions) dimensions")
        }
        self.headOffsets = headOffsets
        self.headSizes = headSizes
        self.dimensions = dimensions
        self.parts = parts
        super.init()
    }

    /// `indices` is `[..., heads]`, in rows of the whole table.
    func callAsFunction(_ indices: MLXArray) -> MLXArray {
        // Locals: the reads below run on other threads, and a module is not Sendable.
        let parts = self.parts
        let headOffsets = self.headOffsets
        let headSizes = self.headSizes
        let rows = indices.reshaped(-1).asType(.int64).asArray(Int64.self)
        let shape = indices.shape + [dimensions]
        guard !rows.isEmpty else { return MLXArray.zeros(shape, dtype: parts[1].dtype) }

        // Each read writes its own row of one buffer.
        nonisolated(unsafe) let buffers = parts.map {
            UnsafeMutableRawPointer.allocate(byteCount: rows.count * $0.rowBytes, alignment: 16)
        }
        let lock = NSLock()
        nonisolated(unsafe) var failure: String?
        DispatchQueue.concurrentPerform(iterations: rows.count * parts.count) { read in
            let (position, index) = read.quotientAndRemainder(dividingBy: parts.count)
            let part = parts[index]
            let head = position % headOffsets.count
            let row = rows[position] - Int64(headOffsets[head])
            guard row >= 0, row < Int64(headSizes[head]) else {
                lock.withLock { failure = "row \(row) is outside head \(head)" }
                return
            }
            let count = pread(
                part.files[head].fileDescriptor, buffers[index] + position * part.rowBytes,
                part.rowBytes, off_t(part.offsets[head] + row * Int64(part.rowBytes)))
            if count != part.rowBytes {
                let reason = count < 0 ? String(cString: strerror(errno)) : "unexpected end of file"
                lock.withLock { failure = reason }
            }
        }
        let arrays = zip(parts, buffers).map { part, buffer in
            MLXArray(
                Data(
                    bytesNoCopy: buffer, count: rows.count * part.rowBytes,
                    deallocator: .custom { pointer, _ in pointer.deallocate() }),
                [rows.count, part.columns], dtype: part.dtype)
        }
        if let failure {
            logger.error("qwen4 n-gram table: reading the checkpoint failed: \(failure)")
            // A forward cannot throw, and MLX has no call that raises an error. This reshape
            // fails, so the caller's `withError` throws; without one the process ends.
            _ = MLXArray.zeros([1]).reshaped([2])
            return MLXArray.full(shape, values: MLXArray(Float.nan))
        }
        return dequantized(
            arrays[0], scales: arrays[1], biases: arrays[2], groupSize: groupSize, bits: bits
        ).reshaped(shape)
    }
}

// MARK: - Choosing the table

enum Qwen4ExpNGramStorage {
    /// `disk` or `memory` forces where the table is read from.
    static let environmentKey = "MLX_LM_QWEN4_NGRAM_TABLE"

    /// Whether the table stays on disk: when the checkpoint is over two thirds
    /// of physical memory. The rest has to hold the KV cache, the working
    /// memory of a prefill, macOS and other apps, and the GPU may use only
    /// about two thirds of a 32 GB Mac's memory. Qwen4-35B-A3B at 4 bits
    /// (31.3 GB, of which the table is 11.5 GB) reads from disk on 32 and
    /// 36 GB Macs and loads whole from 48 GB up.
    static func isOnDisk(checkpointBytes: Int64, physicalMemory: UInt64, setting: String?) throws
        -> Bool
    {
        switch setting {
        case "disk": true
        case "memory": false
        case nil: Double(checkpointBytes) > Double(physicalMemory) * 2 / 3
        case let other?:
            throw Qwen4ExpNGramTableError(
                "\(environmentKey) must be disk or memory, not \(other)")
        }
    }
}

extension Qwen4ExpTextModel: WeightFilesPreparing {
    /// The config is the same for both table layouts, so the tensor names
    /// decide which module holds the table.
    package func prepareWeightFiles(_ urls: [URL]) throws -> [String] {
        var bytes: Int64 = 0
        var tensors = [String: Qwen4ExpFileEmbedding.Tensor]()
        for url in urls {
            for span in try safetensorSpansInFileOrder(url: url) {
                guard let key = Qwen4ExpWeights.textKey(span.name) else { continue }
                bytes += span.byteCount
                if key.contains(".ngram_embedding.") { tensors[key] = (url: url, span: span) }
            }
        }
        let setting = getenv(Qwen4ExpNGramStorage.environmentKey).map { String(cString: $0) }
        let onDisk = try Qwen4ExpNGramStorage.isOnDisk(
            checkpointBytes: bytes, physicalMemory: ProcessInfo.processInfo.physicalMemory,
            setting: setting)

        var unread = [String]()
        for (index, layer) in model.layers.enumerated() {
            guard let embedding = layer.ple?.pleEmbedding else { continue }
            let path = "model.layers.\(index).ple.ple_embedding.ngram_embedding"
            guard tensors["\(path).heads.0.weight"] != nil else {
                // Row shards load into memory. `qwen4_exp` builds always did, at any size.
                if onDisk, setting != nil || configuration.modelType.hasPrefix("qwen4_moe") {
                    throw Qwen4ExpNGramTableError(
                        """
                        this \(bytes / 1_000_000_000) GB checkpoint needs its table read from disk, \
                        which works only with one table per hash head (an mlx-lm conversion), \
                        not with row shards. \(Qwen4ExpNGramStorage.environmentKey)=memory loads it \
                        into memory anyway.
                        """)
                }
                continue
            }
            let dimensions = configuration.pleEmbedDim / embedding.ngramHeads
            let table: Module
            if onDisk {
                table = try Qwen4ExpFileEmbedding(
                    headSizes: embedding.headVocabSizes, headOffsets: embedding.headOffsets,
                    dimensions: dimensions
                ) { head, name in
                    let tensor = tensors["\(path).heads.\(head).\(name)"]
                    if let tensor { unread.append(tensor.span.name) }
                    return tensor
                }
            } else {
                table = Qwen4ExpHeadEmbedding(
                    headSizes: embedding.headVocabSizes, headOffsets: embedding.headOffsets,
                    dimensions: dimensions)
            }
            embedding.update(modules: ModuleChildren(values: ["ngram_embedding": .value(table)]))
        }
        return unread
    }
}

extension Qwen4ExpModel: WeightFilesPreparing {
    package func prepareWeightFiles(_ urls: [URL]) throws -> [String] {
        try languageModel.prepareWeightFiles(urls)
    }
}
