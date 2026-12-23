@preconcurrency import AVFoundation
import Foundation

/// One continuous media timeline. Point boundaries are composition edits, not
/// repeated seeks of an independently buffered HTTP video element.
public enum CompositionBuilder {
    public static func build(sources: [Source], points: [Point]) async throws -> AVMutableComposition {
        let (composition, _) = try await build(sources: sources, points: points, forExport: false)
        return composition
    }

    fileprivate static func build(sources: [Source], points: [Point], forExport: Bool) async throws
        -> (composition: AVMutableComposition, prefersHEVC: Bool) {
        let composition = AVMutableComposition()
        guard let video = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
              let audio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw RallyError.message("Could not create the playback timeline.")
        }
        let total = sources.map(\.end).max() ?? 0
        // validate allows an end up to 0.05 s past the footage; clip it so the coverage check holds.
        let intervals = try PointMath.validate(points, duration: total).map { Point(start: $0.start, end: min($0.end, total)) }
        // AVAssetTrack holds a weak reference to its asset. Keep the owning
        // assets alive until every source range has been copied.
        var assets: [AVURLAsset] = []
        defer { withExtendedLifetime(assets) {} }
        var loaded: [(Source, AVAssetTrack, AVAssetTrack?, CMTimeRange?)] = []
        var prefersHEVC = false
        // Open only the clips a point touches: one point of a long folder match needs one or two.
        for source in sources where intervals.contains(where: { min($0.end, source.end) > max($0.start, source.start_s) }) {
            try Task.checkCancellation()
            let url = URL(fileURLWithPath: source.path)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw RallyError.message("Reconnect the original footage: \(url.lastPathComponent)")
            }
            let asset = AVURLAsset(url: url)
            assets.append(asset)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else {
                throw RallyError.message("No video track in \(url.lastPathComponent).")
            }
            if forExport && !prefersHEVC {
                let (characteristics, frameRate) = try await track.load(.mediaCharacteristics, .nominalFrameRate)
                // Allow for timestamp rounding in nominal 30 fps footage.
                prefersHEVC = characteristics.contains(.containsHDRVideo) || frameRate > 30.5
            }
            let sound = try await asset.loadTracks(withMediaType: .audio).first
            let soundRange = try await sound?.load(.timeRange)
            loaded.append((source, track, sound, soundRange))
        }
        // One composition track has one transform. Folder checks compare size and
        // frame rate only, so reject clips that disagree on rotation.
        var transforms: [CGAffineTransform] = []
        for (_, track, _, _) in loaded { transforms.append(try await track.load(.preferredTransform)) }
        if let first = transforms.first {
            guard transforms.allSatisfy({ $0 == first }) else {
                throw RallyError.message("The clips in this match have different rotations. Import clips recorded in one orientation.")
            }
            video.preferredTransform = first
        }
        var cursor = CMTime.zero
        for point in intervals {
            var covered = 0.0
            for (source, track, sound, soundRange) in loaded {
                let lo = max(point.start, source.start_s), hi = min(point.end, source.end)
                guard hi > lo else { continue }
                let start = CMTime(seconds: lo - source.start_s, preferredTimescale: 60000)
                let duration = CMTime(seconds: hi - lo, preferredTimescale: 60000)
                let range = CMTimeRange(start: start, duration: duration)
                try video.insertTimeRange(range, of: track, at: cursor)
                if let sound, let soundRange {
                    let overlap = CMTimeRangeGetIntersection(range, otherRange: soundRange)
                    if overlap.duration > .zero {
                        let position = cursor + overlap.start - start
                        let end = CMTimeRangeGetEnd(audio.timeRange)
                        // Track insertion beyond its end does not create a
                        // reliable silent gap. Represent it explicitly so late
                        // audio remains aligned with its original video.
                        if end < position { audio.insertEmptyTimeRange(CMTimeRange(start: end, end: position)) }
                        try audio.insertTimeRange(overlap, of: sound, at: position)
                    }
                }
                cursor = cursor + duration
                covered += hi - lo
            }
            guard abs(covered - point.duration) < 0.05 else {
                throw RallyError.message("Original clips do not cover the selected point.")
            }
        }
        if composition.duration < cursor { composition.insertEmptyTimeRange(CMTimeRange(start: composition.duration, end: cursor)) }
        if !audio.segments.contains(where: { !$0.isEmpty }) { composition.removeTrack(audio) }
        else if CMTimeRangeGetEnd(audio.timeRange) < cursor {
            audio.insertEmptyTimeRange(CMTimeRange(start: CMTimeRangeGetEnd(audio.timeRange), end: cursor))
        }
        return (composition, prefersHEVC)
    }
}

/// The part of an export session the stall check watches. Tests stand in a stuck one.
protocol ExportRun: AnyObject, Sendable {
    var progress: Float { get }
    func export() async
    func cancelExport()
}

extension AVAssetExportSession: ExportRun {}

/// Resumes its continuation once: with the export, the stall check or a cancel, whichever is first.
private final class FirstResult: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Error>?
    private var result: Result<Void, Error>?

    func wait() async throws {
        try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            if let result { lock.unlock(); continuation.resume(with: result) } else { self.continuation = continuation; lock.unlock() }
        }
    }

    /// Returns false if a result was already decided.
    @discardableResult func finish(_ value: Result<Void, Error>) -> Bool {
        lock.lock()
        guard result == nil else { lock.unlock(); return false }
        result = value
        let waiting = continuation; continuation = nil
        lock.unlock()
        waiting?.resume(with: value)
        return true
    }
}

enum ExportStall {
    /// Measured 2026-12-22 on an M-series Mac: a 390 s 1080p60 HEVC export (697 MB) took 138 s and
    /// its progress never stayed flat for more than 0.8 s, final file write included (1.4 s on a
    /// 120 s export). One minute leaves a wide margin for slow Macs and disks.
    static let defaultLimit: Duration = .seconds(60)
    static let message = "The export stopped making progress, so RallyClip cancelled it. Nothing was saved. Try the export again."

    struct Stalled: Error {}

    /// Runs the export and returns when it ends. If progress does not move for `limit`, asks the
    /// session to cancel and throws `Stalled` at once, without waiting for a stuck session to answer.
    /// The clock stops while the Mac sleeps, so sleep never counts as a stall. If the session
    /// returns after a stall or cancel was decided, `late` runs to remove what it left.
    static func run(_ job: some ExportRun, limit: Duration, progress: @escaping @Sendable (Double) -> Void,
                    late: @escaping @Sendable () -> Void = {}) async throws {
        let first = FirstResult()
        // Not awaited: a stuck session may never return, and the caller must not wait on it.
        Task { await job.export(); if !first.finish(.success(())) { late() } }
        let watching = Task {
            let clock = SuspendingClock()
            var last = job.progress, since = clock.now
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150), clock: clock)
                if Task.isCancelled { return }
                let now = job.progress
                progress(Double(now))
                if now != last { last = now; since = clock.now }
                else if clock.now - since >= limit {
                    first.finish(.failure(Stalled()))
                    job.cancelExport()
                    return
                }
            }
        }
        defer { watching.cancel() }
        try await withTaskCancellationHandler {
            try await first.wait()
        } onCancel: {
            first.finish(.failure(CancellationError()))
            job.cancelExport()
        }
    }
}

public actor VideoExporter {
    private var active: AVAssetExportSession?
    private let stallLimit: Duration
    private let wrap: @Sendable (AVAssetExportSession) -> any ExportRun
    public init() { self.init(stallLimit: ExportStall.defaultLimit) { $0 } }
    init(stallLimit: Duration, wrap: @escaping @Sendable (AVAssetExportSession) -> any ExportRun) {
        self.stallLimit = stallLimit; self.wrap = wrap
    }
    public func cancel() { active?.cancelExport() }
    public func export(sources: [Source], points: [Point], to destination: URL,
                       progress: @escaping @Sendable (Double) -> Void) async throws {
        guard !points.isEmpty else { throw RallyError.message("Select at least one point to export.") }
        let (composition, prefersHEVC) = try await CompositionBuilder.build(sources: sources, points: points, forExport: true)
        try Task.checkCancellation()
        let preset = prefersHEVC ? AVAssetExportPresetHEVCHighestQuality : AVAssetExportPresetHighestQuality
        // A stall is retried once with a new session and a new staging name, so a first session
        // that is still stuck can neither write to nor remove the second try's file.
        for attempt in 1...2 {
            try Task.checkCancellation()
            guard let session = AVAssetExportSession(asset: composition, presetName: preset),
                  session.supportedFileTypes.contains(.mp4) else {
                throw RallyError.message("This footage cannot be exported.")
            }
            let temporary = destination.deletingLastPathComponent().appendingPathComponent(".rallyclip-\(UUID().uuidString).mp4")
            session.outputURL = temporary; session.outputFileType = .mp4
            session.shouldOptimizeForNetworkUse = true
            let audioTracks = composition.tracks(withMediaType: .audio)
            if !audioTracks.isEmpty {
                // Render silence into gaps rather than passing through an AAC edit
                // list that other players may collapse or repeat audio across.
                let mix = AVMutableAudioMix()
                mix.inputParameters = audioTracks.map { track in
                    let parameters = AVMutableAudioMixInputParameters(track: track)
                    parameters.setVolume(1, at: .zero)
                    return parameters
                }
                session.audioMix = mix
            }
            active = session
            defer { active = nil; Self.removeStaging(temporary) }
            do {
                try await ExportStall.run(wrap(session), limit: stallLimit, progress: progress) { Self.removeStaging(temporary) }
            } catch is ExportStall.Stalled {
                if attempt == 1 { continue }
                throw RallyError.message(ExportStall.message)
            }
            try Task.checkCancellation()
            guard session.status == .completed else {
                throw session.error ?? RallyError.message("Video export was cancelled.")
            }
            if FileManager.default.fileExists(atPath: destination.path) {
                _ = try FileManager.default.replaceItemAt(destination, withItemAt: temporary)
            } else { try FileManager.default.moveItem(at: temporary, to: destination) }
            progress(1)
            return
        }
    }

    /// Removes the staging file and the writer's side files named after it (".mp4.sb-…").
    static func removeStaging(_ temporary: URL) {
        let folder = temporary.deletingLastPathComponent(), name = temporary.lastPathComponent
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        for item in names where item.hasPrefix(name) {
            try? FileManager.default.removeItem(at: folder.appendingPathComponent(item))
        }
    }
}
