import Foundation

public struct Point: Codable, Equatable, Hashable, Sendable {
    public var start: Double
    public var end: Double
    public var duration: Double { end - start }
    public init(start: Double, end: Double) { self.start = start; self.end = end }
}

public struct Source: Codable, Equatable, Sendable {
    public var path: String
    public var start_s: Double
    public var duration_s: Double
    public var end: Double { start_s + duration_s }
    public init(path: String, start: Double, duration: Double) {
        self.path = path; start_s = start; duration_s = duration
    }
}

public struct Match: Codable, Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let duration_s: Double
    public let point_duration_s: Double
    public let n_segments: Int
    public let created: String
    /// Seconds since 1970; older libraries may not have it.
    public let created_ts: Double?
    public let has_edits: Bool
}

public struct SegmentResponse: Codable, Sendable {
    public let segments: [Point]
    public let edited: Bool
}

public struct Job: Codable, Sendable {
    public struct Step: Codable, Sendable { public let status: String; public let progress: Double }
    public let status: String
    public let steps: [String: Step]
    public let error: String?
    public let eta_seconds: Double?
    public let library_id: String?
    public var progress: Double {
        guard !steps.isEmpty else { return 0 }
        return steps.values.reduce(0) { $0 + $1.progress } / Double(steps.count) / 100
    }
    public var stage: String {
        ["proxy", "pose", "preprocess", "feature", "inference", "output"]
            .first { steps[$0]?.status == "in_progress" } ?? "Preparing"
    }
}

public enum RallyError: LocalizedError {
    case message(String)
    public var errorDescription: String? { if case .message(let text) = self { return text }; return nil }
}

public enum PointMath {
    public static let minimumDuration = 0.1

    public enum BoundaryEdge: Equatable, Sendable {
        case start
        case end
    }

    public static func validate(_ points: [Point], duration: Double) throws -> [Point] {
        guard points.count <= 2000 else { throw RallyError.message("A match can contain at most 2,000 points.") }
        let sorted = points.sorted { $0.start < $1.start }
        for (i, p) in sorted.enumerated() {
            guard p.start.isFinite, p.end.isFinite, p.start >= 0, p.end > p.start,
                  p.end <= duration + 0.05 else { throw RallyError.message("Point times must be inside the match, with the end after the start.") }
            if i > 0 && sorted[i - 1].end > p.start { throw RallyError.message("Points cannot overlap.") }
        }
        return sorted
    }

    /// Clamps `edge` of `points[index]` to `time` without overlapping neighbors or shrinking below `minimumDuration`.
    public static func trim(_ points: [Point], index: Int, edge: BoundaryEdge, to time: Double, duration: Double) -> [Point] {
        guard points.indices.contains(index), time.isFinite, duration.isFinite else { return points }
        var copy = points
        var point = copy[index]
        switch edge {
        case .start:
            let lo = index > 0 ? copy[index - 1].end : 0
            let hi = max(lo, point.end - minimumDuration)
            point.start = min(max(lo, time), hi)
        case .end:
            let hi = index + 1 < copy.count ? copy[index + 1].start : max(0, duration)
            let lo = min(hi, point.start + minimumDuration)
            point.end = max(lo, min(hi, time))
        }
        copy[index] = point
        return copy
    }

    /// Splits `points[index]` into two touching points at `time`, or nil when either half would be shorter than `minimumDuration`.
    public static func split(_ points: [Point], index: Int, at time: Double) -> [Point]? {
        guard points.indices.contains(index), time.isFinite else { return nil }
        let point = points[index]
        guard time >= point.start + minimumDuration, time <= point.end - minimumDuration else { return nil }
        var copy = points
        copy.replaceSubrange(index...index, with: [
            Point(start: point.start, end: time),
            Point(start: time, end: point.end)
        ])
        return copy
    }

    /// Joins `points[index]` through `points[index + 1].end` into one point, or nil when there is no next point.
    public static func mergeWithNext(_ points: [Point], index: Int) -> [Point]? {
        guard points.indices.contains(index), index + 1 < points.count else { return nil }
        var copy = points
        copy[index] = Point(start: copy[index].start, end: copy[index + 1].end)
        copy.remove(at: index + 1)
        return copy
    }

    public static func sourceTime(at playbackTime: Double, points: [Point]) -> Double {
        var cursor = 0.0
        for p in points {
            if playbackTime < cursor + p.duration { return p.start + max(0, playbackTime - cursor) }
            cursor += p.duration
        }
        return points.last?.end ?? 0
    }

    /// Where a Points Only seek to `sourceTime` lands: a time in a gap moves to the next point's start.
    public static func landedTime(at sourceTime: Double, points: [Point]) -> Double {
        self.sourceTime(at: playbackTime(at: sourceTime, points: points), points: points)
    }

    public static func playbackTime(at sourceTime: Double, points: [Point]) -> Double {
        var cursor = 0.0
        for p in points {
            if sourceTime <= p.end { return cursor + max(0, sourceTime - p.start) }
            cursor += p.duration
        }
        return cursor
    }

    /// Steps from `sourceTime` by `delta` seconds. In Points Only mode, steps along the
    /// stitched composition timeline so backward/forward steps cross cuts cleanly instead of
    /// landing in a gap and snapping back to the cut boundary.
    public static func steppedSourceTime(from sourceTime: Double, by delta: Double, points: [Point], pointOnly: Bool, duration: Double) -> Double {
        guard sourceTime.isFinite, delta.isFinite, duration.isFinite else { return sourceTime }
        let clampedDuration = max(0, duration)
        guard pointOnly else { return min(clampedDuration, max(0, sourceTime + delta)) }
        guard !points.isEmpty else { return 0 }
        let compTotal = points.reduce(0) { $0 + $1.duration }
        let currentComp = playbackTime(at: sourceTime, points: points)
        let nextComp = min(compTotal, max(0, currentComp + delta))
        return self.sourceTime(at: nextComp, points: points)
    }
}

/// Camera clips in a chosen folder, in natural name order. Skips hidden files
/// (the ._ AppleDouble twins Finder writes on exFAT cards) and containers
/// AVFoundation cannot play (.mkv/.avi/.mts import through the web GUI only).
public enum FolderClips {
    public static let extensions: Set<String> = ["mp4", "mov", "m4v"]
    public static func select(_ urls: [URL]) -> [URL] {
        urls.filter { extensions.contains($0.pathExtension.lowercased()) && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }
}
