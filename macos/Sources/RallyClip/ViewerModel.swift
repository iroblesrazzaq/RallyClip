import AppKit
import AVFoundation
import Combine
import RallyClipKit
import UniformTypeIdentifiers

@MainActor
final class ViewerModel: ObservableObject {
    let match: Match
    /// Follows a rename in the library; used for export file names.
    var name: String
    let backend: Backend
    let player = AVPlayer()
    @Published var points: [Point] = []
    @Published var sources: [Source] = []
    @Published var sourceTime = 0.0
    @Published var playing = false
    @Published var pointOnly = true
    @Published var editing = false
    @Published var edited = false
    @Published var selected = 0
    @Published var loading = true
    @Published var saving = false
    @Published var error: String?
    @Published var exportProgress: Double?
    @Published var exportLabel = "Exporting video"
    @Published var selectedForExport: Set<Int> = []
    @Published var window = TimelineWindow()
    @Published var notice: String?
    @Published private(set) var undoStack: [[Point]] = []
    @Published private(set) var activeDragHit: TimelineWindow.HandleHit?
    private(set) var frameStep = 1.0 / 30.0
    private var activeDragSnapshot: [Point]?
    private var savedPoints: [Point] = []
    private var playbackPoints: [Point] = []
    private var observer: Any?
    private var endObserver: NSObjectProtocol?
    private var keyMonitor: Any?
    private var statusObserver: NSKeyValueObservation?
    private var buildTask: Task<Void, Never>?
    private var exportTask: Task<Void, Never>?
    private let exporter = VideoExporter()
    private var generation = 0
    /// A seek made while the new item loads; the old item is not seeked.
    private var pendingSeek: (time: Double, autoplay: Bool?)?
    private var seekGeneration = 0
    var total: Double { sources.map(\.end).max() ?? match.duration_s }
    var pointDuration: Double { points.reduce(0) { $0 + $1.duration } }
    var currentPoint: Point? { points.indices.contains(selected) ? points[selected] : nil }
    var hasChanges: Bool { points != savedPoints }
    var isDraggingHandle: Bool { activeDragHit != nil }
    var canUndo: Bool { editing && !undoStack.isEmpty && !saving && !isDraggingHandle }
    var canSplit: Bool {
        guard editing, !saving, !isDraggingHandle, let point = currentPoint else { return false }
        return sourceTime >= point.start + PointMath.minimumDuration && sourceTime <= point.end - PointMath.minimumDuration
    }
    var canMergeNext: Bool { editing && !saving && !isDraggingHandle && points.indices.contains(selected) && selected + 1 < points.count }

    init(match: Match, backend: Backend) {
        self.match = match; self.backend = backend; name = match.name
        player.automaticallyWaitsToMinimizeStalling = true
        observer = player.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.05, preferredTimescale: 600), queue: .main) { [weak self] time in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let time = time.seconds
                guard time.isFinite else { return }
                self.sourceTime = self.pointOnly && !self.editing
                    ? PointMath.sourceTime(at: time, points: self.playbackPoints) : time
                self.playing = self.player.rate > 0
                if self.playing { self.window.reveal(self.sourceTime, total: self.total) }
                if !self.editing, let index = self.points.firstIndex(where: { self.sourceTime >= $0.start && self.sourceTime < $0.end }) {
                    self.selected = index
                }
            }
        }
        endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: nil, queue: .main) { [weak self] notification in
            Task { @MainActor [weak self] in
                guard let self, let item = notification.object as? AVPlayerItem, item === self.player.currentItem else { return }
                self.playing = false
            }
        }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            return self.handleKeyDown(event) ? nil : event
        }
    }

    func load() async {
        do {
            async let sourceResult = backend.sources(match.id)
            async let pointResult = backend.points(match.id)
            let (s, p) = try await (sourceResult, pointResult)
            sources = s; points = p.segments; savedPoints = p.segments; edited = p.edited
            await rebuild(at: points.first?.start ?? 0, autoplay: false)
        } catch { self.error = error.localizedDescription; pendingSeek = nil; loading = false }
    }
    func rebuild(at time: Double? = nil, autoplay: Bool? = nil) async {
        generation += 1; let ticket = generation
        let destination = time ?? sourceTime, resume = autoplay ?? playing
        player.pause(); loading = true
        do {
            let intervals = pointOnly && !editing ? points : [Point(start: 0, end: total)]
            if intervals.isEmpty { player.replaceCurrentItem(with: nil); pendingSeek = nil; loading = false; return }
            let composition = try await CompositionBuilder.build(sources: sources, points: intervals)
            let fps: Float? = if let track = composition.tracks(withMediaType: .video).first {
                try? await track.load(.nominalFrameRate)
            } else { nil }
            guard ticket == generation, !Task.isCancelled else { return }
            frameStep = (fps ?? 0) > 1 ? 1.0 / Double(fps!) : 1.0 / 30.0
            playbackPoints = intervals
            let item = AVPlayerItem(asset: composition)
            item.preferredForwardBufferDuration = 3
            statusObserver = item.observe(\.status, options: [.new]) { [weak self] item, _ in
                if item.status == .failed {
                    Task { @MainActor [weak self] in self?.error = item.error?.localizedDescription ?? "Video playback failed." }
                }
            }
            player.replaceCurrentItem(with: item)
            let pending = pendingSeek; pendingSeek = nil; loading = false
            seek(pending?.time ?? destination, autoplay: pending?.autoplay ?? resume)
        } catch is CancellationError { }
        catch { if ticket == generation { self.error = error.localizedDescription; pendingSeek = nil; loading = false } }
    }
    /// exact: false while scrubbing, so each drag step decodes from a nearby keyframe.
    func seek(_ time: Double, autoplay: Bool? = nil, exact: Bool = true, reveal: Bool = true) {
        guard time.isFinite else { return }
        seekGeneration += 1; let ticket = seekGeneration
        let source = min(total, max(0, time))
        if loading { if reveal { window.reveal(source, total: total) }; pendingSeek = (source, autoplay); sourceTime = source; return }
        let target = pointOnly && !editing ? PointMath.playbackTime(at: source, points: playbackPoints) : source
        // In Points Only a time in a gap lands at the next point; keep that on screen. A drag step
        // reveals the time under the pointer, so the window does not jump while scrubbing.
        let landed = pointOnly && !editing ? PointMath.landedTime(at: source, points: playbackPoints) : source
        if reveal { window.reveal(exact ? landed : source, total: total) }
        let resume = autoplay ?? playing
        if !resume { player.pause(); playing = false }
        let tolerance = exact ? CMTime.zero : CMTime(seconds: 0.5, preferredTimescale: 600)
        player.seek(to: CMTime(seconds: target, preferredTimescale: 60000), toleranceBefore: tolerance, toleranceAfter: tolerance) { [weak self] finished in
            Task { @MainActor [weak self] in
                guard let self, ticket == self.seekGeneration else { return }
                if finished && resume { self.player.play() }
            }
        }
        sourceTime = source
    }
    /// A click on a point's timeline bar selects it, the same as its card; a double-click also opens Edit Points.
    /// A click off every bar keeps the selection, so a trim can scrub past the point.
    func clickTimeline(point index: Int?, clicks: Int) {
        guard let index, points.indices.contains(index), !saving else { return }
        selected = index
        if clicks >= 2, !editing, !loading, exportProgress == nil { enterEdit() }
    }
    /// The +/- buttons: keep the playhead in place when it is on screen, else the middle.
    func zoomTimeline(by factor: Double) {
        let at = window.fraction(of: sourceTime, total: total)
        window.zoom(by: factor, anchor: (0...1).contains(at) ? at : 0.5, total: total)
    }
    func togglePlay() {
        seekGeneration += 1
        if player.rate > 0 { player.pause(); playing = false }
        else {
            if let item = player.currentItem, player.currentTime() >= item.duration {
                seek(pointOnly && !editing ? points.first?.start ?? 0 : 0, autoplay: true)  // full timeline restarts at 0:00
            }
            else { player.play() }
            playing = true
        }
    }
    func jump(_ index: Int) { guard points.indices.contains(index) else { return }; selected = index; seek(points[index].start) }
    func stepTime(by delta: Double) {
        guard !loading, !isDraggingHandle else { return }
        let usePointsOnly = pointOnly && !editing
        let next = PointMath.steppedSourceTime(
            from: sourceTime,
            by: delta,
            points: playbackPoints,
            pointOnly: usePointsOnly,
            duration: total
        )
        seek(next, autoplay: false, exact: true)
        if !editing, let index = points.firstIndex(where: { next >= $0.start && next < $0.end }) {
            selected = index
        }
    }
    func changeMode() { buildTask?.cancel(); buildTask = Task { await rebuild() } }
    func enterEdit() {
        player.pause(); playing = false; undoStack = []; activeDragHit = nil; activeDragSnapshot = nil; editing = true; changeMode()
    }
    func discardEdit() {
        guard !isDraggingHandle else { return }
        points = savedPoints; undoStack = []; activeDragHit = nil; activeDragSnapshot = nil
        selected = min(selected, max(0, points.count - 1)); editing = false; changeMode()
    }
    func saveEdit() async {
        guard !isDraggingHandle else { return }
        saving = true; defer { saving = false }
        do {
            let valid = try PointMath.validate(points, duration: total)
            let response = try await backend.save(valid, id: match.id)
            points = response.segments; savedPoints = points; edited = response.edited; selectedForExport = []
            undoStack = []; activeDragHit = nil; activeDragSnapshot = nil
            editing = false; await rebuild(); notice = "Point edits saved"
        } catch { self.error = error.localizedDescription }
    }
    func reset() async {
        guard !isDraggingHandle else { return }
        saving = true; defer { saving = false }
        do {
            let response = try await backend.reset(match.id)
            points = response.segments; savedPoints = points; edited = false; editing = false; selectedForExport = []
            undoStack = []; activeDragHit = nil; activeDragSnapshot = nil
            selected = 0; await rebuild(); notice = "Restored model predictions"
        } catch { self.error = error.localizedDescription }
    }
    private func pushUndo(_ snapshot: [Point]? = nil) {
        let state = snapshot ?? points
        guard undoStack.last != state else { return }
        undoStack.append(state)
        if undoStack.count > 200 { undoStack.removeFirst(undoStack.count - 200) }
    }
    func undo() {
        guard canUndo, let previous = undoStack.popLast() else { return }
        points = previous
        selected = min(selected, max(0, points.count - 1))
        selectedForExport = []
    }
    func beginHandleDrag(_ hit: TimelineWindow.HandleHit) {
        guard editing, !saving, points.indices.contains(hit.index) else { return }
        activeDragHit = hit
        activeDragSnapshot = points
        selected = hit.index
        let edgeTime = hit.edge == .start ? points[hit.index].start : points[hit.index].end
        seek(edgeTime, autoplay: false, exact: false, reveal: false)
    }
    func cancelHandleDrag() {
        activeDragHit = nil
        activeDragSnapshot = nil
        if points.indices.contains(selected) {
            seek(sourceTime, autoplay: false, exact: true, reveal: false)
        }
    }
    func updateHandleDrag(_ hit: TimelineWindow.HandleHit, to time: Double, done: Bool) {
        guard editing, !saving, activeDragHit == hit, points.indices.contains(hit.index) else {
            activeDragHit = nil
            activeDragSnapshot = nil
            return
        }
        points = PointMath.trim(points, index: hit.index, edge: hit.edge, to: time, duration: total)
        let clamped = hit.edge == .start ? points[hit.index].start : points[hit.index].end
        seek(clamped, autoplay: false, exact: done, reveal: false)
        if done {
            if let snap = activeDragSnapshot, snap != points { pushUndo(snap) }
            activeDragHit = nil
            activeDragSnapshot = nil
        }
    }
    func setBoundary(start: Bool, to value: Double) {
        guard editing, !saving, !isDraggingHandle, points.indices.contains(selected), value.isFinite else { return }
        let updated = PointMath.trim(points, index: selected, edge: start ? .start : .end, to: value, duration: total)
        guard updated != points else { return }
        pushUndo()
        points = updated
    }
    func trim(start: Bool) {
        setBoundary(start: start, to: sourceTime)
    }
    func nudgeBoundary(start: Bool, by delta: Double) {
        guard editing, !saving, !isDraggingHandle, let point = currentPoint else { return }
        let target = (start ? point.start : point.end) + delta
        let updated = PointMath.trim(points, index: selected, edge: start ? .start : .end, to: target, duration: total)
        guard updated != points else { return }
        pushUndo()
        points = updated
        let clamped = start ? points[selected].start : points[selected].end
        seek(clamped, autoplay: false, exact: true)
    }
    func splitPoint() {
        guard canSplit, let split = PointMath.split(points, index: selected, at: sourceTime) else { return }
        pushUndo()
        points = split
        selected = min(selected + 1, points.count - 1)
        selectedForExport = []
    }
    func mergeNextPoint() {
        guard canMergeNext, let merged = PointMath.mergeWithNext(points, index: selected) else { return }
        pushUndo()
        points = merged
        selectedForExport = []
    }
    func addPoint() {
        guard !saving, !isDraggingHandle else { return }
        let start = max(0, min(sourceTime, total - PointMath.minimumDuration))
        guard !points.contains(where: { start >= $0.start && start < $0.end }) else { error = "There is already a point here."; return }
        pushUndo()
        let next = points.first { $0.start > start }?.start ?? total
        points.append(Point(start: start, end: min(start + 8, next)))
        points.sort { $0.start < $1.start }; selected = points.firstIndex { $0.start == start } ?? 0
        selectedForExport = []  // highlight picks are indices; an insert shifts them
    }
    func deletePoint() {
        guard !saving, !isDraggingHandle, points.indices.contains(selected) else { return }
        pushUndo()
        points.remove(at: selected); selected = min(selected, max(0, points.count - 1)); selectedForExport = []
    }
    /// Handles single-key and arrow shortcuts on the main viewer window when no text field, sheet, or modal dialog has focus.
    func handleKeyDown(_ event: NSEvent) -> Bool {
        guard let window = event.window,
              window.identifier?.rawValue == "main",
              window.isKeyWindow,
              window.attachedSheet == nil,
              NSApp.modalWindow == nil,
              !(window.firstResponder is NSText) else { return false }
        guard !loading, !isDraggingHandle, exportProgress == nil else { return false }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            .subtracting([.numericPad, .function, .capsLock])
        if flags == .command, event.charactersIgnoringModifiers?.lowercased() == "z" {
            guard canUndo else { return false }
            undo(); return true
        }
        if event.keyCode == 123 || event.keyCode == 124 {
            let dir = event.keyCode == 123 ? -1.0 : 1.0
            if flags.isEmpty { stepTime(by: dir * frameStep); return true }
            if flags == .shift { stepTime(by: dir * 0.5); return true }
            return false
        }
        guard editing, !saving, flags.isEmpty else { return false }
        if event.keyCode == 51 || event.keyCode == 117 {
            guard currentPoint != nil else { return false }
            deletePoint(); return true
        }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "[": trim(start: true); return true
        case "]": trim(start: false); return true
        case "s": if canSplit { splitPoint() }; return true
        case "m": if canMergeNext { mergeNextPoint() }; return true
        default: return false
        }
    }
    func exportCSV() {
        let panel = NSSavePanel(); panel.nameFieldStringValue = "\(name)_points.csv"; panel.allowedContentTypes = [.commaSeparatedText]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let text = "start_time,end_time\n" + points.map { String(format: "%.3f,%.3f", $0.start, $0.end) }.joined(separator: "\n") + "\n"
            try text.write(to: url, atomically: true, encoding: .utf8); notice = "CSV saved"
        } catch { self.error = error.localizedDescription }
    }
    func exportVideo(selectedOnly: Bool = false, individual: Bool = false) {
        guard exportTask == nil else { return }
        let chosen = selectedOnly ? points.enumerated().filter { selectedForExport.contains($0.offset) }.map(\.element) : points
        guard !chosen.isEmpty else { error = "Select at least one point."; return }
        let destination: URL
        if individual {
            let panel = NSOpenPanel(); panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true; panel.prompt = "Export points here"
            guard panel.runModal() == .OK, let url = panel.url else { return }; destination = url
        } else {
            let panel = NSSavePanel(); panel.allowedContentTypes = [.mpeg4Movie]; panel.nameFieldStringValue = "\(name)_\(selectedOnly ? "highlight" : "points").mp4"
            guard panel.runModal() == .OK, let url = panel.url else { return }; destination = url
        }
        exportProgress = 0; exportLabel = "Exporting video"
        exportTask = Task {
            do {
                if individual {
                    let staging = destination.appendingPathComponent(".rallyclip-\(UUID().uuidString)")
                    try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
                    defer { try? FileManager.default.removeItem(at: staging) }
                    for (index, point) in chosen.enumerated() {
                        exportLabel = "Exporting point \(index + 1) of \(chosen.count)"
                        try await exporter.export(sources: sources, points: [point], to: staging.appendingPathComponent(String(format: "point_%03d.mp4", index + 1))) { [weak self] progress in
                            Task { @MainActor [weak self] in self?.exportProgress = (Double(index) + progress) / Double(chosen.count) }
                        }
                    }
                    try Task.checkCancellation()
                    let output = destination.appendingPathComponent("RallyClip points \(UUID().uuidString.prefix(8))")
                    try FileManager.default.moveItem(at: staging, to: output)
                    NSWorkspace.shared.activateFileViewerSelecting([output])
                } else {
                    try await exporter.export(sources: sources, points: chosen, to: destination) { [weak self] progress in
                        Task { @MainActor [weak self] in self?.exportProgress = progress }
                    }
                    NSWorkspace.shared.activateFileViewerSelecting([destination])
                }
                notice = "Export complete"
            } catch is CancellationError { notice = "Export cancelled" }
            catch { self.error = error.localizedDescription }
            exportProgress = nil; exportTask = nil
        }
    }
    func cancelExport() { exportTask?.cancel(); Task { await exporter.cancel() } }
    func close() {
        generation += 1; seekGeneration += 1; buildTask?.cancel(); player.pause(); player.replaceCurrentItem(with: nil)
        activeDragHit = nil; activeDragSnapshot = nil
        if let observer { player.removeTimeObserver(observer); self.observer = nil }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver); self.endObserver = nil }
        if let keyMonitor { NSEvent.removeMonitor(keyMonitor); self.keyMonitor = nil }
        statusObserver = nil
        cancelExport()
    }
}
