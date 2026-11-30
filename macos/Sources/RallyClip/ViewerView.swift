import AppKit
import AVKit
import SwiftUI
import RallyClipKit

struct NativePlayer: NSViewRepresentable {
    let player: AVPlayer
    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.player = player; view.controlsStyle = .floating
        view.showsFullScreenToggleButton = true
        view.allowsPictureInPicturePlayback = true
        view.videoGravity = .resizeAspect
        view.setAccessibilityIdentifier("nativePlayer")
        return view
    }
    func updateNSView(_ view: AVPlayerView, context: Context) { view.player = player }
    static func dismantleNSView(_ view: AVPlayerView, coordinator: ()) { view.player = nil }
}

struct ViewerView: View {
    @EnvironmentObject var app: AppModel
    @StateObject private var vm: ViewerModel
    @State private var showReset = false
    /// The library's current copy, so a rename shows at once.
    let match: Match
    init(match: Match, backend: Backend) {
        self.match = match
        _vm = StateObject(wrappedValue: ViewerModel(match: match, backend: backend))
    }
    var body: some View {
        VStack(spacing: 0) {
            header.padding(20)
            Divider()
            HSplitView {
                VStack(spacing: 0) {
                    ZStack {
                        Color.black
                        NativePlayer(player: vm.player)
                        if vm.loading { ProgressView("Preparing playback…").padding(20).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12)) }
                    }.frame(minHeight: 260, maxHeight: .infinity)
                    transport.padding(14).background(.bar)
                    timeline.padding(16)
                    if vm.editing { editor.padding(.horizontal, 16).padding(.bottom, 16) }
                }.frame(minWidth: 550)
                pointList.frame(minWidth: 210, idealWidth: 245, maxWidth: 330)
            }
            if let progress = vm.exportProgress {
                Divider()
                HStack {
                    Text(vm.exportLabel).font(.callout)
                    ProgressView(value: progress).frame(maxWidth: 250)
                    Text("\(Int(progress * 100))%").monospacedDigit()
                    Spacer()
                    Button("Cancel") { vm.cancelExport() }
                }.padding(14)
            }
            if let notice = vm.notice {
                HStack { Image(systemName: "checkmark.circle.fill").foregroundStyle(.green); Text(notice); Spacer(); Button { vm.notice = nil } label: { Image(systemName: "xmark") }.buttonStyle(.plain) }
                    .font(.callout).padding(12).background(.quaternary)
            }
        }
        .task {
            app.canNavigate = {
                if vm.exportProgress != nil {
                    let alert = NSAlert(); alert.messageText = "Cancel the video export?"
                    alert.addButton(withTitle: "Cancel Export"); alert.addButton(withTitle: "Keep Exporting")
                    if alert.runModal() != .alertFirstButtonReturn { return false }
                    vm.cancelExport()
                }
                if vm.saving {  // the request would still save edits the user chose to discard
                    let alert = NSAlert(); alert.messageText = "Wait for the point edits to finish saving."
                    alert.runModal(); return false
                }
                if vm.hasChanges {
                    let alert = NSAlert(); alert.messageText = "Discard unsaved point edits?"
                    alert.addButton(withTitle: "Discard Edits"); alert.addButton(withTitle: "Keep Editing")
                    return alert.runModal() == .alertFirstButtonReturn
                }
                return true
            }
            await vm.load()
        }
        .onDisappear { vm.close(); app.canNavigate = nil }
        .onChange(of: match.name) { _, name in vm.name = name }
        .alert("RallyClip", isPresented: Binding(get: { vm.error != nil }, set: { if !$0 { vm.error = nil } })) {
            Button("OK", role: .cancel) { vm.error = nil }
        } message: { Text(vm.error ?? "") }
        .confirmationDialog("Restore the original model predictions?", isPresented: $showReset) {
            Button("Restore Original Points", role: .destructive) { Task { await vm.reset() } }
        } message: { Text("This discards your saved edits for this match.") }
    }
    var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(match.name).font(.title2.bold()).lineLimit(1)
                Text("\(vm.points.count) points · \(formatTime(vm.pointDuration)) of \(formatTime(vm.total))\(vm.edited ? " · Edited" : "")")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            if vm.editing {
                Button("Discard") { vm.discardEdit() }.disabled(vm.saving || vm.isDraggingHandle)
                Button(vm.saving ? "Saving…" : "Save Edits") { Task { await vm.saveEdit() } }
                    .buttonStyle(.borderedProminent).disabled(vm.saving || vm.isDraggingHandle).accessibilityIdentifier("saveEdits")
            } else {
                Button { vm.enterEdit() } label: { Label("Edit Points", systemImage: "slider.horizontal.3") }
                    .disabled(vm.loading || vm.exportProgress != nil).accessibilityIdentifier("editPoints")
                Menu {
                    Button("All Points — One Video…") { vm.exportVideo() }
                    Button("Selected Points — Highlight…") { vm.exportVideo(selectedOnly: true) }.disabled(vm.selectedForExport.isEmpty)
                    Button("Each Point — Separate Videos…") { vm.exportVideo(individual: true) }
                    Divider()
                    Button("Point Timestamps — CSV…") { vm.exportCSV() }
                } label: { Label("Export", systemImage: "square.and.arrow.up") }
                    .disabled(vm.loading || vm.exportProgress != nil).accessibilityIdentifier("exportMenu")
            }
        }
    }
    var transport: some View {
        HStack(spacing: 16) {
            Button { vm.jump(max(0, vm.selected - 1)) } label: { Image(systemName: "backward.end.fill") }.help("Previous point").accessibilityLabel("Previous point")
            Button { vm.seek(vm.sourceTime - 5) } label: { Image(systemName: "gobackward.5") }
            Button { vm.togglePlay() } label: { Image(systemName: vm.playing ? "pause.fill" : "play.fill").font(.title2).frame(width: 24) }
                .keyboardShortcut(.space, modifiers: []).accessibilityIdentifier("playPause")
            Button { vm.seek(vm.sourceTime + 5) } label: { Image(systemName: "goforward.5") }
            Button { vm.jump(min(vm.points.count - 1, vm.selected + 1)) } label: { Image(systemName: "forward.end.fill") }.help("Next point").accessibilityLabel("Next point")
            Text(formatTime(vm.sourceTime)).monospacedDigit().font(.callout)
            Spacer()
            Picker("Playback", selection: $vm.pointOnly) {
                Text("Points Only").tag(true); Text("Full Match").tag(false)
            }.pickerStyle(.segmented).labelsHidden().frame(width: 210).disabled(vm.editing)
                .onChange(of: vm.pointOnly) { _, _ in vm.changeMode() }
        }.buttonStyle(.plain).disabled(vm.loading)
    }
    var timeline: some View {
        let total = vm.total, shown = vm.window.visible(total: total), zoom = vm.window.zoom(total: total)
        return VStack(spacing: 10) {
            HStack {
                Text("MATCH TIMELINE").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Spacer()
                Button { vm.zoomTimeline(by: 0.5) } label: { Image(systemName: "minus.magnifyingglass") }
                    .buttonStyle(.plain).disabled(zoom <= 1.001).keyboardShortcut("-", modifiers: .command)
                    .help("Zoom out (⌘−). Pinch or ⌘-scroll on the timeline to zoom at the pointer.").accessibilityLabel("Zoom out")
                Text(String(format: zoom < 10 ? "%.1f×" : "%.0f×", zoom)).font(.caption).monospacedDigit().frame(minWidth: 40)
                Button { vm.zoomTimeline(by: 2) } label: { Image(systemName: "plus.magnifyingglass") }
                    .buttonStyle(.plain).disabled(zoom >= TimelineWindow.maxZoom(total: total) - 0.001).keyboardShortcut("=", modifiers: .command)
                    .help("Zoom in (⌘+). Pinch or ⌘-scroll on the timeline to zoom at the pointer.").accessibilityLabel("Zoom in")
            }
            GeometryReader { geo in
                let width = max(1, geo.size.width)
                ZStack {
                    TimelineCanvas(points: vm.points, selected: vm.selected, editing: vm.editing, time: vm.sourceTime, total: total, window: vm.window)
                    TimelineInput(
                        press: { x, clicks in
                            vm.clickTimeline(point: vm.window.pointIndex(atX: x, width: width, points: vm.points, total: total), clicks: clicks)
                        },
                        scrub: { x, done in vm.seek(vm.window.time(at: x / width, total: total), autoplay: false, exact: done) },
                        handleAt: { x in
                            guard vm.editing, !vm.saving else { return nil }
                            guard let hit = vm.window.handleHit(atX: x, width: width, points: vm.points, selected: vm.selected, total: total),
                                  vm.points.indices.contains(hit.index) else { return nil }
                            let edgeTime = hit.edge == .start ? vm.points[hit.index].start : vm.points[hit.index].end
                            let edgeX = CGFloat(vm.window.fraction(of: edgeTime, total: total)) * width
                            return (hit, edgeX)
                        },
                        beginHandle: { hit in vm.beginHandleDrag(hit) },
                        dragHandle: { hit, x, done in
                            vm.updateHandleDrag(hit, to: vm.window.time(at: x / width, total: total), done: done)
                        },
                        cancelHandle: { vm.cancelHandleDrag() },
                        zoom: { factor, x in vm.window.zoom(by: factor, anchor: x / width, total: total) },
                        pan: { dx in vm.window.pan(by: -dx / width * shown.span, total: total) })
                }
            }.frame(height: 48).help(vm.editing ? "Zoom in and drag a point's edges to trim, or click to select." : "Click a point to select it. Double-click to edit it.")
                .accessibilityElement().accessibilityLabel("Match timeline")
                .accessibilityValue("\(formatTime(vm.sourceTime)) of \(formatTime(total))")
            HStack { Text(timelineLabel(shown.start, span: shown.span)); Spacer(); Text(timelineLabel(shown.start + shown.span, span: shown.span)) }
                .font(.caption).monospacedDigit().foregroundStyle(.secondary)
        }
    }
    /// Tenths of a second once less than 20 s is on screen.
    func timelineLabel(_ seconds: Double, span: Double) -> String {
        span < 20 && seconds.isFinite ? TimelineWindow.fineLabel(seconds) : formatTime(seconds)
    }
    var pointList: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text("Points").font(.headline); Spacer(); Text("\(vm.selectedForExport.count) selected").font(.caption).foregroundStyle(.secondary) }.padding(14)
            Divider()
            List {
                ForEach(Array(vm.points.enumerated()), id: \.offset) { index, point in
                    HStack(spacing: 8) {
                        Toggle("Select point \(index + 1)", isOn: Binding(get: { vm.selectedForExport.contains(index) }, set: { if $0 { vm.selectedForExport.insert(index) } else { vm.selectedForExport.remove(index) } }))
                            .labelsHidden().toggleStyle(.checkbox).disabled(vm.editing)
                        Button { vm.jump(index) } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("Point \(index + 1)").fontWeight(index == vm.selected ? .bold : .regular)
                                    Text("\(formatTime(point.start)) – \(formatTime(point.end))").font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(String(format: "%.1fs", point.duration)).font(.caption).foregroundStyle(.secondary)
                            }.contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }.padding(.vertical, 4).listRowBackground(index == vm.selected ? Color.rallyGreen.opacity(0.16) : Color.clear)
                }
            }.listStyle(.plain)
            if vm.points.isEmpty { ContentUnavailableView("No points", systemImage: "tennisball", description: Text("Use Edit Points to add an interval.")) }
        }
    }
    var editor: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Edit point boundaries", systemImage: "scissors").font(.headline)
                Spacer()
                Button("Undo") { vm.undo() }.disabled(!vm.canUndo).help("Undo (⌘Z)")
                Button("Add at Playhead") { vm.addPoint() }
                Button("Split at Playhead") { vm.splitPoint() }.disabled(!vm.canSplit).help("Split selected point at the playhead (S)")
                Button("Merge Next") { vm.mergeNextPoint() }.disabled(!vm.canMergeNext).help("Merge selected point with the next point (M)")
                Button("Delete Point", role: .destructive) { vm.deletePoint() }.disabled(vm.currentPoint == nil).help("Delete selected point (⌫)")
            }
            if vm.currentPoint != nil {
                HStack(spacing: 8) {
                    Text("Start")
                    TextField("Start seconds", value: Binding(get: { vm.currentPoint?.start ?? 0 }, set: { vm.setBoundary(start: true, to: $0) }), format: .number.precision(.fractionLength(3)))
                        .frame(width: 90).textFieldStyle(.roundedBorder)
                    Button("−0.5s") { vm.nudgeBoundary(start: true, by: -0.5) }.controlSize(.small)
                    Button("+0.5s") { vm.nudgeBoundary(start: true, by: 0.5) }.controlSize(.small)
                    Button("Set [") { vm.trim(start: true) }.help("Set start to playhead ([)")
                    Spacer()
                    Text("End")
                    TextField("End seconds", value: Binding(get: { vm.currentPoint?.end ?? 0 }, set: { vm.setBoundary(start: false, to: $0) }), format: .number.precision(.fractionLength(3)))
                        .frame(width: 90).textFieldStyle(.roundedBorder)
                    Button("−0.5s") { vm.nudgeBoundary(start: false, by: -0.5) }.controlSize(.small)
                    Button("+0.5s") { vm.nudgeBoundary(start: false, by: 0.5) }.controlSize(.small)
                    Button("Set ]") { vm.trim(start: false) }.help("Set end to playhead (])")
                }.font(.callout)
            }
            HStack {
                Text("Zoom in and drag a point's edges to trim · ←/→ frame · ⇧←/⇧→ 0.5s · [ / ] trim · S split · M merge · ⌘Z undo").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Restore Original…") { showReset = true }.disabled(vm.saving || vm.isDraggingHandle)
            }
        }.padding(14).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
            .disabled(vm.saving || vm.isDraggingHandle)  // the save response replaces the points
    }
}

/// Draws only the part of the match on screen, so deep zoom costs no more than the full view.
private struct TimelineCanvas: View {
    let points: [Point]
    let selected: Int
    let editing: Bool
    let time: Double
    let total: Double
    let window: TimelineWindow
    var body: some View {
        Canvas { context, size in
            let shown = window.visible(total: total), bar = CGRect(x: 0, y: 0, width: size.width, height: 38)
            let x = { (t: Double) in CGFloat((t - shown.start) / shown.span) * size.width }
            context.fill(Path(roundedRect: bar, cornerRadius: 6), with: .color(.secondary.opacity(0.18)))
            for (index, point) in points.enumerated() where point.end >= shown.start && point.start <= shown.start + shown.span {
                let rawLeft = x(point.start), rawRight = x(point.end)
                let left = max(-4, rawLeft), right = min(size.width + 4, rawRight)
                let rect = CGRect(x: left, y: 7, width: max(TimelineWindow.minimumBar, right - left), height: 24)
                context.fill(Path(roundedRect: rect, cornerRadius: 3),
                             with: .color(index == selected ? .rallyGreen : .rallyGreen.opacity(0.4)))
                if editing, rawRight - rawLeft >= CGFloat(TimelineWindow.minimumHandleBarWidth) {
                    let active = index == selected
                    let gripWidth: CGFloat = active ? 3.5 : 2.0
                    let gripY: CGFloat = active ? 5 : 7
                    let gripHeight: CGFloat = active ? 28 : 24
                    let color: Color = active ? .white : .white.opacity(0.55)
                    if rawLeft >= -2 && rawLeft <= size.width + 2 {
                        let startGrip = CGRect(x: rawLeft - gripWidth / 2, y: gripY, width: gripWidth, height: gripHeight)
                        if active {
                            context.fill(Path(roundedRect: startGrip.insetBy(dx: -0.75, dy: -0.75), cornerRadius: 2), with: .color(.black.opacity(0.45)))
                        }
                        context.fill(Path(roundedRect: startGrip, cornerRadius: 1.5), with: .color(color))
                    }
                    if rawRight >= -2 && rawRight <= size.width + 2 {
                        let endGrip = CGRect(x: rawRight - gripWidth / 2, y: gripY, width: gripWidth, height: gripHeight)
                        if active {
                            context.fill(Path(roundedRect: endGrip.insetBy(dx: -0.75, dy: -0.75), cornerRadius: 2), with: .color(.black.opacity(0.45)))
                        }
                        context.fill(Path(roundedRect: endGrip, cornerRadius: 1.5), with: .color(color))
                    }
                }
            }
            if let head = window.playheadX(time, total: total, width: size.width).map({ CGFloat($0) }) {
                context.fill(Path(CGRect(x: head - 2, y: 0, width: 4, height: 38)), with: .color(.black.opacity(0.45)))
                context.fill(Path(CGRect(x: head - 1, y: 0, width: 2, height: 38)), with: .color(.rallyBall))
            }
            // Where the shown part sits in the whole match, once zoomed in.
            if shown.span < total {
                let track = CGRect(x: 0, y: 43, width: size.width, height: 4)
                context.fill(Path(roundedRect: track, cornerRadius: 2), with: .color(.secondary.opacity(0.15)))
                let thumb = CGRect(x: CGFloat(shown.start / total) * size.width, y: 43,
                                   width: max(6, CGFloat(shown.span / total) * size.width), height: 4)
                context.fill(Path(roundedRect: thumb, cornerRadius: 2), with: .color(.secondary.opacity(0.6)))
            }
        }
    }
}

/// Mouse, trackpad and wheel input for the timeline. SwiftUI has no scroll-wheel
/// or pointer-anchored pinch event on macOS 14, so an AppKit view takes them.
private struct TimelineInput: NSViewRepresentable {
    /// Mouse down at x, with the click count, before the scrub starts.
    var press: (CGFloat, Int) -> Void
    /// x in points; `done` on mouse up, for an exact seek.
    var scrub: (CGFloat, Bool) -> Void
    /// Returns a point boundary handle and its exact x position when zoomed enough in Edit Points.
    var handleAt: (CGFloat) -> (hit: TimelineWindow.HandleHit, edgeX: CGFloat)?
    var beginHandle: (TimelineWindow.HandleHit) -> Void
    var dragHandle: (TimelineWindow.HandleHit, CGFloat, Bool) -> Void
    var cancelHandle: () -> Void
    /// factor > 1 zooms in, at x.
    var zoom: (Double, CGFloat) -> Void
    /// Content moves right by dx points.
    var pan: (CGFloat) -> Void
    func makeNSView(context: Context) -> InputView { InputView() }
    func updateNSView(_ view: InputView, context: Context) {
        view.press = press; view.scrub = scrub
        view.handleAt = handleAt; view.beginHandle = beginHandle
        view.dragHandle = dragHandle; view.cancelHandle = cancelHandle
        view.zoom = zoom; view.pan = pan
    }

    final class InputView: NSView {
        var press: ((CGFloat, Int) -> Void)?
        var scrub: ((CGFloat, Bool) -> Void)?
        var handleAt: ((CGFloat) -> (hit: TimelineWindow.HandleHit, edgeX: CGFloat)?)?
        var beginHandle: ((TimelineWindow.HandleHit) -> Void)?
        var dragHandle: ((TimelineWindow.HandleHit, CGFloat, Bool) -> Void)?
        var cancelHandle: (() -> Void)?
        var zoom: ((Double, CGFloat) -> Void)?
        var pan: ((CGFloat) -> Void)?
        private var draggedHandle: (hit: TimelineWindow.HandleHit, grabOffset: CGFloat, didDrag: Bool)?
        private var tracking: NSTrackingArea?
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let tracking { removeTrackingArea(tracking) }
            let area = NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect], owner: self, userInfo: nil)
            addTrackingArea(area)
            tracking = area
        }
        private func x(_ event: NSEvent) -> CGFloat { min(bounds.width, max(0, convert(event.locationInWindow, from: nil).x)) }
        private func clampedX(_ raw: CGFloat) -> CGFloat { min(bounds.width, max(0, raw)) }
        private func refreshCursor(at pointX: CGFloat) {
            if draggedHandle != nil || handleAt?(pointX) != nil { NSCursor.resizeLeftRight.set() }
            else { NSCursor.arrow.set() }
        }
        override func mouseMoved(with event: NSEvent) { refreshCursor(at: x(event)) }
        override func mouseExited(with event: NSEvent) { if draggedHandle == nil { NSCursor.arrow.set() } }
        override func mouseDown(with event: NSEvent) {
            let at = x(event)
            if let target = handleAt?(at) {
                draggedHandle = (target.hit, target.edgeX - at, false)
                NSCursor.resizeLeftRight.set()
                beginHandle?(target.hit)
                return
            }
            draggedHandle = nil
            press?(at, event.clickCount)
            scrub?(at, false)
        }
        override func mouseDragged(with event: NSEvent) {
            let at = x(event)
            if var state = draggedHandle {
                state.didDrag = true
                draggedHandle = state
                NSCursor.resizeLeftRight.set()
                dragHandle?(state.hit, clampedX(at + state.grabOffset), false)
            } else {
                scrub?(at, false)
            }
        }
        override func mouseUp(with event: NSEvent) {
            let at = x(event)
            if let state = draggedHandle {
                draggedHandle = nil
                if state.didDrag { dragHandle?(state.hit, clampedX(at + state.grabOffset), true) }
                else { cancelHandle?() }
                refreshCursor(at: at)
            } else {
                scrub?(at, true)
                refreshCursor(at: at)
            }
        }
        override func magnify(with event: NSEvent) { zoom?(1 + event.magnification, x(event)) }
        override func scrollWheel(with event: NSEvent) {
            let dx = event.scrollingDeltaX, dy = event.scrollingDeltaY
            // A trackpad reports points; a mouse wheel reports lines.
            let scale: CGFloat = event.hasPreciseScrollingDeltas ? 1 : 12
            if event.modifierFlags.contains(.command) {
                zoom?(exp(Double(abs(dy) >= abs(dx) ? dy : dx) * scale * 0.008), x(event))
            } else if abs(dx) > abs(dy) {
                pan?(dx * scale)
            } else if !event.hasPreciseScrollingDeltas && dy != 0 {
                pan?(dy * scale)  // a plain wheel scrolls along the timeline
            } else {
                super.scrollWheel(with: event)
            }
        }
    }
}
