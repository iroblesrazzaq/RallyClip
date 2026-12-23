import AVFoundation
import CoreVideo
import VideoToolbox
import XCTest
@testable import RallyClipKit

final class CompositionTests: XCTestCase {
    func clip(at url: URL, color: UInt8, transform: CGAffineTransform = .identity, frameRate: Int32 = 30) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 48
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 64, kCVPixelBufferHeightKey as String: 48
        ])
        input.transform = transform
        writer.add(input); XCTAssertTrue(writer.startWriting()); writer.startSession(atSourceTime: .zero)
        for index in 0..<(2 * Int(frameRate)) {
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
            var buffer: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(nil, 64, 48, kCVPixelFormatType_32BGRA, nil, &buffer), kCVReturnSuccess)
            let pixel = try XCTUnwrap(buffer)
            CVPixelBufferLockBaseAddress(pixel, [])
            memset(CVPixelBufferGetBaseAddress(pixel), Int32(color), CVPixelBufferGetDataSize(pixel))
            CVPixelBufferUnlockBaseAddress(pixel, [])
            XCTAssertTrue(adaptor.append(pixel, withPresentationTime: CMTime(value: Int64(index), timescale: frameRate)))
        }
        input.markAsFinished(); await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed, "\(String(describing: writer.error))")
    }

    func testPointCrossingCameraBoundaryHasContinuousTimeline() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4"), b = root.appendingPathComponent("b.mp4")
        try await clip(at: a, color: 50); try await clip(at: b, color: 200)
        let sources = [Source(path: a.path, start: 0, duration: 2), Source(path: b.path, start: 2, duration: 2)]
        let points = [Point(start: 1.5, end: 2.5), Point(start: 3, end: 3.5)]
        let composition = try await CompositionBuilder.build(sources: sources, points: points)
        XCTAssertEqual(composition.duration.seconds, 1.5, accuracy: 0.002)
        let track = try XCTUnwrap(composition.tracks(withMediaType: .video).first)
        XCTAssertEqual(track.segments.filter { !$0.isEmpty }.count, 3)
        let export = root.appendingPathComponent("output.mp4")
        try await VideoExporter().export(sources: sources, points: points, to: export) { _ in }
        let asset = AVURLAsset(url: export)
        let duration = try await asset.load(.duration)
        XCTAssertEqual(duration.seconds, 1.5, accuracy: 0.05)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let formats = try await XCTUnwrap(tracks.first).load(.formatDescriptions)
        XCTAssertEqual(formats.first?.mediaSubType.rawValue, kCMVideoCodecType_H264)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.requestedTimeToleranceBefore = .zero; generator.requestedTimeToleranceAfter = .zero
        let first = try await generator.image(at: CMTime(seconds: 0.2, preferredTimescale: 600)).image
        let second = try await generator.image(at: CMTime(seconds: 0.8, preferredTimescale: 600)).image
        func brightness(_ image: CGImage) -> Double {
            var bytes = [UInt8](repeating: 0, count: 4)
            let context = CGContext(data: &bytes, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
                                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            context.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 1))
            return Double(bytes[0])
        }
        XCTAssertGreaterThan(brightness(second) - brightness(first), 100, "Export must cross to the second original clip")
        // Re-export onto the existing file: the new cut replaces it and no staging file is left.
        try await VideoExporter().export(sources: sources, points: [points[0]], to: export) { _ in }
        let replaced = try await AVURLAsset(url: export).load(.duration)
        XCTAssertEqual(replaced.seconds, 1.0, accuracy: 0.05)
        let left = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { $0.hasPrefix(".rallyclip-") }
        XCTAssertEqual(left, [])
    }

    func testHighFrameRateExportUsesHEVC() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let input = root.appendingPathComponent("60fps.mp4")
        try await clip(at: input, color: 50, frameRate: 60)
        let output = root.appendingPathComponent("export.mp4")
        let source = Source(path: input.path, start: 0, duration: 2)
        try await VideoExporter().export(sources: [source], points: [Point(start: 0.25, end: 1.25)], to: output) { _ in }

        let asset = AVURLAsset(url: output)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let (formats, frameRate) = try await track.load(.formatDescriptions, .nominalFrameRate)
        XCTAssertEqual(formats.first?.mediaSubType.rawValue, kCMVideoCodecType_HEVC)
        XCTAssertEqual(frameRate, 60, accuracy: 1)
    }

    func testHDRExportUsesHEVCAndPreservesColorMetadata() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let input = root.appendingPathComponent("30fps-hlg.mp4")
        let writer = try AVAssetWriter(outputURL: input, fileType: .mp4)
        let inputWriter = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: 128,
            AVVideoHeightKey: 96,
            AVVideoCompressionPropertiesKey: [
                AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel
            ],
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_2100_HLG,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020
            ]
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inputWriter, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            kCVPixelBufferWidthKey as String: 128,
            kCVPixelBufferHeightKey as String: 96
        ])
        writer.add(inputWriter)
        XCTAssertTrue(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for index in 0..<60 {
            while !inputWriter.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
            var buffer: CVPixelBuffer?
            let pool = try XCTUnwrap(adaptor.pixelBufferPool)
            XCTAssertEqual(CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer), kCVReturnSuccess)
            let pixel = try XCTUnwrap(buffer)
            CVBufferSetAttachment(pixel, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
            CVBufferSetAttachment(pixel, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_2100_HLG, .shouldPropagate)
            CVBufferSetAttachment(pixel, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
            CVPixelBufferLockBaseAddress(pixel, [])
            for plane in 0..<CVPixelBufferGetPlaneCount(pixel) {
                if let base = CVPixelBufferGetBaseAddressOfPlane(pixel, plane) {
                    memset(base, 64, CVPixelBufferGetBytesPerRowOfPlane(pixel, plane) * CVPixelBufferGetHeightOfPlane(pixel, plane))
                }
            }
            CVPixelBufferUnlockBaseAddress(pixel, [])
            XCTAssertTrue(adaptor.append(pixel, withPresentationTime: CMTime(value: Int64(index), timescale: 30)))
        }
        inputWriter.markAsFinished()
        await writer.finishWriting()
        XCTAssertEqual(writer.status, .completed, "\(String(describing: writer.error))")

        // Guard that the fixture triggers the HDR branch rather than the >30.5 fps branch.
        let srcTracks = try await AVURLAsset(url: input).loadTracks(withMediaType: .video)
        let srcTrack = try XCTUnwrap(srcTracks.first)
        let (srcChars, srcFPS) = try await srcTrack.load(.mediaCharacteristics, .nominalFrameRate)
        XCTAssertTrue(srcChars.contains(.containsHDRVideo))
        XCTAssertLessThanOrEqual(srcFPS, 30.5)

        let output = root.appendingPathComponent("export-hdr.mp4")
        let source = Source(path: input.path, start: 0, duration: 2)
        try await VideoExporter().export(sources: [source], points: [Point(start: 0.25, end: 1.25)], to: output) { _ in }

        let outAsset = AVURLAsset(url: output)
        let outTracks = try await outAsset.loadTracks(withMediaType: .video)
        let outTrack = try XCTUnwrap(outTracks.first)
        let (formats, outChars, outFPS) = try await outTrack.load(.formatDescriptions, .mediaCharacteristics, .nominalFrameRate)
        let format = try XCTUnwrap(formats.first)
        XCTAssertEqual(format.mediaSubType.rawValue, kCMVideoCodecType_HEVC)
        XCTAssertTrue(outChars.contains(.containsHDRVideo))
        XCTAssertEqual(outFPS, 30, accuracy: 1)
        XCTAssertEqual(
            CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_ColorPrimaries) as? String,
            kCMFormatDescriptionColorPrimaries_ITU_R_2020 as String
        )
        XCTAssertEqual(
            CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String,
            kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG as String
        )
        let atoms = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms) as? [String: Data]
        let hvcC = try XCTUnwrap(atoms?["hvcC"])
        XCTAssertGreaterThan(hvcC.count, 18)
        XCTAssertEqual(Int(hvcC[17] & 0x07) + 8, 10, "HDR export must preserve 10-bit luma depth")
    }

    func testOnlyClipsThePointsTouchAreOpened() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4")
        try await clip(at: a, color: 50)
        // The second clip does not exist, so opening it would throw "Reconnect the original footage".
        let sources = [Source(path: a.path, start: 0, duration: 2),
                       Source(path: root.appendingPathComponent("never-opened.mp4").path, start: 2, duration: 2)]
        let composition = try await CompositionBuilder.build(sources: sources, points: [Point(start: 0.5, end: 1.5)])
        XCTAssertEqual(composition.duration.seconds, 1, accuracy: 0.002)
    }

    func testClipsWithDifferentRotationsAreRejected() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4"), b = root.appendingPathComponent("b.mp4")
        let upsideDown = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: 64, ty: 48)  // same frame size
        try await clip(at: a, color: 50); try await clip(at: b, color: 200, transform: upsideDown)
        let sources = [Source(path: a.path, start: 0, duration: 2), Source(path: b.path, start: 2, duration: 2)]
        do {
            _ = try await CompositionBuilder.build(sources: sources, points: [Point(start: 1.5, end: 2.5)])
            XCTFail("Mixed rotations must not build one timeline")
        } catch { XCTAssertTrue("\(error)".contains("different rotations"), "\(error)") }
        // Clips that share one rotation keep it on the timeline.
        let c = root.appendingPathComponent("c.mp4")
        try await clip(at: c, color: 50, transform: upsideDown)
        let same = [Source(path: c.path, start: 0, duration: 2), sources[1]]
        let composition = try await CompositionBuilder.build(sources: same, points: [Point(start: 1.5, end: 2.5)])
        let track = try XCTUnwrap(composition.tracks(withMediaType: .video).first)
        XCTAssertEqual(track.preferredTransform, upsideDown)
    }

    func testPointEndingJustPastTheFootageStillBuilds() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4")
        try await clip(at: a, color: 50)
        // validate accepts an end up to 0.05 s past the footage; playback must accept it too.
        // With these values the unclipped gap is 0.05000000000000004 in Double, so it fails the coverage check.
        let composition = try await CompositionBuilder.build(sources: [Source(path: a.path, start: 0, duration: 1)],
                                                             points: [Point(start: 0.5, end: 1.05)])
        XCTAssertEqual(composition.duration.seconds, 0.5, accuracy: 0.002)
    }

    func testDeclaredDurationLongerThanTheVideoTrackStillPlays() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4"), b = root.appendingPathComponent("b.mp4")
        try await clip(at: a, color: 50); try await clip(at: b, color: 200)
        // sources.json can round a clip a few frames past its 2 s video track.
        let sources = [Source(path: a.path, start: 0, duration: 2.03), Source(path: b.path, start: 2.03, duration: 2)]
        let composition = try await CompositionBuilder.build(sources: sources, points: [Point(start: 1.5, end: 2.5)])
        XCTAssertEqual(composition.duration.seconds, 1.0, accuracy: 0.05)
        let track = try XCTUnwrap(composition.tracks(withMediaType: .video).first)
        XCTAssertLessThanOrEqual(CMTimeRangeGetEnd(track.timeRange).seconds, composition.duration.seconds + 0.001)
    }

    func testMissingFootageAndUncoveredIntervalsFail() async throws {
        do {
            _ = try await CompositionBuilder.build(sources: [Source(path: "/missing.mp4", start: 0, duration: 2)], points: [Point(start: 0, end: 1)])
            XCTFail("Missing sources must not produce a silent empty composition")
        } catch { XCTAssertTrue(error.localizedDescription.contains("Reconnect")) }

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a.mp4"), b = root.appendingPathComponent("b.mp4")
        try await clip(at: a, color: 50); try await clip(at: b, color: 200)
        // A 2 s gap between the clips: the point is 3 s long but only 1 s is on disk.
        let gapped = [Source(path: a.path, start: 0, duration: 2), Source(path: b.path, start: 4, duration: 2)]
        do {
            _ = try await CompositionBuilder.build(sources: gapped, points: [Point(start: 1.5, end: 4.5)])
            XCTFail("A point the clips do not cover must not produce a shorter composition")
        } catch { XCTAssertTrue(error.localizedDescription.contains("do not cover")) }
    }

    /// One 60 fps clip, an existing file at the destination, and an exporter that wraps its session.
    func stallSetup(limit: Duration, wrap: @escaping @Sendable (AVAssetExportSession) -> any ExportRun) async throws
        -> (root: URL, source: Source, output: URL, exporter: VideoExporter) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let input = root.appendingPathComponent("60fps.mp4")
        try await clip(at: input, color: 50, frameRate: 60)
        let output = root.appendingPathComponent("export.mp4")
        try Data("keep".utf8).write(to: output)
        return (root, Source(path: input.path, start: 0, duration: 2), output, VideoExporter(stallLimit: limit, wrap: wrap))
    }

    func stagingLeft(in root: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: root.path).filter { $0.hasPrefix(".rallyclip-") }
    }

    func testStallTwiceGivesTheErrorWithoutWaitingForTheSessionsAndCleansUp() async throws {
        let calls = Counter()
        let setup = try await stallSetup(limit: .milliseconds(600)) { calls.next(); return StuckRun($0) }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let started = ContinuousClock.now
        do {
            try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
            XCTFail("An export that stalls twice must fail")
        } catch { XCTAssertTrue(error.localizedDescription.contains("stopped making progress"), "\(error)") }
        XCTAssertEqual(calls.value, 2, "One retry, then the error")
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(10))
        XCTAssertEqual(try Data(contentsOf: setup.output), Data("keep".utf8), "An existing file must not be touched")
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }

    func testStallThenRetrySucceeds() async throws {
        let calls = Counter()
        let setup = try await stallSetup(limit: .milliseconds(600)) { calls.next() == 1 ? StuckRun($0) as any ExportRun : $0 }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
        XCTAssertEqual(calls.value, 2)
        let duration = try await AVURLAsset(url: setup.output).load(.duration)
        XCTAssertEqual(duration.seconds, 1.0, accuracy: 0.05)
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }

    func testLateFirstSessionDoesNoHarmToTheRetry() async throws {
        let calls = Counter()
        let setup = try await stallSetup(limit: .milliseconds(600)) { calls.next() == 1 ? LateRun($0) as any ExportRun : $0 }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
        try await Task.sleep(for: .seconds(2.5))  // the first session writes its file late, then returns
        XCTAssertEqual(calls.value, 2)
        let duration = try await AVURLAsset(url: setup.output).load(.duration)
        XCTAssertEqual(duration.seconds, 1.0, accuracy: 0.05)
        XCTAssertEqual(try stagingLeft(in: setup.root), [], "What the late session wrote is removed")
    }

    func testOtherErrorIsNotRetried() async throws {
        let calls = Counter()
        let setup = try await stallSetup(limit: .milliseconds(600)) { calls.next(); return FailingRun($0) }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        do {
            try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
            XCTFail("A failed export must throw")
        } catch { XCTAssertFalse(error.localizedDescription.contains("stopped making progress"), "\(error)") }
        XCTAssertEqual(calls.value, 1)
        XCTAssertEqual(try Data(contentsOf: setup.output), Data("keep".utf8))
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }

    func testUserCancelDuringTheRetryEndsIt() async throws {
        let calls = Counter()
        let setup = try await stallSetup(limit: .milliseconds(600)) { calls.next() == 1 ? StuckRun($0) as any ExportRun : BusyRun($0) }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let task = Task {
            try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
        }
        while calls.value < 2 { try await Task.sleep(for: .milliseconds(50)) }
        try await Task.sleep(for: .milliseconds(300))
        let started = ContinuousClock.now
        task.cancel()
        do { try await task.value; XCTFail("A cancelled export must throw") } catch { XCTAssertTrue(error is CancellationError, "\(error)") }
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(5))
        XCTAssertEqual(calls.value, 2, "A cancel is not retried")
        XCTAssertEqual(try Data(contentsOf: setup.output), Data("keep".utf8))
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }

    func testNoProgressIsReportedAfterTheExportEnds() async throws {
        let reports = Counter()
        // Ends before the first 150 ms progress check, so any report comes after the end.
        try await ExportStall.run(QuickRun(), limit: .seconds(60)) { _ in reports.next() }
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(reports.value, 0, "A late report would leave the app showing an export in progress")
    }

    func testSlowExportThatKeepsProgressingIsNotStopped() async throws {
        let setup = try await stallSetup(limit: .seconds(1)) { SlowStartRun($0) }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let started = ContinuousClock.now
        try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
        XCTAssertGreaterThan(ContinuousClock.now - started, .seconds(2), "The export ran longer than the stall limit")
        let duration = try await AVURLAsset(url: setup.output).load(.duration)
        XCTAssertEqual(duration.seconds, 1.0, accuracy: 0.05)
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }

    func testUserCancelEndsAStuckExport() async throws {
        let setup = try await stallSetup(limit: .seconds(60)) { StuckRun($0) }
        defer { try? FileManager.default.removeItem(at: setup.root) }
        let task = Task {
            try await setup.exporter.export(sources: [setup.source], points: [Point(start: 0.25, end: 1.25)], to: setup.output) { _ in }
        }
        try await Task.sleep(for: .milliseconds(500))
        let started = ContinuousClock.now
        task.cancel()
        do { try await task.value; XCTFail("A cancelled export must throw") } catch { XCTAssertTrue(error is CancellationError, "\(error)") }
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(5))
        XCTAssertEqual(try Data(contentsOf: setup.output), Data("keep".utf8))
        XCTAssertEqual(try stagingLeft(in: setup.root), [])
    }
}

final class Counter: @unchecked Sendable {
    private let lock = NSLock(); private var count = 0
    var value: Int { lock.withLock { count } }
    @discardableResult func next() -> Int { lock.withLock { count += 1; return count } }
}

/// Stuck until cancelled, then writes its file late (after the retry has finished) and returns.
final class LateRun: ExportRun, @unchecked Sendable {
    let session: AVAssetExportSession
    private let cancelled = Counter()
    init(_ session: AVAssetExportSession) { self.session = session }
    var progress: Float { 0.3 }
    func export() async {
        while cancelled.value == 0 { try? await Task.sleep(for: .milliseconds(20)) }
        try? await Task.sleep(for: .seconds(1.5))
        if let url = session.outputURL {
            FileManager.default.createFile(atPath: url.path, contents: Data(repeating: 2, count: 1024))
            FileManager.default.createFile(atPath: url.path + ".sb-late", contents: Data(repeating: 2, count: 1024))
        }
    }
    func cancelExport() { cancelled.next() }
}

/// Ends at once without running the session, so the export fails with a non-stall error.
final class FailingRun: ExportRun, @unchecked Sendable {
    init(_ session: AVAssetExportSession) {}
    var progress: Float { 0 }
    func export() async {}
    func cancelExport() {}
}

/// Keeps reporting progress but never finishes and ignores cancel.
final class QuickRun: ExportRun, @unchecked Sendable {
    var progress: Float { 1 }
    func export() async { try? await Task.sleep(for: .milliseconds(20)) }
    func cancelExport() {}
}
final class BusyRun: ExportRun, @unchecked Sendable {
    private let ticks = Counter()
    init(_ session: AVAssetExportSession) {}
    var progress: Float { Float(ticks.next()) / 1_000_000 }
    func export() async { try? await Task.sleep(for: .seconds(3600)) }
    func cancelExport() {}
}

/// Starts writing like a real session, then never finishes and ignores cancel, as in the hang seen on 2026-12-22.
final class StuckRun: ExportRun, @unchecked Sendable {
    let session: AVAssetExportSession
    init(_ session: AVAssetExportSession) { self.session = session }
    var progress: Float { 0.3 }
    func export() async {
        if let url = session.outputURL {
            FileManager.default.createFile(atPath: url.path, contents: Data())
            FileManager.default.createFile(atPath: url.path + ".sb-test", contents: Data(repeating: 1, count: 1024))
        }
        try? await Task.sleep(for: .seconds(3600))
    }
    func cancelExport() {}
}

/// Reports small steps for 2.4 s, longer than the 1 s limit, then runs the real export.
final class SlowStartRun: ExportRun, @unchecked Sendable {
    let session: AVAssetExportSession
    private let lock = NSLock()
    private var warmup: Float = 0, forwarding = false
    init(_ session: AVAssetExportSession) { self.session = session }
    var progress: Float { lock.withLock { forwarding ? session.progress : warmup } }
    func export() async {
        for step in 1...12 {
            try? await Task.sleep(for: .milliseconds(200))
            lock.withLock { warmup = Float(step) / 100 }
        }
        lock.withLock { forwarding = true }
        await session.export()
    }
    func cancelExport() { session.cancelExport() }
}
