import XCTest
@testable import RallyClipKit

final class PointMathTests: XCTestCase {
    let points = [Point(start: 10, end: 15), Point(start: 40, end: 44)]
    func testSourceAndCompositionMappingAcrossGap() {
        XCTAssertEqual(PointMath.sourceTime(at: 4.9, points: points), 14.9, accuracy: 0.001)
        XCTAssertEqual(PointMath.sourceTime(at: 5, points: points), 40)
        XCTAssertEqual(PointMath.playbackTime(at: 42, points: points), 7)
        XCTAssertEqual(PointMath.playbackTime(at: 25, points: points), 5)
        XCTAssertEqual(PointMath.sourceTime(at: 20, points: points), 44)
    }
    func testAPointsOnlySeekIntoAGapLandsAtTheNextPoint() {
        let points = [Point(start: 0, end: 10), Point(start: 20, end: 30)]
        XCTAssertEqual(PointMath.landedTime(at: 15, points: points), 20)
        XCTAssertEqual(PointMath.landedTime(at: 25, points: points), 25)  // inside a point: no move
        XCTAssertEqual(PointMath.landedTime(at: 5, points: points), 5)
        XCTAssertEqual(PointMath.landedTime(at: 40, points: points), 30)  // after the last point
        // The window then reveals 20 s, so the playhead stays on screen.
        var window = TimelineWindow()
        window.zoom(by: 30, anchor: 0.5, total: 30)  // 1 s around 15 s
        window.reveal(PointMath.landedTime(at: 15, points: points), total: 30)
        XCTAssertNotNil(window.playheadX(20, total: 30, width: 500))
    }

    func testRejectInvalidEditsAndSortValidOnes() throws {
        XCTAssertEqual(try PointMath.validate(points.reversed(), duration: 50), points)
        for invalid in [[Point(start: .nan, end: 2)], [Point(start: 1, end: .infinity)],
                        [Point(start: -1, end: 2)], [Point(start: 2, end: 1)],
                        [Point(start: 0, end: 51)], [Point(start: 1, end: 5), Point(start: 4, end: 8)]] {
            XCTAssertThrowsError(try PointMath.validate(invalid, duration: 50))
        }
    }
    func testEmptyAndTouchingPoints() throws {
        XCTAssertEqual(PointMath.sourceTime(at: 3, points: []), 0)
        XCTAssertEqual(try PointMath.validate([Point(start: 0, end: 1), Point(start: 1, end: 2)], duration: 2).count, 2)
    }

    func testTrimClampsAgainstNeighborsMatchBoundsAndMinimumDuration() {
        let base = [Point(start: 5, end: 10), Point(start: 12, end: 18)]
        // Clamp against 0 and next neighbor.
        XCTAssertEqual(PointMath.trim(base, index: 0, edge: .start, to: -3, duration: 30)[0], Point(start: 0, end: 10))
        XCTAssertEqual(PointMath.trim(base, index: 0, edge: .end, to: 15, duration: 30)[0], Point(start: 5, end: 12))
        // Clamp against previous neighbor and match duration.
        XCTAssertEqual(PointMath.trim(base, index: 1, edge: .start, to: 8, duration: 30)[1], Point(start: 10, end: 18))
        XCTAssertEqual(PointMath.trim(base, index: 1, edge: .end, to: 45, duration: 30)[1], Point(start: 12, end: 30))
        // Enforce minimumDuration (0.1 s) when dragging past the opposite edge.
        let tinyStart = PointMath.trim(base, index: 0, edge: .start, to: 20, duration: 30)[0]
        XCTAssertEqual(tinyStart.start, 9.9, accuracy: 1e-9)
        let tinyEnd = PointMath.trim(base, index: 0, edge: .end, to: 1, duration: 30)[0]
        XCTAssertEqual(tinyEnd.end, 5.1, accuracy: 1e-9)
    }

    func testSplitAndMergeWithNext() throws {
        let base = [Point(start: 10, end: 20), Point(start: 25, end: 32)]
        // Reject splits outside or within minimumDuration of either boundary.
        XCTAssertNil(PointMath.split(base, index: 0, at: 10))
        XCTAssertNil(PointMath.split(base, index: 0, at: 10.05))
        XCTAssertNil(PointMath.split(base, index: 0, at: 19.95))
        XCTAssertNil(PointMath.split(base, index: 99, at: 15))

        let split = try XCTUnwrap(PointMath.split(base, index: 0, at: 14.5))
        XCTAssertEqual(split, [Point(start: 10, end: 14.5), Point(start: 14.5, end: 20), Point(start: 25, end: 32)])
        XCTAssertEqual(try PointMath.validate(split, duration: 40), split)

        // Merge brings them back together or joins across a gap.
        let rejoined = try XCTUnwrap(PointMath.mergeWithNext(split, index: 0))
        XCTAssertEqual(rejoined, base)
        let acrossGap = try XCTUnwrap(PointMath.mergeWithNext(base, index: 0))
        XCTAssertEqual(acrossGap, [Point(start: 10, end: 32)])
        XCTAssertNil(PointMath.mergeWithNext(acrossGap, index: 0))
    }

    func testSteppedSourceTimeCrossesCutsInPointsOnlyMode() {
        // Points [10, 15] and [40, 44]: stepping left from 40.0 in Points Only crosses the gap into 14.95.
        XCTAssertEqual(
            PointMath.steppedSourceTime(from: 40, by: -0.05, points: points, pointOnly: true, duration: 60),
            14.95,
            accuracy: 1e-9
        )
        // Stepping right across the end of point 1 lands inside point 2.
        XCTAssertEqual(
            PointMath.steppedSourceTime(from: 14.98, by: 0.05, points: points, pointOnly: true, duration: 60),
            40.03,
            accuracy: 1e-9
        )
        // Clamps at first point start and last point end in Points Only mode.
        XCTAssertEqual(PointMath.steppedSourceTime(from: 10, by: -1, points: points, pointOnly: true, duration: 60), 10)
        XCTAssertEqual(PointMath.steppedSourceTime(from: 44, by: 1, points: points, pointOnly: true, duration: 60), 44)
        // In Full Match / Edit mode, steps linearly across gaps within [0, duration].
        XCTAssertEqual(
            PointMath.steppedSourceTime(from: 40, by: -0.05, points: points, pointOnly: false, duration: 60),
            39.95,
            accuracy: 1e-9
        )
        XCTAssertEqual(PointMath.steppedSourceTime(from: 0.1, by: -1, points: points, pointOnly: false, duration: 60), 0)
    }
}
