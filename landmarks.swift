// macOS optional diagnostic. Compare equal presentation times, never infer phonemes.
import Foundation
import AVFoundation
import Vision

func landmarks(_ image: CGImage) throws -> [Double] {
    let request = VNDetectFaceLandmarksRequest()
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    guard let faces = request.results, faces.count == 1,
          let marks = faces.first?.landmarks, let lips = marks.innerLips else { return [] }
    let box = faces[0].boundingBox
    var row = [Double]()
    for region in [marks.leftEye, marks.rightEye, marks.nose] {
        guard let points = region?.normalizedPoints, !points.isEmpty else { return [] }
        let x = points.map { $0.x }.reduce(0, +) / CGFloat(points.count)
        let y = points.map { $0.y }.reduce(0, +) / CGFloat(points.count)
        row += [Double(box.minX + x * box.width), Double(box.minY + y * box.height)]
    }
    let xs = lips.normalizedPoints.map { $0.x }
    let ys = lips.normalizedPoints.map { $0.y }
    guard let x0 = xs.min(), let x1 = xs.max(), x1 > x0,
          let y0 = ys.min(), let y1 = ys.max() else { return [] }
    let height = (y1 - y0) * box.height * CGFloat(image.height)
    let width = (x1 - x0) * box.width * CGFloat(image.width)
    row.append(Double(height / width))
    return row
}

let count = Int(CommandLine.arguments[1])!
var output = [[[Double]]]()
let sourceStart = Double(CommandLine.arguments[2])!
for (index, path) in CommandLine.arguments.dropFirst(3).enumerated() {
    let offset = CMTime(seconds: index == 0 ? sourceStart : 0, preferredTimescale: 60000)
    let generator = AVAssetImageGenerator(asset: AVURLAsset(url: URL(fileURLWithPath: path)))
    generator.appliesPreferredTrackTransform = true
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    var rows = [[Double]]()
    for i in 0..<count {
        let time = offset + CMTime(value: Int64(i), timescale: 25)
        let image = try generator.copyCGImage(at: time, actualTime: nil)
        rows.append(try landmarks(image))
    }
    output.append(rows)
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: output))
