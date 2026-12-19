// SPDX-License-Identifier: MIT

// Reaction-time fixture. A grid of buttons; one at a time becomes the target
// (title "GO", magenta fill). The fixture timestamps the moment it shows a
// target and the moment a click reaches a button, on CLOCK_MONOTONIC_RAW, and
// prints one JSON line per event. It is the independent oracle: the harness
// never tells it what the agent saw or did.
//
// Build: swiftc -O -swift-version 5 fixture_macos.swift -o reaction-fixture
// Protocol: prints {"event":"ready",...}, waits for a line on stdin, runs the
// trials, prints {"event":"done",...} and exits. Closing stdin ends it early.
//
// `--mode form` shows a small form instead (two text fields and a Submit
// button) for a task with several steps. It prints "ready", then one
// {"event":"submit","name":...,"city":...} with what the fields held when
// Submit was pressed, then "done". It then shows "Submitted" and stays up
// until stdin closes.

import AppKit
import Foundation

func nowNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) }

func emit(_ fields: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
    else { return }
    FileHandle.standardOutput.write(data + Data([0x0A]))
}

/// SplitMix64, so a seed reproduces the same cells and gaps.
struct Rng {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func below(_ n: Int) -> Int { Int(next() % UInt64(max(n, 1))) }
}

struct Options {
    var trials = 30
    var rows = 3
    var cols = 4
    var gapMinMs = 400
    var gapMaxMs = 1200
    var timeoutMs = 3000
    var seed: UInt64 = 1
    var floating = true
    var form = false

    init(_ args: [String]) {
        var i = 1
        func value() -> String {
            i += 1
            guard i < args.count else { fatalError("missing value for \(args[i - 1])") }
            return args[i]
        }
        while i < args.count {
            switch args[i] {
            case "--trials": trials = Int(value())!
            case "--rows": rows = Int(value())!
            case "--cols": cols = Int(value())!
            case "--gap-ms":
                gapMinMs = Int(value())!
                gapMaxMs = Int(value())!
            case "--timeout-ms": timeoutMs = Int(value())!
            case "--seed": seed = UInt64(value())!
            case "--level": floating = value() == "floating"
            case "--mode": form = value() == "form"
            default: fatalError("unknown argument \(args[i])")
            }
            i += 1
        }
        precondition(rows * cols >= 2 && gapMaxMs >= gapMinMs && trials > 0)
    }
}

/// A flat, layer-backed button: an AXButton whose title is its label, and a
/// solid fill a pixel reader can find. Clicks count in an inactive window.
final class Cell: NSButton {
    static let idle = NSColor(srgbRed: 0.16, green: 0.17, blue: 0.19, alpha: 1)
    static let target = NSColor(srgbRed: 1, green: 0, blue: 1, alpha: 1)
    var idleTitle = ""

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func show(_ text: String, _ fill: NSColor) {
        attributedTitle = NSAttributedString(
            string: text,
            attributes: [
                .foregroundColor: NSColor.white,
                .font: NSFont.systemFont(ofSize: 15, weight: .semibold),
            ])
        layer?.backgroundColor = fill.cgColor
    }
}

final class Fixture: NSObject, NSApplicationDelegate {
    let options: Options
    var rng: Rng
    var window: NSWindow!
    var cells: [Cell] = []
    var trial = 0
    var target: Int?
    var lastTarget = -1
    var generation = 0
    var hits = 0
    var falseClicks = 0
    var timeouts = 0
    var activity: NSObjectProtocol?

    init(_ options: Options) {
        self.options = options
        self.rng = Rng(state: options.seed)
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        // Timers and drawing must not be throttled while the window is in
        // the background.
        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .latencyCritical], reason: "reaction-time fixture")

        let cell = NSSize(width: 110, height: 70)
        let pad: CGFloat = 10
        let size = NSSize(
            width: CGFloat(options.cols) * (cell.width + pad) + pad,
            height: CGFloat(options.rows) * (cell.height + pad) + pad)
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let origin = NSPoint(x: screen.maxX - size.width - 40, y: screen.maxY - size.height - 80)
        window = NSWindow(
            contentRect: NSRect(origin: origin, size: size),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.title = "Reaction fixture"
        window.isReleasedWhenClosed = false
        if options.floating { window.level = .floating }
        let content = NSView(frame: NSRect(origin: .zero, size: size))
        content.wantsLayer = true
        content.layer?.backgroundColor = NSColor.black.cgColor
        window.contentView = content

        for row in 0..<options.rows {
            for col in 0..<options.cols {
                let index = row * options.cols + col
                let frame = NSRect(
                    x: pad + CGFloat(col) * (cell.width + pad),
                    y: size.height - CGFloat(row + 1) * (cell.height + pad),
                    width: cell.width, height: cell.height)
                let button = Cell(frame: frame)
                button.isBordered = false
                button.wantsLayer = true
                button.layer?.cornerRadius = 6
                button.tag = index
                button.idleTitle = "\(Character(UnicodeScalar(UInt8(65 + row))))\(col + 1)"
                button.setAccessibilityIdentifier("cell-\(index)")
                button.target = self
                button.action = #selector(clicked(_:))
                button.show(button.idleTitle, Cell.idle)
                content.addSubview(button)
                cells.append(button)
            }
        }
        // Show the window without taking focus from whoever is working.
        window.orderFrontRegardless()
        flush()
        emit([
            "event": "ready", "pid": Int(ProcessInfo.processInfo.processIdentifier),
            "window_id": window.windowNumber, "rows": options.rows, "cols": options.cols,
            "trials": options.trials, "clock": "CLOCK_MONOTONIC_RAW", "t_ns": nowNs(),
        ])

        Thread.detachNewThread { [weak self] in
            let started = readLine() != nil
            DispatchQueue.main.async {
                guard started, let self = self else { exit(0) }
                self.scheduleNext()
            }
            // The harness closing stdin (or dying) ends the fixture.
            while readLine() != nil {}
            exit(0)
        }
    }

    func flush() {
        window.displayIfNeeded()
        CATransaction.flush()
    }

    func scheduleNext() {
        guard trial < options.trials else {
            emit([
                "event": "done", "hits": hits, "false_clicks": falseClicks, "timeouts": timeouts,
                "t_ns": nowNs(),
            ])
            exit(0)
        }
        let gap = options.gapMinMs + rng.below(options.gapMaxMs - options.gapMinMs + 1)
        // Even a zero gap runs on a later turn of the run loop, so the click
        // that ended the previous trial returns to its sender first.
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(gap)) { self.showTarget() }
    }

    func showTarget() {
        // Never the same cell twice in a row: a reader can tell a new target
        // from a stale view of the last one.
        var index = rng.below(cells.count - 1)
        if index >= lastTarget && lastTarget >= 0 { index += 1 }
        let set = nowNs()
        cells[index].show("GO", Cell.target)
        flush()
        let shown = nowNs()
        target = index
        lastTarget = index
        generation += 1
        emit(["event": "shown", "trial": trial, "cell": index, "t_set_ns": set, "t_ns": shown])

        let armed = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(options.timeoutMs)) {
            guard self.generation == armed, let index = self.target else { return }
            self.timeouts += 1
            emit(["event": "timeout", "trial": self.trial, "cell": index, "t_ns": nowNs()])
            self.finishTrial(index)
        }
    }

    func finishTrial(_ index: Int) {
        cells[index].show(cells[index].idleTitle, Cell.idle)
        flush()
        target = nil
        generation += 1
        trial += 1
        scheduleNext()
    }

    @objc func clicked(_ sender: NSButton) {
        let at = nowNs()
        if let index = target, sender.tag == index {
            hits += 1
            emit(["event": "click", "trial": trial, "cell": index, "hit": true, "t_ns": at])
            finishTrial(index)
        } else {
            falseClicks += 1
            emit([
                "event": "click", "trial": target == nil ? -1 : trial, "cell": sender.tag,
                "hit": false, "t_ns": at,
            ])
        }
    }
}

/// The form task: two labelled text fields and a Submit button. What the
/// fields hold when Submit is pressed is the outcome the caller checks.
final class FormFixture: NSObject, NSApplicationDelegate {
    let options: Options
    var window: NSWindow!
    var fields: [String: NSTextField] = [:]
    let status = NSTextField(labelWithString: "")

    init(_ options: Options) { self.options = options }

    func applicationDidFinishLaunching(_ note: Notification) {
        let size = NSSize(width: 340, height: 150)
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let origin = NSPoint(x: screen.maxX - size.width - 40, y: screen.maxY - size.height - 80)
        window = NSWindow(
            contentRect: NSRect(origin: origin, size: size),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.title = "Form fixture"
        window.isReleasedWhenClosed = false
        if options.floating { window.level = .floating }
        let content = NSView(frame: NSRect(origin: .zero, size: size))
        window.contentView = content

        for (row, name) in ["Name", "City"].enumerated() {
            let y = size.height - CGFloat(row + 1) * 40
            let label = NSTextField(labelWithString: name)
            label.frame = NSRect(x: 16, y: y, width: 60, height: 22)
            content.addSubview(label)
            let field = NSTextField(frame: NSRect(x: 84, y: y, width: 236, height: 24))
            field.setAccessibilityLabel(name)
            field.setAccessibilityIdentifier("field-\(name.lowercased())")
            content.addSubview(field)
            fields[name.lowercased()] = field
        }
        let submit = NSButton(title: "Submit", target: self, action: #selector(submitted(_:)))
        submit.frame = NSRect(x: size.width - 116, y: 16, width: 100, height: 30)
        submit.setAccessibilityIdentifier("submit")
        content.addSubview(submit)
        status.frame = NSRect(x: 16, y: 20, width: 200, height: 22)
        content.addSubview(status)

        window.orderFrontRegardless()
        window.displayIfNeeded()
        emit([
            "event": "ready", "mode": "form",
            "pid": Int(ProcessInfo.processInfo.processIdentifier),
            "window_id": window.windowNumber, "t_ns": nowNs(),
        ])
        // The caller closing stdin (or dying) ends the fixture.
        Thread.detachNewThread {
            while readLine() != nil {}
            exit(0)
        }
    }

    @objc func submitted(_ sender: NSButton) {
        // Take what is typed but not yet committed in the field being edited.
        window.makeFirstResponder(nil)
        emit([
            "event": "submit", "name": fields["name"]!.stringValue,
            "city": fields["city"]!.stringValue, "t_ns": nowNs(),
        ])
        // Stay up, showing the result, so the caller can see that it worked.
        sender.isEnabled = false
        status.stringValue = "Submitted"
        window.displayIfNeeded()
        emit(["event": "done", "t_ns": nowNs()])
    }
}

let app = NSApplication.shared
let options = Options(CommandLine.arguments)
let fixture: NSApplicationDelegate = options.form ? FormFixture(options) : Fixture(options)
app.delegate = fixture
// No Dock icon and no activation: the window just appears.
app.setActivationPolicy(.accessory)
app.run()
