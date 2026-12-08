# ADR 010. Measure throughput in the Live pipeline

## Context

The classifier benchmark measures worker latency on synthetic keypoints. Live throughput also depends on camera delivery, resizing, tracking, spotting, drawing and the browser's ability to keep processing frames while a prediction is in flight.

## Options

- Sample the instantaneous FPS shown in the debug panel. A short idle sample can miss classification and depends on which second the observer reads.
- Count processed frames and completed predictions over a timed interval in the same component that handles live recognition.

## Decision

Use the second option. The user starts the camera, enters the device model and begins a 30-second measurement after warm-up. The benchmark divides the number of frames processed by elapsed wall time. A complete run needs at least one classifier decision. Stopping the camera or hiding the tab interrupts the run. The downloaded measurement contains counts and device information only.

For a repeatable local run, feed the official INCLUDE-50 Bird test clip through Chrome's virtual camera and begin timing after the first Bird prediction. The replay test records its source and browser version alongside the counts. A physical-webcam measurement needs a person signing in front of the device.

## Tradeoff

Replay gives repeatable input and exercises the production code on a named laptop. It does not measure a physical sensor, accuracy across people, or throughput on other hardware. FPS means processed frames per second; the model produces one prediction per completed sign.
