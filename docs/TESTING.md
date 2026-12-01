# RoboVision Testing

RoboVision combines camera input, MediaPipe landmarks, FaceNet inference, geometry scoring, and text-to-speech. The core runtime therefore depends on hardware and heavyweight ML packages that are not suitable for every automated test.

## Current lightweight tests

The source-level tests use Python's `ast` module to inspect `3_robot.py` without importing the camera, MediaPipe, FaceNet, or TTS dependencies.

The tests currently protect:

- one authoritative definition of the face-tracking helpers;
- vote-based stable recognition;
- greeting generation for time-of-day and role/name handling;
- the degenerate face-geometry guard;
- safe masking of zero/near-zero geometry standard deviations before normalization.

## Running the tests

From the RoboVision repository root:

```bash
python -m pip install pytest
python -m pytest tests/test_robot_tracking_source.py tests/test_geometry_normalization_source.py
```

These tests are intentionally lightweight. Full runtime verification should be performed separately on the target machine with the camera and required ML/TTS dependencies installed.

## Numerical geometry regressions

The source checks above do not execute geometry calculations. Follow the
[geometry testing guide](GEOMETRY_TESTING.md) to install NumPy and run numerical
checks for extreme inputs, variance masking, dtype, and normalization invariants.

`tests/test_production_geometry_integration.py` separately checks that the runtime
uses the shared normalization helper. Keep source checks, numerical checks, and
camera-based verification distinct when reporting test results.

## Recognition edge cases

When changing recognition behavior, also review `docs/RECOGNITION_TEST_CASES.md` so numerical, tracking, and TTS failure cases remain covered by the test plan.
