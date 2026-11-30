# RoboVision

RoboVision combines FaceNet embeddings and facial geometry to recognize known people from camera frames, track multiple faces, and trigger greetings.

## Project workflow

- `1_capture.py` collects training images into `dataset/`.
- `2_train.py` creates the recognition database in `encodings.pickle`.
- `3_robot.py` performs live recognition, tracking, and greetings.
- `geometry_utils.py` provides shared geometry normalization.

When training images or people change, regenerate the recognition database with the trainer. See the [recognition pipeline](docs/RECOGNITION_PIPELINE.md) for model format, generated artifacts, and scoring details.

## Development and verification

The runtime dependency pins are in [requirements.txt](requirements.txt). They are separate from the lightweight geometry test setup, which avoids loading the camera and inference stack.

- [Geometry testing](docs/GEOMETRY_TESTING.md): focused numerical regression checks.
- [Geometry normalization contract](docs/GEOMETRY_NORMALIZATION.md): input validation, thresholds, and output behavior.
- [Testing overview](docs/TESTING.md): broader verification guidance.
- [Recognition test cases](docs/RECOGNITION_TEST_CASES.md): recognition scenarios to review.

Passing geometry tests alone does not verify live camera recognition or hardware behavior.
