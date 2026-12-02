# Before capturing faces

`1_capture.py` uses OpenCV YuNet and expects `face_detection_yunet_2023mar.onnx` in the process working directory. Start from the repository root so the model, `dataset/`, and `people.json` resolve consistently.

## Re-registering a person replaces images

The script sanitizes the entered name into a folder name. Before model loading or camera initialization, it updates that person's entry in `people.json`, removes `progress.json`, and deletes existing JPG, JPEG, and PNG files in that person's dataset folder.

Back up that folder and `people.json` before re-registering someone. Different entered names can sanitize to the same folder, so check the resulting folder identity before a repeat capture. A missing model or unavailable camera can stop capture after the cleanup has already occurred.

The capture plan targets 120 accepted images across six poses. Pressing Q stops capture; an interrupted run can leave a partial dataset. Review captured images before training, then rerun `2_train.py` to regenerate the recognition database. See [the recognition pipeline](RECOGNITION_PIPELINE.md) for generated artifacts and runtime expectations.
