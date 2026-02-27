# Face Recognition + Emotion Dashboard

A modular real-time desktop app for webcam face recognition and emotion monitoring.

## Project Structure

```text
face_expression_project/
├── dashboard_app.py
├── face_expression.py
├── face_db.json
├── requirements.txt
├── captures/
└── utils/
    ├── __init__.py
    ├── db.py
    └── math_utils.py
```

## Install

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python dashboard_app.py
```

## How It Works

- `face_expression.py`
  - MediaPipe Face Mesh face detection + landmarks
  - Face crop extraction
  - FaceNet embedding extraction
  - JSON database comparison (cosine distance)
  - Emotion probability inference (heuristic)
- `dashboard_app.py`
  - PyQt UI and controls
  - Worker thread for camera + inference
  - `QTimer` for smooth UI updates
  - Matplotlib bar chart for emotions
  - Optional 2D embedding projection visualization
- `utils/db.py`
  - JSON read/write for registered embeddings
- `utils/math_utils.py`
  - Distance/probability/PCA helper functions

## Registering Faces

1. Keep one face visible in the camera feed.
2. Click **Capture (C)** to store a crop in `captures/`.
3. Click **Register (R)** and enter a name.
4. Embedding is saved to `face_db.json`.

## Recording Your Emotions (Custom Samples)

The app can store your own emotion samples to improve the on-screen emotion display.

1. Make sure your face is clearly visible in the camera feed.
2. Choose an emotion from the dropdown (Happy, Sad, Angry, Surprised, Neutral).
3. Click **Record Emotion**.
4. The sample is saved to `emotion_samples.json`.

Tips:

- Record 5 to 10 samples per emotion for better stability.
- If you see the warning about no landmarks, keep your face centered and try again.

## FaceNet Recognition Logic

- Current embedding is compared against all stored embeddings.
- Uses cosine distance.
- If distance `< threshold`, name is recognized.
- Else result is `Unknown`.
- Threshold can be changed from the slider in UI.

## Emotion Model

Emotion prediction uses a lightweight heuristic based on the face crop, so it runs without TensorFlow/Keras.
If you record custom samples, the app will use them before the heuristic.

## Keyboard Shortcuts

- `C`: Capture
- `R`: Register
- `Q`: Quit

## Notes

- Webcam opens in a dedicated worker thread to keep the UI responsive.
- The app includes resource cleanup on close (`QThread` stop + camera release).

## Copyright

Copyright (c) 2026 Khalil ElAjmi

## License

This project is licensed under the MIT License. Attribution to Khalil ElAjmi must be preserved in all copies or substantial portions of the software. See the LICENSE file for details.
