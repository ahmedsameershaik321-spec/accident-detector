# CrashSense Standalone Video Tracker

A local Streamlit app for reviewing road-user tracking and YOLO accident
candidates. Videos and uploaded checkpoints are processed on the machine
running the app. Model results are candidates, not confirmed accidents or
validated severity assessments.

## Run the web app

Use Python 3.11. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Upload a video, choose a road-user model, and
upload a trusted accident-detection `.pt` checkpoint. The road-user model
defaults to `yolo26n.pt`; Ultralytics may download it the first time it is
selected. An accident model is not included in this repository.

To use a local accident model instead of uploading it each run, place it at
`models\accident_yolov8n-negative-best.pt`. Model files are excluded from Git
by `.gitignore`. Alternatively, use **Use bundled accident model** when that
file exists, or upload the event checkpoint in the web interface. Accepted
labels include `accident`, `crash`, `collision`, accident-evaluator classes
such as `detected-injury`, `fire`, and `smoke`, and supported severity labels.
Only use checkpoints from sources you trust.

The app samples frames according to the selected analysis profile. It plays
the uploaded source video during review; creating a full annotated video is an
optional export. Candidate overlays in exports are held briefly across
sampled-frame gaps to reduce flicker. This visual smoothing does not add
detections to the analysis results.

## Command-line analysis

```powershell
.\.venv\Scripts\python.exe video_accident_tracker.py input.mp4 `
  --event-model path\to\accident-model.pt
```

Use `--no-event-model` for road-user tracking without accident inference. See
`python video_accident_tracker.py --help` for all options.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py"
```

Tests use fake model outputs; they do not download weights or establish
real-world detection accuracy.
