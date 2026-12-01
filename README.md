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

For Streamlit Community Cloud, select Python 3.11. The root `packages.txt`
installs the Linux runtime libraries required by OpenCV.

Open `http://localhost:8501`. Choose Video or Image, upload the road media,
select a road-user model, and upload a trusted accident-detection `.pt`
checkpoint. Upload one image or a batch of up to 20 images (20 MB each, 100 MB
combined; 40 megapixels per image). Batch previews appear in a grid, with a
separate full-resolution PNG download for each successful image. The road-user
model defaults to `yolo26n.pt`; Ultralytics may download it the first time it
is selected. An accident model is not included in this repository.

To use a local accident model instead of uploading it each run, place it at
`models\accident_yolov8n-negative-best.pt`. Model files are excluded from Git,
so no accident model is included in this repository. The web interface offers
**Use bundled accident model** only when that local file exists; otherwise, it
prompts you to upload a trusted `.pt` checkpoint. Accepted labels include
`accident`, `crash`, `collision`, accident-evaluator classes such as
`detected-injury`, `fire`, and `smoke`, and supported severity labels.

The app samples frames according to the selected analysis profile. It plays
the uploaded source video during review; creating a full annotated video is an
optional export. Video overlays show severity-colored event boxes, subtle
overlapping road-user outlines, and a single compact panel with event class,
severity, confidence, and time to avoid overlapping labels. Brief detections
are held across sampled-frame gaps to reduce flicker. This visual smoothing
does not add detections to the analysis results. Severity comes from the
model's labels and is not a validated assessment. Export uses bundled FFmpeg to
encode higher-quality VP8/WebM in real-time mode, avoiding OpenCV's unsupported
WebM tag warning. Export runs separately from the review layout so the source
player remains stable while encoding.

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
