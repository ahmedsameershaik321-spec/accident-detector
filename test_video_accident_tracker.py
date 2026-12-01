import io
import unittest
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
from unittest.mock import patch

from streamlit_app import (
    _cleanup_result_files,
    _save_uploaded_checkpoint,
    build_classification_rows,
)
from video_accident_tracker import (
    AnalysisError,
    ACCIDENT_CANDIDATE_COLOR,
    DEFAULT_EVENT_MODEL,
    SEVERITY_COLORS,
    VideoFrame,
    _build_parser,
    annotate_video,
    analyze_frames,
    analyze_video,
    draw_frame_annotations,
    _load_yolo,
)


class FakeBoxes:
    def __init__(self, coordinates, confidences, class_ids, track_ids=None):
        self.xyxy = coordinates
        self.conf = confidences
        self.cls = class_ids
        self.id = track_ids


class FakeModel:
    def __init__(self, names, results):
        self.names = names
        self.results = iter(results)
        self.calls = []

    def _result(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return [next(self.results)]

    def track(self, **kwargs):
        return self._result("track", **kwargs)

    def predict(self, **kwargs):
        return self._result("predict", **kwargs)


def result(boxes=None):
    return SimpleNamespace(boxes=boxes)


class FakeImage:
    shape = (300, 640, 3)


class VideoAccidentTrackerTests(unittest.TestCase):
    def test_cleanup_removes_review_assets_from_result_state(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                key: Path(directory) / filename
                for key, filename in (
                    ("source_video_path", "source.mp4"),
                    ("analysis_frames_path", "frames.json"),
                    ("annotated_video_path", "annotated.webm"),
                )
            }
            for path in paths.values():
                path.write_bytes(b"temporary")

            _cleanup_result_files(
                {key: str(path) for key, path in paths.items()}
            )
            self.assertTrue(all(not path.exists() for path in paths.values()))

    def test_uploaded_checkpoint_keeps_safe_name_and_contents(self):
        uploaded_file = io.BytesIO(b"checkpoint")
        uploaded_file.name = "..\\epoch90.pt"

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = _save_uploaded_checkpoint(
                uploaded_file,
                Path(directory),
                "road-user",
            )
            checkpoint_contents = checkpoint_path.read_bytes()

        self.assertEqual(checkpoint_path.name, "road-user-epoch90.pt")
        self.assertEqual(checkpoint_contents, b"checkpoint")

    def test_yolo_loader_resolves_local_pt_suffix(self):
        class FakeYOLO:
            def __init__(self, weights):
                self.weights = weights

        fake_ultralytics = ModuleType("ultralytics")
        fake_ultralytics.YOLO = FakeYOLO

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "epoch90.pt"
            checkpoint_path.write_bytes(b"checkpoint")
            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
                model = _load_yolo(str(checkpoint_path.with_suffix("")))

        self.assertEqual(model.weights, str(checkpoint_path))
        self.assertEqual(model.model_name, "epoch90.pt")

    def test_yolo_loader_reports_checkpoint_failure_reason(self):
        class FailingYOLO:
            def __init__(self, weights):
                raise RuntimeError("unsupported checkpoint architecture")

        fake_ultralytics = ModuleType("ultralytics")
        fake_ultralytics.YOLO = FailingYOLO

        with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
            with self.assertRaisesRegex(
                AnalysisError,
                "epoch90.pt.*RuntimeError: unsupported checkpoint architecture",
            ):
                _load_yolo("epoch90.pt")

    def test_classification_table_contains_only_candidate_region_vehicles(self):
        candidate = {
            "frame_index": 8,
            "timestamp_seconds": 1.25,
            "event_status": "ACCIDENT_CANDIDATE",
            "severity": "UNKNOWN",
            "accident_detections": [
                {
                    "label": "Accident",
                    "confidence": 0.88,
                    "bbox_xyxy": [10, 10, 40, 40],
                }
            ],
            "tracked_objects": [
                {
                    "label": "car",
                    "track_id": 3,
                    "confidence": 0.91,
                    "bbox_xyxy": [15, 15, 35, 35],
                },
                {
                    "label": "truck",
                    "track_id": 4,
                    "confidence": 0.87,
                    "bbox_xyxy": [60, 60, 90, 90],
                },
                {
                    "label": "person",
                    "track_id": 5,
                    "confidence": 0.83,
                    "bbox_xyxy": [20, 20, 25, 30],
                },
            ],
        }
        normal_frame = {**candidate, "frame_index": 9, "event_status": "NO_EVENT_DETECTION"}

        rows = build_classification_rows({"frames": [candidate, normal_frame]})

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Frame"], 8)
        self.assertEqual(rows[0]["Severity"], "UNKNOWN")
        self.assertNotIn("Review", rows[0])
        self.assertIn("Accident (score 0.880", rows[0]["Event detections (class, score, box)"])
        vehicle_details = rows[0]["Vehicles in candidate region (class, track, score, box)"]
        self.assertIn("car #3", vehicle_details)
        self.assertNotIn("truck #4", vehicle_details)
        self.assertNotIn("person #5", vehicle_details)

    def test_tracks_each_frame_and_reads_severity_from_named_event_class(self):
        vehicle_model = FakeModel(
            {0: "person", 2: "car", 7: "truck"},
            [
                result(FakeBoxes([[1, 2, 30, 40]], [0.91], [2], [12])),
                result(FakeBoxes([[2, 2, 31, 40]], [0.89], [2], [12])),
            ],
        )
        event_model = FakeModel(
            {0: "normal", 1: "Severe Accident", 2: "accident"},
            [
                result(FakeBoxes([[1, 2, 30, 40]], [0.8], [1])),
                result(),
            ],
        )

        analysis = analyze_frames(
            [
                VideoFrame(0, 0.0, object()),
                VideoFrame(1, 0.04, object()),
            ],
            vehicle_model,
            event_model,
        )

        self.assertEqual(len(vehicle_model.calls), 2)
        self.assertTrue(all(call[0] == "track" for call in vehicle_model.calls))
        self.assertTrue(
            all(call[1]["persist"] is True for call in vehicle_model.calls)
        )
        self.assertEqual(
            [frame["event_status"] for frame in analysis["frames"]],
            ["ACCIDENT_CANDIDATE", "NO_EVENT_DETECTION"],
        )
        self.assertEqual(analysis["frames"][0]["severity"], "SEVERE")
        self.assertEqual(analysis["frames"][0]["tracked_objects"][0]["track_id"], 12)
        self.assertEqual(analysis["frames"][1]["severity"], "UNKNOWN")
        self.assertTrue(analysis["frames"][0]["human_review_required"])

    def test_accident_evaluator_labels_are_supported(self):
        labels = {
            0: "detected-injury",
            1: "fire",
            2: "high severity",
            3: "low severity",
            4: "medium severity",
            5: "smoke",
        }
        vehicle_model = FakeModel(
            {2: "car"},
            [result() for _ in labels],
        )
        event_model = FakeModel(
            labels,
            [
                result(FakeBoxes([[0, 0, 5, 5]], [0.8], [class_id]))
                for class_id in labels
            ],
        )

        analysis = analyze_frames(
            [VideoFrame(index, index / 25, object()) for index in range(len(labels))],
            vehicle_model,
            event_model,
        )

        self.assertEqual(
            [frame["event_status"] for frame in analysis["frames"]],
            ["ACCIDENT_CANDIDATE"] * len(labels),
        )
        self.assertEqual(
            [frame["severity"] for frame in analysis["frames"]],
            ["UNKNOWN", "UNKNOWN", "SEVERE", "MINOR", "MODERATE", "UNKNOWN"],
        )
        self.assertEqual(
            event_model.calls[0][1]["classes"],
            list(labels),
        )

    def test_rejects_event_model_without_recognized_event_labels(self):
        vehicle_model = FakeModel({2: "car"}, [])
        event_model = FakeModel({0: "normal"}, [])

        with self.assertRaisesRegex(
            AnalysisError,
            "no recognized accident, incident-cue, or severity classes",
        ):
            analyze_frames([], vehicle_model, event_model)

    def test_missing_event_model_never_claims_normal_or_severity(self):
        vehicle_model = FakeModel(
            {2: "car"},
            [result(FakeBoxes([[0, 0, 5, 5]], [0.9], [2], [1]))],
        )

        analysis = analyze_frames(
            [VideoFrame(0, 0.0, object())],
            vehicle_model,
        )

        self.assertEqual(analysis["frames"][0]["event_status"], "UNKNOWN")
        self.assertEqual(analysis["frames"][0]["severity"], "UNKNOWN")
        self.assertIsNone(analysis["summary"]["event_model"])

    def test_cli_defaults_to_repository_accident_model_and_can_disable_it(self):
        parser = _build_parser()
        defaults = parser.parse_args(["clip.mp4"])
        disabled = parser.parse_args(["clip.mp4", "--no-event-model"])

        self.assertEqual(Path(defaults.event_model), DEFAULT_EVENT_MODEL)
        self.assertFalse(defaults.no_event_model)
        self.assertEqual(defaults.frame_stride, 1)
        self.assertTrue(disabled.no_event_model)

    def test_conflicting_severity_classes_are_not_arbitrarily_resolved(self):
        vehicle_model = FakeModel(
            {2: "car"},
            [result()],
        )
        event_model = FakeModel(
            {0: "minor_accident", 1: "critical_crash"},
            [
                result(
                    FakeBoxes(
                        [[0, 0, 5, 5], [1, 1, 6, 6]],
                        [0.85, 0.82],
                        [0, 1],
                    )
                )
            ],
        )

        analysis = analyze_frames(
            [VideoFrame(0, 0.0, object())],
            vehicle_model,
            event_model,
        )

        self.assertEqual(
            analysis["frames"][0]["severity"],
            "CONFLICTING_MODEL_LABELS",
        )

    def test_rejects_models_without_road_user_classes(self):
        vehicle_model = FakeModel(
            {0: "cat"},
            [],
        )

        with self.assertRaisesRegex(AnalysisError, "road-user classes"):
            analyze_frames([], vehicle_model)

    def test_video_frames_are_processed_and_capture_is_released(self):
        class FakeCapture:
            def __init__(self):
                self.frames = [object(), object()]
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 25.0 if prop == 1 else self.index * 40.0

            def read(self):
                if self.index == len(self.frames):
                    return False, None
                frame = self.frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        capture = FakeCapture()
        fake_cv2 = ModuleType("cv2")
        fake_cv2.VideoCapture = lambda path: capture
        fake_cv2.CAP_PROP_FPS = 1
        fake_cv2.CAP_PROP_POS_MSEC = 2
        vehicle_model = FakeModel(
            {2: "car"},
            [
                result(FakeBoxes([[0, 0, 5, 5]], [0.9], [2], [1])),
                result(FakeBoxes([[1, 0, 6, 5]], [0.9], [2], [1])),
            ],
        )

        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            analysis = analyze_video(Path("unused.mp4"), vehicle_model)

        self.assertTrue(capture.released)
        self.assertEqual(len(vehicle_model.calls), 2)
        self.assertEqual(analysis["summary"]["frames_processed"], 2)

    def test_video_stride_samples_inference_but_decodes_full_video(self):
        class FakeCapture:
            def __init__(self):
                self.frames = [object(), object(), object(), object(), object()]
                self.index = 0
                self.released = False
                self.position_reads = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == 2:
                    self.position_reads += 1
                return 25.0 if prop == 1 else self.index * 40.0

            def read(self):
                if self.index == len(self.frames):
                    return False, None
                frame = self.frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        capture = FakeCapture()
        fake_cv2 = ModuleType("cv2")
        fake_cv2.VideoCapture = lambda path: capture
        fake_cv2.CAP_PROP_FPS = 1
        fake_cv2.CAP_PROP_POS_MSEC = 2
        vehicle_model = FakeModel(
            {2: "car"},
            [result(), result()],
        )

        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            analysis = analyze_video(
                Path("unused.mp4"),
                vehicle_model,
                frame_stride=3,
            )

        self.assertTrue(capture.released)
        self.assertEqual(
            [frame["frame_index"] for frame in analysis["frames"]],
            [0, 3],
        )
        self.assertEqual(analysis["summary"]["frames_processed"], 2)
        self.assertEqual(analysis["summary"]["video_frames_decoded"], 5)
        self.assertEqual(analysis["summary"]["frame_stride"], 3)
        self.assertEqual(len(vehicle_model.calls), 2)
        self.assertEqual(capture.position_reads, 2)

    def test_video_stride_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            analyze_video(Path("unused.mp4"), FakeModel({2: "car"}, []), frame_stride=0)

    def test_draws_event_box_and_labels_involved_tracked_object(self):
        class FakeDrawing:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 1

            def __init__(self):
                self.rectangles = []
                self.labels = []

            def rectangle(self, image, first, second, color, thickness):
                self.rectangles.append((first, second, color, thickness))

            def putText(self, image, text, origin, font, scale, color, thickness, line):
                self.labels.append(text)

        drawing = FakeDrawing()
        frame_data = {
            "tracked_objects": [
                {
                    "bbox_xyxy": [10, 10, 40, 40],
                    "label": "car",
                    "track_id": 12,
                    "confidence": 0.91,
                },
                {
                    "bbox_xyxy": [70, 70, 90, 90],
                    "label": "truck",
                    "track_id": 14,
                    "confidence": 0.89,
                },
                {
                    "bbox_xyxy": [20, 20, 30, 30],
                    "label": "person",
                    "track_id": 15,
                    "confidence": 0.87,
                },
            ],
            "accident_detections": [
                {
                    "bbox_xyxy": [5, 5, 50, 50],
                    "label": "severe_accident",
                    "confidence": 0.8,
                }
            ],
            "event_status": "ACCIDENT_CANDIDATE",
            "severity": "SEVERE",
            "timestamp_seconds": 1.234,
        }

        draw_frame_annotations(FakeImage(), frame_data, drawing)

        self.assertEqual(len(drawing.rectangles), 4)
        self.assertEqual(
            drawing.rectangles[0],
            ((10, 10), (40, 40), SEVERITY_COLORS["SEVERE"], 3),
        )
        self.assertEqual(drawing.rectangles[0][2], SEVERITY_COLORS["SEVERE"])
        self.assertIn("CAR #12 | 0.91", drawing.labels)
        self.assertIn("ACCIDENT CANDIDATE | SEVERE", drawing.labels)
        self.assertIn(
            "SEVERE ACCIDENT | 00:00:01.234 | 0.80",
            drawing.labels,
        )
        self.assertFalse(any("TRUCK" in label or "PERSON" in label for label in drawing.labels))

        ordinary_drawing = FakeDrawing()
        draw_frame_annotations(
            FakeImage(),
            {
                "tracked_objects": frame_data["tracked_objects"],
                "accident_detections": [],
                "event_status": "UNKNOWN",
                "severity": "UNKNOWN",
                "timestamp_seconds": 1.234,
            },
            ordinary_drawing,
        )
        self.assertEqual(ordinary_drawing.rectangles, [])
        self.assertEqual(ordinary_drawing.labels, [])

    def test_generic_accident_class_is_red_but_severity_stays_unknown(self):
        class FakeDrawing:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 1

            def __init__(self):
                self.rectangles = []
                self.labels = []

            def rectangle(self, image, first, second, color, thickness):
                self.rectangles.append((first, second, color, thickness))

            def putText(self, image, text, origin, font, scale, color, thickness, line):
                self.labels.append(text)

        drawing = FakeDrawing()
        draw_frame_annotations(
            FakeImage(),
            {
                "tracked_objects": [],
                "accident_detections": [
                    {
                        "bbox_xyxy": [10, 10, 100, 100],
                        "label": "Accident",
                        "confidence": 0.88,
                    }
                ],
                "event_status": "ACCIDENT_CANDIDATE",
                "severity": "UNKNOWN",
                "timestamp_seconds": 2.5,
            },
            drawing,
        )

        self.assertEqual(len(drawing.rectangles), 3)
        self.assertEqual(drawing.rectangles[1][2], ACCIDENT_CANDIDATE_COLOR)
        self.assertIn("ACCIDENT CANDIDATE | UNKNOWN", drawing.labels)
        self.assertIn("ACCIDENT | 00:00:02.500 | 0.88", drawing.labels)

    def test_annotated_video_writes_each_frame_and_releases_handles(self):
        class FakeCapture:
            def __init__(self):
                self.images = [FakeImage(), FakeImage()]
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 25.0 if prop == 1 else 2.0

            def read(self):
                if self.index == len(self.images):
                    return False, None
                image = self.images[self.index]
                self.index += 1
                return True, image

            def release(self):
                self.released = True

        class FakeWriter:
            def __init__(self):
                self.images = []
                self.released = False

            def isOpened(self):
                return True

            def write(self, image):
                self.images.append(image)

            def release(self):
                self.released = True

        class FakeDrawing:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 1

            def rectangle(self, *args):
                pass

            def putText(self, *args):
                pass

        capture = FakeCapture()
        writer = FakeWriter()
        fake_cv2 = FakeDrawing()
        writer_settings = {}
        fake_cv2.VideoCapture = lambda path: capture

        def create_writer(path, codec, fps, size):
            writer_settings.update(
                {"path": path, "codec": codec, "fps": fps, "size": size}
            )
            return writer

        fake_cv2.VideoWriter = create_writer
        fake_cv2.VideoWriter_fourcc = lambda *args: "".join(args)
        fake_cv2.CAP_PROP_FPS = 1
        fake_cv2.CAP_PROP_FRAME_COUNT = 2
        progress_updates = []
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "annotated.webm"
            with patch.dict(sys.modules, {"cv2": fake_cv2}):
                annotate_video(
                    Path(directory) / "input.mp4",
                    [
                        {
                            "frame_index": index,
                            "tracked_objects": [],
                            "accident_detections": (
                                [
                                    {
                                        "bbox_xyxy": [10, 10, 40, 40],
                                        "label": "Accident",
                                        "confidence": 0.88,
                                    }
                                ]
                                if index == 0
                                else []
                            ),
                            "event_status": (
                                "ACCIDENT_CANDIDATE"
                                if index == 0
                                else "NO_EVENT_DETECTION"
                            ),
                            "severity": "UNKNOWN",
                            "timestamp_seconds": float(index),
                        }
                        for index in range(2)
                    ],
                    output_path,
                    progress_callback=lambda current, total: progress_updates.append(
                        (current, total)
                    ),
                )

        self.assertEqual(len(writer.images), 2)
        self.assertEqual(writer_settings["codec"], "VP80")
        self.assertEqual(progress_updates[-1], (2, 2))
        self.assertTrue(writer.released)
        self.assertTrue(capture.released)

    def test_candidate_annotations_require_browser_compatible_webm_output(self):
        frame = {
            "frame_index": 0,
            "tracked_objects": [],
            "accident_detections": [],
            "event_status": "ACCIDENT_CANDIDATE",
            "severity": "UNKNOWN",
        }

        with self.assertRaisesRegex(AnalysisError, "ending in .webm"):
            annotate_video(
                Path("input.mp4"),
                [frame],
                Path("annotated.mp4"),
            )

    def test_video_with_no_candidates_is_copied_without_reencoding(self):
        frame = {
            "frame_index": 0,
            "tracked_objects": [],
            "accident_detections": [],
            "event_status": "NO_EVENT_DETECTION",
            "severity": "UNKNOWN",
        }

        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "input.mp4"
            output_path = Path(directory) / "output" / "annotated.mp4"
            original_bytes = b"original video bytes"
            source_path.write_bytes(original_bytes)

            with patch.dict(sys.modules, {"cv2": None}):
                annotate_video(source_path, [frame], output_path)

            self.assertEqual(output_path.read_bytes(), original_bytes)
            with self.assertRaisesRegex(AnalysisError, "extension must match"):
                annotate_video(
                    source_path,
                    [frame],
                    output_path.with_suffix(".webm"),
                )

    def test_sparse_analysis_annotations_keep_original_video_frames(self):
        class FakeCapture:
            def __init__(self):
                self.images = [FakeImage() for _ in range(5)]
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return 10.0

            def read(self):
                if self.index == len(self.images):
                    return False, None
                image = self.images[self.index]
                self.index += 1
                return True, image

            def release(self):
                pass

        class FakeWriter:
            def __init__(self):
                self.images = []

            def isOpened(self):
                return True

            def write(self, image):
                self.images.append(image)

            def release(self):
                pass

        class FakeDrawing:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 1

            def __init__(self):
                self.rectangles = []

            def rectangle(self, image, first, second, color, thickness):
                self.rectangles.append((image, first, second, color, thickness))

            def putText(self, *args):
                pass

        capture = FakeCapture()
        writer = FakeWriter()
        drawing = FakeDrawing()
        drawing.VideoCapture = lambda path: capture
        drawing.VideoWriter = lambda path, codec, fps, size: writer
        drawing.VideoWriter_fourcc = lambda *args: 0
        drawing.CAP_PROP_FPS = 1

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {"cv2": drawing}):
                annotate_video(
                    Path(directory) / "input.mp4",
                    [
                        {
                            "frame_index": 0,
                            "tracked_objects": [],
                            "accident_detections": [
                                {
                                    "bbox_xyxy": [10, 10, 40, 40],
                                    "label": "Accident",
                                    "confidence": 0.88,
                                }
                            ],
                            "event_status": "ACCIDENT_CANDIDATE",
                            "severity": "UNKNOWN",
                            "timestamp_seconds": 0.0,
                        },
                        {
                            "frame_index": 3,
                            "tracked_objects": [],
                            "accident_detections": [],
                            "event_status": "NO_EVENT_DETECTION",
                            "severity": "UNKNOWN",
                            "timestamp_seconds": 0.3,
                        },
                    ],
                    Path(directory) / "annotated.webm",
                )

        self.assertEqual(len(writer.images), 5)
        self.assertEqual(len(drawing.rectangles), 6)
        annotated_images = {id(item[0]) for item in drawing.rectangles}
        self.assertTrue(
            all(
                id(writer.images[index]) in annotated_images
                for index in (0, 1)
            )
        )
        self.assertFalse(
            any(
                id(writer.images[index]) in annotated_images
                for index in (2, 3, 4)
            )
        )


if __name__ == "__main__":
    unittest.main()
