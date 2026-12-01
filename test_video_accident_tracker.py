import io
import unittest
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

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
    vehicles_in_candidate_region,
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
    def test_annotated_download_fragment_does_not_rerender_source_video(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.mp4"
            source_path.write_bytes(b"test video")
            frames_path = Path(directory) / "frames.json"
            frames_path.write_text("[]", encoding="utf-8")
            app = AppTest.from_file(
                str(Path(__file__).with_name("streamlit_app.py"))
            )
            app.session_state["video_review_result"] = {
                "source_video_path": str(source_path),
                "analysis_frames_path": str(frames_path),
                "video_mime_type": "video/mp4",
                "source_name": "source.mp4",
                "rows": [],
                "summary": {
                    "frames_processed": 1,
                    "accident_candidate_frames": 1,
                    "tracked_object_detections": 0,
                    "frame_stride": 1,
                    "video_frames_decoded": 1,
                },
                "profile": "Fast",
            }

            def write_fake_annotated_video(
                video_path,
                analysis_frames,
                output_path,
                *,
                progress_callback=None,
            ):
                output_path.write_bytes(b"test annotated video")

            try:
                with patch(
                    "video_accident_tracker.annotate_video",
                    side_effect=write_fake_annotated_video,
                ):
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("video")), 1)

                    app.button(key="generate_annotated_video").click().run()

                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("video")), 1)
                    self.assertEqual(len(app.download_button), 1)
            finally:
                _cleanup_result_files(
                    app.session_state["video_review_result"]
                )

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

    def test_candidate_vehicle_association_includes_overlapping_boxes(self):
        frame_data = {
            "event_status": "ACCIDENT_CANDIDATE",
            "accident_detections": [
                {
                    "label": "Accident",
                    "confidence": 0.88,
                    "bbox_xyxy": [0, 0, 40, 40],
                },
                {
                    "label": "Accident",
                    "confidence": 0.3,
                    "bbox_xyxy": [50, 50, 100, 100],
                },
            ],
            "tracked_objects": [
                {
                    "label": "car",
                    "track_id": 1,
                    "confidence": 0.9,
                    "bbox_xyxy": [10, 10, 30, 30],
                },
                {
                    "label": "car",
                    "track_id": 2,
                    "confidence": 0.9,
                    "bbox_xyxy": [39, 5, 65, 30],
                },
                {
                    "label": "car",
                    "track_id": 3,
                    "confidence": 0.9,
                    "bbox_xyxy": [60, 60, 80, 80],
                },
                {
                    "label": "car",
                    "track_id": 4,
                    "confidence": 0.3,
                    "bbox_xyxy": [10, 10, 30, 30],
                },
                {
                    "label": "truck",
                    "track_id": None,
                    "confidence": 0.9,
                    "bbox_xyxy": [10, 10, 30, 30],
                },
                {
                    "label": "car",
                    "track_id": 6,
                    "confidence": 0.9,
                    "bbox_xyxy": [110, 110, 130, 130],
                },
            ],
        }

        relevant_vehicles = vehicles_in_candidate_region(frame_data)

        self.assertEqual(
            [vehicle["track_id"] for vehicle in relevant_vehicles],
            [1, 2, 3, 4, None],
        )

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

    def test_yolo_loader_reports_import_failure_reason(self):
        with patch(
            "builtins.__import__",
            side_effect=ImportError("libGL.so.1: cannot open shared object file"),
        ):
            with self.assertRaisesRegex(
                AnalysisError,
                "ImportError: libGL.so.1: cannot open shared object file",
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

        self.assertEqual(len(drawing.rectangles), 5)
        self.assertEqual(
            drawing.rectangles[0],
            ((5, 5), (50, 50), SEVERITY_COLORS["SEVERE"], 2),
        )
        self.assertEqual(
            drawing.rectangles[1],
            ((10, 10), (40, 40), (220, 230, 235), 1),
        )
        self.assertEqual(len(drawing.labels), 4)
        self.assertIn("ACCIDENT CANDIDATE | SEVERE", drawing.labels)
        self.assertIn(
            "SEVERE ACCIDENT | 00:00:01.234 | 0.80",
            drawing.labels,
        )
        self.assertFalse(any("CAR #" in label for label in drawing.labels))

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
                "accident_detections": [
                    {
                        "bbox_xyxy": [10, 10, 100, 100],
                        "label": "Accident",
                        "confidence": 0.88,
                    }
                ],
                "tracked_objects": [
                    {
                        "bbox_xyxy": [20, 20, 80, 80],
                        "label": "car",
                        "track_id": 3,
                        "confidence": 0.91,
                    }
                ],
                "event_status": "ACCIDENT_CANDIDATE",
                "severity": "UNKNOWN",
                "timestamp_seconds": 2.5,
            },
            drawing,
        )

        self.assertEqual(len(drawing.rectangles), 5)
        self.assertEqual(drawing.rectangles[0][2], ACCIDENT_CANDIDATE_COLOR)
        self.assertEqual(len(drawing.labels), 4)
        self.assertIn("ACCIDENT CANDIDATE | UNKNOWN", drawing.labels)
        self.assertIn("ACCIDENT | 00:00:02.500 | 0.88", drawing.labels)

    def test_annotated_video_writes_each_frame_and_releases_handles(self):
        class FakeCapture:
            def __init__(self):
                self.images = [
                    np.zeros((300, 640, 3), dtype=np.uint8)
                    for _ in range(2)
                ]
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
                self.closed = False

            def send(self, image):
                if image is None:
                    return
                self.images.append(image)

            def close(self):
                self.closed = True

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

        def create_writer(path, size, **settings):
            writer_settings.update(
                {"path": path, "size": size, **settings}
            )
            return writer

        fake_cv2.CAP_PROP_FPS = 1
        fake_cv2.CAP_PROP_FRAME_COUNT = 2
        fake_imageio_ffmpeg = ModuleType("imageio_ffmpeg")
        fake_imageio_ffmpeg.write_frames = create_writer
        progress_updates = []
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "annotated.webm"
            with patch.dict(
                sys.modules,
                {
                    "cv2": fake_cv2,
                    "imageio_ffmpeg": fake_imageio_ffmpeg,
                },
            ):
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
        self.assertEqual(writer_settings["codec"], "libvpx")
        self.assertEqual(writer_settings["quality"], 9)
        self.assertEqual(writer_settings["pix_fmt_in"], "bgr24")
        self.assertEqual(writer_settings["output_params"], [
            "-deadline",
            "realtime",
            "-cpu-used",
            "5",
        ])
        self.assertEqual(progress_updates[-1], (2, 2))
        self.assertTrue(writer.closed)
        self.assertTrue(capture.released)

    def test_annotated_video_encodes_decodable_webm(self):
        import cv2
        import imageio_ffmpeg

        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.webm"
            output_path = Path(directory) / "annotated.webm"
            source_writer = imageio_ffmpeg.write_frames(
                source_path,
                (320, 180),
                pix_fmt_in="bgr24",
                fps=10,
                quality=5,
                codec="libvpx",
                macro_block_size=1,
                ffmpeg_log_level="error",
                output_params=["-deadline", "realtime", "-cpu-used", "8"],
            )
            source_writer.send(None)
            for value in (0, 60, 120):
                source_writer.send(
                    np.full((180, 320, 3), value, dtype=np.uint8)
                )
            source_writer.close()

            annotate_video(
                source_path,
                [
                    {
                        "frame_index": index,
                        "tracked_objects": [
                            {
                                "bbox_xyxy": [110, 60, 190, 120],
                                "label": "car",
                                "track_id": 1,
                                "confidence": 0.9,
                            }
                        ],
                        "accident_detections": [
                            {
                                "bbox_xyxy": [100, 50, 200, 130],
                                "label": "Accident",
                                "confidence": 0.9,
                            }
                        ],
                        "event_status": "ACCIDENT_CANDIDATE",
                        "severity": "UNKNOWN",
                        "timestamp_seconds": index / 10,
                    }
                    for index in range(3)
                ],
                output_path,
            )

            capture = cv2.VideoCapture(str(output_path))
            decoded_frame_stds = []
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                self.assertEqual(image.shape[:2], (180, 320))
                decoded_frame_stds.append(float(image.std()))
            capture.release()

        self.assertEqual(len(decoded_frame_stds), 3)
        self.assertTrue(all(frame_std > 10.0 for frame_std in decoded_frame_stds))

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

    def test_uploaded_image_is_decoded_or_rejected_with_clear_error(self):
        from streamlit_app import _decode_uploaded_image

        with self.assertRaisesRegex(AnalysisError, "Could not decode"):
            _decode_uploaded_image(b"not an image")

    def test_missing_bundled_model_prompts_for_checkpoint_upload(self):
        app = AppTest.from_file(
            str(Path(__file__).with_name("streamlit_app.py"))
        )

        with tempfile.TemporaryDirectory() as directory:
            missing_model = Path(directory) / "missing-accident-model.pt"
            with patch(
                "video_accident_tracker.DEFAULT_EVENT_MODEL",
                missing_model,
            ):
                app.run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.checkbox), 0)
        self.assertTrue(
            any(
                "No bundled accident model is installed" in element.value
                for element in app.info
            )
        )
        self.assertIsNotNone(
            app.file_uploader(key="uploaded_event_model")
        )

    def test_bundled_model_is_selected_when_checkpoint_is_available(self):
        app = AppTest.from_file(
            str(Path(__file__).with_name("streamlit_app.py"))
        )

        app.run()

        self.assertTrue(DEFAULT_EVENT_MODEL.is_file())
        self.assertFalse(app.exception)
        self.assertTrue(
            app.checkbox(key="use_bundled_event_model").value
        )
        self.assertFalse(
            any(
                "No bundled accident model is installed" in element.value
                for element in app.info
            )
        )

    def test_image_analysis_uses_prediction_without_cross_image_tracking(self):
        vehicle_model = FakeModel(
            {2: "car"},
            [result(FakeBoxes([[10, 10, 50, 50]], [0.9], [2]))],
        )

        analysis = analyze_frames(
            [VideoFrame(0, 0.0, object())],
            vehicle_model,
            track_road_users=False,
        )

        self.assertEqual(vehicle_model.calls[0][0], "predict")
        self.assertIsNone(analysis["frames"][0]["tracked_objects"][0]["track_id"])

    def test_image_upload_renders_annotated_preview_and_classification(self):
        import cv2

        image = np.full((180, 320, 3), 110, dtype=np.uint8)
        encoded, image_buffer = cv2.imencode(".png", image)
        self.assertTrue(encoded)
        vehicle_model = FakeModel(
            {2: "car"},
            [result(FakeBoxes([[70, 60, 180, 130]], [0.92], [2], [4]))],
        )
        event_model = FakeModel(
            {0: "severe_accident"},
            [result(FakeBoxes([[50, 40, 200, 150]], [0.9], [0]))],
        )

        with tempfile.TemporaryDirectory() as directory:
            app = AppTest.from_file(
                str(Path(__file__).with_name("streamlit_app.py"))
            )
            try:
                with patch(
                    "video_accident_tracker._load_yolo",
                    side_effect=[vehicle_model, event_model],
                ):
                    app.run()
                    app.segmented_control(key="media_type").set_value(
                        "Image"
                    ).run()
                    app.checkbox(key="use_bundled_event_model").uncheck().run()
                    app.file_uploader(key="uploaded_media").upload(
                        "road-scene.png",
                        image_buffer.tobytes(),
                    ).run()
                    app.file_uploader(key="uploaded_event_model").upload(
                        "accident.pt",
                        b"test checkpoint",
                    ).run()
                    app.button(key="analyze_media").click().run()

                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.get("image")), 2)
                    self.assertEqual(len(app.download_button), 1)
                    self.assertIn(
                        ("Model severity", "SEVERE"),
                        [(metric.label, metric.value) for metric in app.metric],
                    )
                    self.assertEqual(len(app.dataframe), 1)
                    self.assertEqual(
                        app.session_state["image_review_results"]["items"][0][
                            "frame"
                        ]["severity"],
                        "SEVERE",
                    )
                    self.assertEqual(
                        app.session_state["image_review_results"]["items"][0][
                            "frame"
                        ]["event_status"],
                        "ACCIDENT_CANDIDATE",
                    )
            finally:
                if "video_review_result" in app.session_state:
                    _cleanup_result_files(
                        app.session_state["video_review_result"]
                    )

    def test_image_batch_renders_grid_and_individual_downloads(self):
        import cv2

        image = np.full((180, 320, 3), 110, dtype=np.uint8)
        encoded, image_buffer = cv2.imencode(".png", image)
        self.assertTrue(encoded)
        vehicle_model = FakeModel(
            {2: "car"},
            [
                result(FakeBoxes([[70, 60, 180, 130]], [0.92], [2])),
                result(FakeBoxes([[75, 65, 185, 135]], [0.91], [2])),
            ],
        )
        event_model = FakeModel(
            {0: "severe_accident"},
            [
                result(FakeBoxes([[50, 40, 200, 150]], [0.9], [0])),
                result(FakeBoxes([[55, 45, 205, 155]], [0.88], [0])),
            ],
        )
        app = AppTest.from_file(
            str(Path(__file__).with_name("streamlit_app.py"))
        )

        try:
            with patch(
                "video_accident_tracker._load_yolo",
                side_effect=[vehicle_model, event_model],
            ):
                app.run()
                app.segmented_control(key="media_type").set_value("Image").run()
                app.checkbox(key="use_bundled_event_model").uncheck().run()
                uploader = app.file_uploader(key="uploaded_media")
                uploader.upload("invalid.png", b"not an image")
                uploader.upload("road-scene-1.png", image_buffer.tobytes())
                uploader.upload("road-scene-2.png", image_buffer.tobytes()).run()
                app.file_uploader(key="uploaded_event_model").upload(
                    "accident.pt",
                    b"test checkpoint",
                ).run()
                app.button(key="analyze_media").click().run(timeout=10)

                self.assertFalse(app.exception)
                result_items = app.session_state["image_review_results"]["items"]
                self.assertEqual(len(result_items), 3)
                self.assertEqual(
                    [
                        item["source_name"]
                        for item in result_items
                    ],
                    ["invalid.png", "road-scene-1.png", "road-scene-2.png"],
                )
                self.assertIn("error", result_items[0])
                self.assertEqual(len(app.get("image")), 2)
                self.assertEqual(len(app.download_button), 2)
                self.assertEqual(
                    [call[0] for call in vehicle_model.calls],
                    ["predict", "predict"],
                )
        finally:
            if "video_review_result" in app.session_state:
                _cleanup_result_files(app.session_state["video_review_result"])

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

    def test_sparse_annotations_hold_through_brief_gaps_then_clear(self):
        class FakeCapture:
            def __init__(self):
                self.images = [
                    np.zeros((300, 640, 3), dtype=np.uint8)
                    for _ in range(15)
                ]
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

            def send(self, image):
                if image is None:
                    return
                self.images.append(image)

            def close(self):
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
        drawing.CAP_PROP_FPS = 1
        fake_imageio_ffmpeg = ModuleType("imageio_ffmpeg")
        fake_imageio_ffmpeg.write_frames = (
            lambda path, size, **settings: writer
        )

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(
                sys.modules,
                {
                    "cv2": drawing,
                    "imageio_ffmpeg": fake_imageio_ffmpeg,
                },
            ):
                annotate_video(
                    Path(directory) / "input.mp4",
                    [
                        {
                            "frame_index": frame_index,
                            "tracked_objects": [
                                {
                                    "bbox_xyxy": [10, 10, 40, 40],
                                    "label": "car",
                                    "track_id": 12,
                                    "confidence": 0.9,
                                }
                            ],
                            "accident_detections": [
                                {
                                    "bbox_xyxy": [5, 5, 45, 45],
                                    "label": "Accident",
                                    "confidence": 0.88,
                                }
                            ],
                            "event_status": "ACCIDENT_CANDIDATE",
                            "severity": "UNKNOWN",
                            "timestamp_seconds": frame_index / 10,
                        }
                        for frame_index in (0, 5, 12)
                    ],
                    Path(directory) / "annotated.webm",
                )

        self.assertEqual(len(writer.images), 15)
        self.assertEqual(len(drawing.rectangles), 65)
        annotated_images = {id(item[0]) for item in drawing.rectangles}
        self.assertTrue(
            all(
                id(writer.images[index]) in annotated_images
                for index in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14)
            )
        )
        self.assertFalse(
            any(
                id(writer.images[index]) in annotated_images
                for index in (10, 11)
            )
        )


if __name__ == "__main__":
    unittest.main()
