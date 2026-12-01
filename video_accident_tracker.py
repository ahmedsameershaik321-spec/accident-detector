"""Frame-by-frame road-user tracking and optional accident-model inference."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EVENT_MODEL = (
    PROJECT_ROOT
    / "models"
    / "accident_yolov8n-negative-best.pt"
)
ROAD_USER_LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
ACCIDENT_TRACK_LABELS = {"bicycle", "car", "motorcycle", "bus", "truck"}
SEVERITY_BY_EVENT_LABEL = {
    "accident": "UNKNOWN",
    "crash": "UNKNOWN",
    "collision": "UNKNOWN",
    "detected_injury": "UNKNOWN",
    "fire": "UNKNOWN",
    "smoke": "UNKNOWN",
    "low_severity": "MINOR",
    "medium_severity": "MODERATE",
    "high_severity": "SEVERE",
    "minor_accident": "MINOR",
    "minor_crash": "MINOR",
    "minor_collision": "MINOR",
    "accident_minor": "MINOR",
    "crash_minor": "MINOR",
    "collision_minor": "MINOR",
    "moderate_accident": "MODERATE",
    "moderate_crash": "MODERATE",
    "moderate_collision": "MODERATE",
    "accident_moderate": "MODERATE",
    "crash_moderate": "MODERATE",
    "collision_moderate": "MODERATE",
    "severe_accident": "SEVERE",
    "severe_crash": "SEVERE",
    "severe_collision": "SEVERE",
    "major_accident": "SEVERE",
    "major_crash": "SEVERE",
    "major_collision": "SEVERE",
    "accident_severe": "SEVERE",
    "crash_severe": "SEVERE",
    "collision_severe": "SEVERE",
    "critical_accident": "CRITICAL",
    "critical_crash": "CRITICAL",
    "critical_collision": "CRITICAL",
    "accident_critical": "CRITICAL",
    "crash_critical": "CRITICAL",
    "collision_critical": "CRITICAL",
}
SEVERITY_COLORS = {
    "MINOR": (55, 180, 90),
    "MODERATE": (0, 165, 255),
    "SEVERE": (35, 35, 235),
    "CRITICAL": (190, 45, 205),
    "UNKNOWN": (145, 145, 145),
    "CONFLICTING_MODEL_LABELS": (0, 140, 255),
}
ACCIDENT_CANDIDATE_COLOR = (35, 35, 235)
ANNOTATION_HOLD_SECONDS = 0.35


class AnalysisError(Exception):
    """Raised when a video or configured detection model cannot be analyzed."""


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    timestamp_seconds: float
    image: Any


def _normalize_label(label: Any) -> str:
    return str(label).strip().lower().replace("-", "_").replace(" ", "_")


def _class_names(model: Any) -> dict[int, str]:
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        entries = names.items()
    elif isinstance(names, (list, tuple)):
        entries = enumerate(names)
    else:
        raise AnalysisError("The YOLO model does not expose class names.")

    parsed: dict[int, str] = {}
    for raw_id, raw_label in entries:
        try:
            class_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise AnalysisError("The YOLO model has an invalid class ID.") from exc
        if class_id < 0:
            raise AnalysisError("The YOLO model has a negative class ID.")
        parsed[class_id] = str(raw_label).strip()
    if not parsed:
        raise AnalysisError("The YOLO model has no class names.")
    return parsed


def _model_class_ids(model: Any, accepted_labels: set[str]) -> dict[int, str]:
    return {
        class_id: label
        for class_id, label in _class_names(model).items()
        if _normalize_label(label) in accepted_labels
    }


def _values(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise AnalysisError("The YOLO model returned malformed box data.")
    return list(value)


def _parse_detections(result: Any, class_labels: dict[int, str]) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    coordinates = _values(getattr(boxes, "xyxy", None))
    confidences = _values(getattr(boxes, "conf", None))
    class_ids = _values(getattr(boxes, "cls", None))
    track_ids = _values(getattr(boxes, "id", None))
    if not (len(coordinates) == len(confidences) == len(class_ids)):
        raise AnalysisError("The YOLO model returned inconsistent box data.")

    detections = []
    for index, (bbox, raw_confidence, raw_class_id) in enumerate(
        zip(coordinates, confidences, class_ids, strict=True)
    ):
        try:
            class_id = int(raw_class_id)
            confidence = float(raw_confidence)
            parsed_bbox = [float(coordinate) for coordinate in bbox]
        except (TypeError, ValueError, OverflowError) as exc:
            raise AnalysisError("The YOLO model returned invalid detection values.") from exc
        if (
            len(parsed_bbox) != 4
            or not all(math.isfinite(value) for value in parsed_bbox)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
            or parsed_bbox[0] > parsed_bbox[2]
            or parsed_bbox[1] > parsed_bbox[3]
        ):
            raise AnalysisError("The YOLO model returned an invalid bounding box.")

        label = class_labels.get(class_id)
        if label is None:
            continue
        raw_track_id = track_ids[index] if index < len(track_ids) else None
        try:
            track_id = int(raw_track_id) if raw_track_id is not None else None
        except (TypeError, ValueError, OverflowError) as exc:
            raise AnalysisError("The YOLO model returned an invalid track ID.") from exc
        detections.append(
            {
                "class_id": class_id,
                "label": label,
                "confidence": round(confidence, 6),
                "bbox_xyxy": [round(value, 2) for value in parsed_bbox],
                "track_id": track_id,
            }
        )
    return detections


def _run_model(
    model: Any,
    method: str,
    image: Any,
    class_ids: list[int],
    confidence: float,
    iou: float,
    image_size: int,
    device: str | None,
    half_precision: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "source": image,
        "classes": class_ids,
        "conf": confidence,
        "iou": iou,
        "imgsz": image_size,
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    if half_precision:
        kwargs["half"] = True
    if method == "track":
        kwargs.update({"persist": True, "tracker": "bytetrack.yaml"})
    try:
        results = getattr(model, method)(**kwargs)
    except Exception as exc:
        raise AnalysisError(f"YOLO {method} inference failed.") from exc
    if not results:
        return None
    return results[0]


def _frame_severity(event_detections: list[dict[str, Any]]) -> str:
    severities = {
        SEVERITY_BY_EVENT_LABEL[_normalize_label(item["label"])]
        for item in event_detections
    }
    severities.discard("UNKNOWN")
    if len(severities) > 1:
        return "CONFLICTING_MODEL_LABELS"
    return next(iter(severities), "UNKNOWN")


def _intersects(first: list[float], second: list[float]) -> bool:
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def vehicles_in_candidate_region(
    frame_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return vehicle-class tracks overlapping an accident-model box."""
    if frame_data["event_status"] != "ACCIDENT_CANDIDATE":
        return []
    event_boxes = [
        detection["bbox_xyxy"]
        for detection in frame_data["accident_detections"]
    ]
    return [
        tracked
        for tracked in frame_data["tracked_objects"]
        if _normalize_label(tracked["label"]) in ACCIDENT_TRACK_LABELS
        and any(
            _intersects(tracked["bbox_xyxy"], event_box)
            for event_box in event_boxes
        )
    ]


def _pixel_box(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    if len(box) != 4 or width <= 0 or height <= 0:
        raise AnalysisError("Cannot draw an invalid bounding box.")
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    return (
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
        max(0, min(width - 1, x2)),
        max(0, min(height - 1, y2)),
    )


def _format_timestamp(seconds: float) -> str:
    total_milliseconds = max(0, round(seconds * 1000))
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    minutes, seconds_part = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds_part:02}.{milliseconds:03}"


def _fit_panel_text(text: str, max_characters: int) -> str:
    if len(text) <= max_characters:
        return text
    if max_characters <= 3:
        return text[:max_characters]
    return f"{text[:max_characters - 3]}..."


def _outlined_text(
    image: Any,
    text: str,
    origin: tuple[int, int],
    cv2: Any,
    *,
    scale: float = 0.5,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (12, 15, 20),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_incident_panel(
    image: Any,
    frame_data: dict[str, Any],
    cv2: Any,
) -> None:
    height, width = image.shape[:2]
    if width < 100 or height < 60:
        return

    severity = frame_data["severity"]
    accent = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["UNKNOWN"])
    if severity == "UNKNOWN":
        accent = ACCIDENT_CANDIDATE_COLOR
    severity_label = severity.replace("_", " ")
    event_names = sorted(
        {
            _normalize_label(item["label"]).replace("_", " ").upper()
            for item in frame_data["accident_detections"]
        }
    )
    event_name = ", ".join(event_names) if event_names else "ACCIDENT"
    best_score = max(
        (item["confidence"] for item in frame_data["accident_detections"]),
        default=0.0,
    )

    panel_width = min(360, width - 20)
    panel_height = min(64, height - 20)
    panel_x = width - panel_width - 10
    panel_y = 10
    font_scale = min(0.55, max(0.34, width / 1300))
    max_characters = max(12, int((panel_width - 24) / (font_scale * 9)))
    lines = [
        _fit_panel_text(
            f"ACCIDENT CANDIDATE | {severity_label}",
            max_characters,
        ),
        _fit_panel_text(
            (
                f"{event_name} | "
                f"{_format_timestamp(frame_data['timestamp_seconds'])} | "
                f"{best_score:.2f}"
            ),
            max_characters,
        ),
    ]

    cv2.rectangle(
        image,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (23, 28, 37),
        -1,
    )
    cv2.rectangle(
        image,
        (panel_x, panel_y),
        (panel_x + 5, panel_y + panel_height),
        accent,
        -1,
    )
    cv2.rectangle(
        image,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (78, 88, 102),
        1,
    )
    line_height = max(14, min(24, (panel_height - 12) // 2))
    for index, line in enumerate(lines):
        baseline = panel_y + 8 + (index + 1) * line_height
        _outlined_text(
            image,
            line,
            (panel_x + 16, baseline),
            cv2,
            scale=font_scale,
            color=accent if index == 0 else (235, 239, 244),
            thickness=1,
        )


def draw_frame_annotations(image: Any, frame_data: dict[str, Any], cv2: Any) -> Any:
    """Draw event boxes with one compact panel to prevent text collisions."""
    height, width = image.shape[:2]
    is_candidate = frame_data["event_status"] == "ACCIDENT_CANDIDATE"
    if not is_candidate:
        return image
    candidate_vehicles = vehicles_in_candidate_region(frame_data)

    severity = frame_data["severity"]
    severity_color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["UNKNOWN"])
    if severity == "UNKNOWN":
        severity_color = ACCIDENT_CANDIDATE_COLOR
    for detection in frame_data["accident_detections"]:
        pixel_box = _pixel_box(detection["bbox_xyxy"], width, height)
        cv2.rectangle(
            image,
            pixel_box[:2],
            pixel_box[2:],
            severity_color,
            2,
        )

    for tracked in candidate_vehicles:
        pixel_box = _pixel_box(tracked["bbox_xyxy"], width, height)
        cv2.rectangle(
            image,
            pixel_box[:2],
            pixel_box[2:],
            (220, 230, 235),
            1,
        )

    _draw_incident_panel(image, frame_data, cv2)
    return image


def annotate_video(
    video_path: Path,
    analysis_frames: list[dict[str, Any]],
    output_path: Path,
    *,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> None:
    """Write a browser-compatible annotated WebM or copy the untouched source."""
    if video_path.resolve() == output_path.resolve():
        raise AnalysisError("Annotated video path must not overwrite the input.")
    has_candidates = any(
        frame["event_status"] == "ACCIDENT_CANDIDATE"
        for frame in analysis_frames
    )
    if not has_candidates:
        if (
            video_path.suffix
            and output_path.suffix.lower() != video_path.suffix.lower()
        ):
            raise AnalysisError(
                "When no candidate overlays are written, the output extension "
                "must match the source video."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video_path, output_path)
        return
    if output_path.suffix.lower() != ".webm":
        raise AnalysisError(
            "Annotated videos with overlays use browser-compatible WebM; "
            "choose an output path ending in .webm."
        )
    try:
        import cv2
    except ImportError as exc:
        raise AnalysisError(
            "OpenCV is required to write an annotated video."
        ) from exc
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise AnalysisError(
            "imageio-ffmpeg is required to encode browser-compatible WebM."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_indices = [frame["frame_index"] for frame in analysis_frames]
    frames_by_index = {
        frame["frame_index"]: frame for frame in analysis_frames
    }
    if (
        len(frames_by_index) != len(analysis_frames)
        or any(index < 0 for index in frame_indices)
        or frame_indices != sorted(frame_indices)
    ):
        raise AnalysisError("Analysis frames are not uniquely indexed.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise AnalysisError(f"Could not reopen video for annotation: {video_path}")

    writer = None
    try:
        ok, image = capture.read()
        if not ok or image is None:
            raise AnalysisError("Could not decode the video for annotation.")
        height, width = image.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        overlay_hold_frames = math.ceil(fps * ANNOTATION_HOLD_SECONDS)
        raw_frame_count = float(
            capture.get(getattr(cv2, "CAP_PROP_FRAME_COUNT", -1))
        )
        total_frames = (
            int(raw_frame_count)
            if math.isfinite(raw_frame_count) and raw_frame_count > 0
            else None
        )
        writer = imageio_ffmpeg.write_frames(
            output_path,
            (width, height),
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            fps=fps,
            quality=9,
            codec="libvpx",
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-deadline", "realtime", "-cpu-used", "5"],
        )
        writer.send(None)

        frame_index = 0
        active_candidate_frame = None
        active_candidate_until = -1
        while ok:
            if image.shape[:2] != (height, width):
                raise AnalysisError("Video dimensions changed during annotation.")
            frame_data = frames_by_index.get(frame_index)
            if frame_data is not None and (
                frame_data["event_status"] == "ACCIDENT_CANDIDATE"
            ):
                active_candidate_frame = frame_data
                active_candidate_until = frame_index + overlay_hold_frames
            elif frame_index > active_candidate_until:
                active_candidate_frame = None

            output_frame = (
                draw_frame_annotations(image, active_candidate_frame, cv2)
                if active_candidate_frame is not None
                else image
            )
            if not output_frame.flags.c_contiguous:
                output_frame = output_frame.copy()
            writer.send(output_frame)
            frame_index += 1
            if progress_callback is not None and frame_index % max(
                1, round(fps)
            ) == 0:
                progress_callback(frame_index, total_frames)
            ok, image = capture.read()

        if any(index >= frame_index for index in frames_by_index):
            raise AnalysisError(
                "Analysis contains a frame index outside the input video."
            )
        if progress_callback is not None:
            progress_callback(frame_index, total_frames)
    finally:
        if writer is not None:
            writer.close()
        capture.release()


def analyze_frames(
    frames: Iterable[VideoFrame],
    vehicle_model: Any,
    event_model: Any | None = None,
    *,
    device: str | None = None,
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int = 640,
    half_precision: bool = False,
    track_road_users: bool = True,
) -> dict[str, Any]:
    """Analyze supplied frames, optionally tracking road users across frames."""
    if not 0 <= confidence <= 1 or not 0 <= iou <= 1 or image_size <= 0:
        raise ValueError("Confidence, IoU, and image size are outside valid ranges.")

    vehicle_classes = _model_class_ids(vehicle_model, ROAD_USER_LABELS)
    if not vehicle_classes:
        raise AnalysisError(
            "The tracking model must include road-user classes by name "
            "(person, bicycle, car, motorcycle, bus, or truck)."
        )
    event_classes: dict[int, str] = {}
    if event_model is not None:
        event_classes = _model_class_ids(
            event_model,
            set(SEVERITY_BY_EVENT_LABEL),
        )
        if not event_classes:
            raise AnalysisError(
                "The event model has no recognized accident, incident-cue, or "
                "severity classes. Supported labels include accident, crash, "
                "collision, detected-injury, fire, smoke, and low/medium/high "
                "severity."
            )

    output_frames = []
    previous_frame_index = -1
    previous_timestamp = -1.0
    for frame in frames:
        if (
            frame.frame_index <= previous_frame_index
            or not math.isfinite(frame.timestamp_seconds)
            or frame.timestamp_seconds < 0
            or frame.timestamp_seconds < previous_timestamp
        ):
            raise AnalysisError("Video frame indexes or timestamps are invalid.")
        previous_frame_index = frame.frame_index
        previous_timestamp = frame.timestamp_seconds

        tracked_result = _run_model(
            vehicle_model,
            "track" if track_road_users else "predict",
            frame.image,
            list(vehicle_classes),
            confidence,
            iou,
            image_size,
            device,
            half_precision,
        )
        tracked_objects = (
            _parse_detections(tracked_result, vehicle_classes)
            if tracked_result is not None
            else []
        )

        event_result = (
            _run_model(
                event_model,
                "predict",
                frame.image,
                list(event_classes),
                confidence,
                iou,
                image_size,
                device,
                half_precision,
            )
            if event_model is not None
            else None
        )
        event_detections = (
            _parse_detections(event_result, event_classes)
            if event_result is not None
            else []
        )
        output_frames.append(
            {
                "frame_index": frame.frame_index,
                "timestamp_seconds": round(frame.timestamp_seconds, 3),
                "tracked_objects": tracked_objects,
                "accident_detections": event_detections,
                "event_status": (
                    "ACCIDENT_CANDIDATE"
                    if event_detections
                    else "NO_EVENT_DETECTION"
                    if event_model is not None
                    else "UNKNOWN"
                ),
                "severity": _frame_severity(event_detections),
                "human_review_required": True,
            }
        )

    if not output_frames:
        raise AnalysisError("The video contains no decodable frames.")
    candidate_frames = sum(
        frame["event_status"] == "ACCIDENT_CANDIDATE"
        for frame in output_frames
    )
    return {
        "summary": {
            "frames_processed": len(output_frames),
            "tracked_object_detections": sum(
                len(frame["tracked_objects"]) for frame in output_frames
            ),
            "accident_candidate_frames": candidate_frames,
            "vehicle_model": getattr(vehicle_model, "model_name", None),
            "event_model": (
                getattr(event_model, "model_name", None)
                if event_model is not None
                else None
            ),
            "severity_is_model_output_not_a_validated_assessment": True,
            "human_review_required": True,
        },
        "frames": output_frames,
        "limitations": [
            "YOLO26n detects road users; it is not an accident classifier.",
            "No event model means accident status and severity are UNKNOWN.",
            "A model's labels and scores are not validated accident or injury truth.",
            "Review candidate frames manually; do not use this output for emergency dispatch.",
        ],
    }


def _load_yolo(weights: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise AnalysisError(
            "Could not import Ultralytics or one of its dependencies: "
            f"{type(exc).__name__}: {exc}. Check the deployment environment."
        ) from exc

    weight_path = Path(weights).expanduser()
    if not weight_path.exists() and not weight_path.suffix:
        checkpoint_path = weight_path.with_suffix(".pt")
        if checkpoint_path.is_file():
            weight_path = checkpoint_path
    resolved_weights = str(weight_path) if weight_path.is_file() else weights
    model_name = Path(resolved_weights).name or weights
    try:
        model = YOLO(resolved_weights)
    except Exception as exc:
        raise AnalysisError(
            f"Could not load YOLO model '{model_name}': "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    model.model_name = model_name
    return model


def analyze_video(
    video_path: Path,
    vehicle_model: Any,
    event_model: Any | None = None,
    *,
    device: str | None = None,
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int = 640,
    frame_stride: int = 1,
    half_precision: bool = False,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> dict[str, Any]:
    if not isinstance(frame_stride, int) or frame_stride < 1:
        raise ValueError("Frame stride must be a positive integer.")
    try:
        import cv2
    except ImportError as exc:
        raise AnalysisError(
            "OpenCV is required. Install the tool's requirements.txt first."
        ) from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise AnalysisError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    raw_frame_count = float(
        capture.get(getattr(cv2, "CAP_PROP_FRAME_COUNT", -1))
    )
    total_frames = (
        int(raw_frame_count)
        if math.isfinite(raw_frame_count) and raw_frame_count > 0
        else None
    )

    decoded_frame_count = 0

    def decoded_frames() -> Iterable[VideoFrame]:
        nonlocal decoded_frame_count
        frame_index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            decoded_frame_count += 1
            if progress_callback is not None and (
                decoded_frame_count % max(1, frame_stride * 5) == 0
                or decoded_frame_count == total_frames
            ):
                progress_callback(decoded_frame_count, total_frames)
            if frame_index % frame_stride == 0:
                reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                timestamp = (
                    reported_ms / 1000
                    if math.isfinite(reported_ms) and reported_ms > 0
                    else frame_index / fps
                )
                yield VideoFrame(frame_index, timestamp, image)
            frame_index += 1

    try:
        analysis = analyze_frames(
            decoded_frames(),
            vehicle_model,
            event_model,
            device=device,
            confidence=confidence,
            iou=iou,
            image_size=image_size,
            half_precision=half_precision,
        )
        if progress_callback is not None and decoded_frame_count:
            progress_callback(decoded_frame_count, total_frames)
        analysis["summary"]["video_frames_decoded"] = decoded_frame_count
        analysis["summary"]["frame_stride"] = frame_stride
        return analysis
    finally:
        capture.release()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track road users and detect accident candidates per frame."
    )
    parser.add_argument("video", type=Path, help="Path to the input video.")
    parser.add_argument(
        "--vehicle-model",
        default="yolo26n.pt",
        help="Ultralytics-compatible road-user YOLO weights (default: yolo26n.pt).",
    )
    event_model_group = parser.add_mutually_exclusive_group()
    event_model_group.add_argument(
        "--event-model",
        default=str(DEFAULT_EVENT_MODEL),
        help=(
            "YOLO event weights (default: models/accident_yolov8n-negative-best.pt). "
            "Recognized labels include accident/crash/collision, incident cues "
            "(detected-injury, fire, smoke), and low/medium/high severity."
        ),
    )
    event_model_group.add_argument(
        "--no-event-model",
        action="store_true",
        help="Disable event detection and only track road users.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON output path (default: <video-name>.analysis.json).",
    )
    parser.add_argument(
        "--annotated-video",
        type=Path,
        help=(
            "Annotated video path. Use .webm when overlays are produced; "
            "without candidates, the source video is copied unchanged."
        ),
    )
    parser.add_argument("--device", help="Inference device, for example cpu or 0.")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use half precision on a compatible GPU.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help=(
            "Run detection on every Nth frame; higher values are faster but "
            "can miss short events (default: 1)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Input video does not exist: {video_path}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else video_path.with_name(f"{video_path.stem}.analysis.json")
    )
    requested_annotated_path = (
        args.annotated_video.expanduser().resolve()
        if args.annotated_video
        else None
    )
    if output_path == video_path or requested_annotated_path == video_path:
        parser.error("Output paths must not overwrite the input video.")
    if output_path == requested_annotated_path:
        parser.error("JSON and annotated-video outputs must use different paths.")
    if (
        not 0 <= args.confidence <= 1
        or not 0 <= args.iou <= 1
        or args.image_size <= 0
        or args.frame_stride <= 0
    ):
        parser.error(
            "Confidence and IoU must be in [0, 1]; image size and frame stride "
            "must be positive."
        )

    try:
        vehicle_model = _load_yolo(args.vehicle_model)
        event_model = (
            None if args.no_event_model else _load_yolo(args.event_model)
        )
        result = analyze_video(
            video_path,
            vehicle_model,
            event_model,
            device=args.device,
            confidence=args.confidence,
            iou=args.iou,
            image_size=args.image_size,
            frame_stride=args.frame_stride,
            half_precision=args.half,
        )
        has_candidates = result["summary"]["accident_candidate_frames"] > 0
        annotated_path = requested_annotated_path
        if annotated_path is None:
            output_suffix = (
                ".webm"
                if has_candidates
                else video_path.suffix.lower() or ".mp4"
            )
            annotated_path = video_path.with_name(
                f"{video_path.stem}.annotated{output_suffix}"
            )
        if output_path == annotated_path:
            parser.error("JSON and annotated-video outputs must use different paths.")
        annotate_video(video_path, result["frames"], annotated_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(result, output_file, indent=2, allow_nan=False)
            output_file.write("\n")
    except (AnalysisError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")

    print(
        f"Analyzed {result['summary']['frames_processed']} of "
        f"{result['summary']['video_frames_decoded']} decoded frames."
    )
    print(f"Results: {output_path}")
    print(f"Annotated video: {annotated_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
