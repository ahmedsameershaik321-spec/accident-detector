"""Streamlit interface for the standalone video accident tracker."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from video_accident_tracker import (
    DEFAULT_EVENT_MODEL,
    AnalysisError,
    _load_yolo,
    analyze_frames,
    analyze_video,
    annotate_video,
    VideoFrame,
    draw_frame_annotations,
    vehicles_in_candidate_region,
)

ANALYSIS_PROFILES = {
    "Fast": {"frame_stride": 3, "image_size": 416},
    "Balanced": {"frame_stride": 2, "image_size": 512},
    "Thorough": {"frame_stride": 1, "image_size": 640},
}
VIDEO_MIME_TYPES = {
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}
IMAGE_EXTENSIONS = ["bmp", "jpg", "jpeg", "png", "webp"]
MAX_IMAGE_PIXELS = 40_000_000
MAX_BATCH_IMAGES = 20
MAX_BATCH_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_PREVIEW_DIMENSION = 1600


def _format_box(box: list[float]) -> str:
    return "[" + ", ".join(f"{coordinate:.1f}" for coordinate in box) + "]"


def _video_mime_type(path: Path) -> str:
    try:
        return VIDEO_MIME_TYPES[path.suffix.lower()]
    except KeyError as exc:
        raise AnalysisError(
            "Unsupported video format for browser playback: "
            f"{path.suffix or '(no extension)'}"
        ) from exc


def _decode_uploaded_image(image_bytes: bytes) -> tuple[Any, Any]:
    if not image_bytes:
        raise AnalysisError("The uploaded image is empty.")
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise AnalysisError(
            "OpenCV, NumPy, and Pillow are required to analyze images."
        ) from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as source_image:
            if source_image.format not in {"BMP", "JPEG", "PNG", "WEBP"}:
                raise AnalysisError("Use a BMP, JPEG, PNG, or WebP image.")
            width, height = source_image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise AnalysisError(
                    "Image dimensions must be valid and no larger than "
                    "40 megapixels."
                )
            oriented_image = ImageOps.exif_transpose(source_image)
            rgb_image = np.asarray(oriented_image.convert("RGB")).copy()
    except (
        Image.UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
    ) as exc:
        raise AnalysisError(
            "Could not decode the uploaded image. Check that the file is a "
            "valid BMP, JPEG, PNG, or WebP image."
        ) from exc
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR), cv2


def _encode_annotated_image(
    image: Any,
    cv2: Any,
) -> tuple[bytes, bytes]:
    encoded, buffer = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise AnalysisError("Could not encode the annotated image.")
    full_image_bytes = buffer.tobytes()

    height, width = image.shape[:2]
    scale = min(
        1.0,
        MAX_PREVIEW_DIMENSION / max(height, width),
    )
    if scale == 1.0:
        return full_image_bytes, full_image_bytes

    preview_image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    encoded, preview_buffer = cv2.imencode(
        ".png",
        preview_image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise AnalysisError("Could not encode the annotated image preview.")
    return full_image_bytes, preview_buffer.tobytes()


def _show_loading_skeleton(st: Any, label: str) -> Any:
    placeholder = st.empty()
    placeholder.markdown(
        f"""
        <div class="crashsense-loading-skeleton" role="status"
             aria-label="{label}" aria-live="polite">
            <span class="crashsense-skeleton-bar"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return placeholder


def _cleanup_result_files(result: dict[str, Any]) -> None:
    for key in (
        "source_video_path",
        "analysis_frames_path",
        "annotated_video_path",
        "video_path",
    ):
        value = result.get(key)
        if value:
            path = Path(value)
            if path.is_file():
                path.unlink()


def _write_upload(uploaded_file: Any, destination: Path) -> None:
    uploaded_file.seek(0)
    with destination.open("wb") as output_file:
        shutil.copyfileobj(uploaded_file, output_file)
    uploaded_file.seek(0)


def _save_uploaded_checkpoint(
    uploaded_file: Any,
    directory: Path,
    role: str,
) -> Path:
    filename = Path(uploaded_file.name).name
    if Path(filename).suffix.lower() != ".pt":
        raise AnalysisError(f"The {role} checkpoint must be a .pt file.")

    checkpoint_path = directory / f"{role}-{filename}"
    _write_upload(uploaded_file, checkpoint_path)
    if checkpoint_path.stat().st_size == 0:
        raise AnalysisError(f"The uploaded {role} checkpoint is empty.")
    return checkpoint_path


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def build_classification_rows(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Create one detail row for each accident-candidate frame."""
    rows = []
    for frame in analysis["frames"]:
        if frame["event_status"] != "ACCIDENT_CANDIDATE":
            continue

        event_details = "; ".join(
            (
                f"{item['label']} (score {item['confidence']:.3f}, "
                f"box {_format_box(item['bbox_xyxy'])})"
            )
            for item in frame["accident_detections"]
        )
        vehicle_details = "; ".join(
            (
                f"{item['label']} #{item['track_id'] if item['track_id'] is not None else 'n/a'} "
                f"(score {item['confidence']:.3f}, box {_format_box(item['bbox_xyxy'])})"
            )
            for item in vehicles_in_candidate_region(frame)
        )
        rows.append(
            {
                "Frame": frame["frame_index"],
                "Time (seconds)": frame["timestamp_seconds"],
                "Classification": "ACCIDENT CANDIDATE",
                "Severity": frame["severity"],
                "Event detections (class, score, box)": (
                    event_details or "No event box details"
                ),
                "Vehicles in candidate region (class, track, score, box)": (
                    vehicle_details or "No vehicle box overlap"
                ),
            }
        )
    return rows


def run_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="CrashSense | Video intelligence",
        page_icon=":material/traffic:",
        layout="wide",
    )
    st.html(
        """
        <style>
        .st-key-crashsense_hero {
            background:
                radial-gradient(ellipse at 82% 10%, rgba(217, 119, 87, .16), transparent 38%),
                linear-gradient(132deg, rgba(255, 255, 255, .98), rgba(240, 238, 230, .96));
            border: 1px solid rgba(217, 119, 87, .24);
            box-shadow: 0 20px 52px rgba(38, 31, 26, .10), inset 0 1px rgba(255, 255, 255, .8);
            transform: perspective(1200px) rotateX(1deg);
            transition: transform 220ms ease, box-shadow 220ms ease;
        }
        .st-key-crashsense_hero:hover {
            transform: perspective(1200px) rotateX(0deg) translateY(-3px);
            box-shadow: 0 26px 62px rgba(38, 31, 26, .15), inset 0 1px rgba(255, 255, 255, .9);
        }
        .crashsense-loading-skeleton {
            margin: 4px 0 8px;
        }
        .crashsense-skeleton-bar {
            display: block;
            width: min(220px, 35%);
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #eeeae2 25%, #f8f6f1 45%, #eeeae2 65%);
            background-size: 220% 100%;
            animation: crashsense-shimmer 1.3s ease-in-out infinite;
        }
        @keyframes crashsense-shimmer {
            from { background-position: 100% 0; }
            to { background-position: -100% 0; }
        }
        @media (prefers-reduced-motion: reduce) {
            .st-key-crashsense_hero,
            .crashsense-skeleton-bar {
                transition: none;
                animation: none;
            }
        }
        </style>
        """
    )

    with st.container(border=True, key="crashsense_hero"):
        st.badge("ROAD INCIDENT ANALYSIS", icon=":material/radar:", color="orange")
        st.title("CrashSense media review")

    with st.container(border=True):
        st.subheader("Configure analysis")
        media_type = st.segmented_control(
            "Input type",
            ["Video", "Image"],
            default="Video",
            key="media_type",
        )
        if media_type == "Image":
            uploaded_media = st.file_uploader(
                "Accident images",
                type=IMAGE_EXTENSIONS,
                key="uploaded_media",
                accept_multiple_files=True,
                max_upload_size=20,
                help=(
                    "Upload 1-20 images, up to 20 MB each and 100 MB total. "
                    "Batch results are analyzed locally."
                ),
            )
        else:
            uploaded_media = st.file_uploader(
                "Road video",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="uploaded_media",
                help="Upload a road video to analyze locally with the selected YOLO models.",
            )
        uploaded_files = (
            uploaded_media
            if isinstance(uploaded_media, list)
            else [uploaded_media] if uploaded_media is not None else []
        )
        input_columns = st.columns(2)
        with input_columns[0]:
            vehicle_model_mode = st.segmented_control(
                "Road-user model source",
                ["Model name or path", "Upload .pt"],
                default="Model name or path",
            )
            uploaded_vehicle_model = None
            vehicle_model_path = ""
            if vehicle_model_mode == "Upload .pt":
                uploaded_vehicle_model = st.file_uploader(
                    "Road-user detection checkpoint (.pt)",
                    type=["pt"],
                    help=(
                        "The checkpoint must be a YOLO detector with road-user "
                        "classes such as car, bus, or truck. Upload trusted files only."
                    ),
                )
            else:
                vehicle_model_path = st.text_input(
                    "Vehicle-tracking model name or path",
                    value="yolo26n.pt",
                    help="Use a local path, model name, or a path without the .pt suffix.",
                )
            use_bundled_model = False
            if DEFAULT_EVENT_MODEL.is_file():
                use_bundled_model = st.checkbox(
                    "Use bundled accident model",
                    value=True,
                    key="use_bundled_event_model",
                )
            else:
                st.info(
                    "No bundled accident model is installed. Upload a trusted "
                    "`.pt` checkpoint, or place "
                    f"`{DEFAULT_EVENT_MODEL.name}` in the project's `models` "
                    "folder."
                )
            uploaded_event_model = None
            if not use_bundled_model:
                uploaded_event_model = st.file_uploader(
                    "Accident-detection checkpoint (.pt)",
                    type=["pt"],
                    key="uploaded_event_model",
                    help=(
                        "Supports accident/crash/collision classes and "
                        "accident-evaluator labels such as detected-injury, "
                        "fire, smoke, and low/medium/high severity. Upload "
                        "trusted files only."
                    ),
                )
        with input_columns[1]:
            profile = st.selectbox(
                "Analysis profile",
                list(ANALYSIS_PROFILES),
                index=0,
                help=(
                    "Fast and balanced profiles sample frames and use a "
                    "smaller inference size. Thorough analyzes every frame."
                ),
            )
            device_label = st.selectbox(
                "Inference device",
                ["Auto", "CPU", "GPU 0"],
                help="GPU 0 uses CUDA when available; Auto lets Ultralytics choose.",
            )

        submitted = st.button(
            f"Analyze {media_type.lower()}",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="analyze_media",
        )

    if submitted:
        if not uploaded_files:
            st.error(
                f"Choose at least one {media_type.lower()} file before starting analysis."
            )
        elif media_type == "Image" and len(uploaded_files) > MAX_BATCH_IMAGES:
            st.error(f"Choose no more than {MAX_BATCH_IMAGES} images per batch.")
        elif (
            media_type == "Image"
            and sum(uploaded_file.size for uploaded_file in uploaded_files)
            > MAX_BATCH_UPLOAD_BYTES
        ):
            st.error("The combined image upload size must be no more than 100 MB.")
        elif vehicle_model_mode == "Upload .pt" and uploaded_vehicle_model is None:
            st.error("Upload a road-user detection checkpoint (.pt) first.")
        elif (
            vehicle_model_mode == "Model name or path"
            and not vehicle_model_path.strip()
        ):
            st.error("Enter a vehicle-tracking model path or model name.")
        elif not use_bundled_model and uploaded_event_model is None:
            st.error("Upload an accident-detection checkpoint (.pt) first.")
        elif use_bundled_model and not DEFAULT_EVENT_MODEL.is_file():
            st.error(f"Bundled accident model not found: {DEFAULT_EVENT_MODEL}")
        else:
            for result_key in (
                "video_review_result",
                "image_review_results",
                "image_review_result",
            ):
                previous_result = st.session_state.pop(result_key, None)
                if previous_result:
                    _cleanup_result_files(previous_result)

            source_video_path: Path | None = None
            analysis_frames_path: Path | None = None
            image_results: list[dict[str, Any]] = []
            image_rows: list[dict[str, Any]] = []
            media_name = media_type.lower()
            loading_skeleton = _show_loading_skeleton(
                st,
                f"Analyzing uploaded {media_name}",
            )
            progress_bar = st.progress(
                0,
                text=f"Preparing the {media_name}...",
            )
            try:
                if media_type == "Video":
                    uploaded_video = uploaded_files[0]
                    video_suffix = Path(uploaded_video.name).suffix.lower()
                    source_file = tempfile.NamedTemporaryFile(
                        prefix="crashsense-source-",
                        suffix=video_suffix,
                        delete=False,
                    )
                    source_path = Path(source_file.name)
                    source_video_path = source_path
                    source_file.close()
                    _write_upload(uploaded_video, source_path)

                with tempfile.TemporaryDirectory(
                    prefix="crashsense-streamlit-"
                ) as temporary_directory:
                    working_directory = Path(temporary_directory)

                    if vehicle_model_mode == "Upload .pt":
                        vehicle_weights = str(
                            _save_uploaded_checkpoint(
                                uploaded_vehicle_model,
                                working_directory,
                                "road-user",
                            )
                        )
                    else:
                        vehicle_weights = vehicle_model_path.strip()

                    if use_bundled_model:
                        event_model_path = DEFAULT_EVENT_MODEL
                    else:
                        event_model_path = _save_uploaded_checkpoint(
                            uploaded_event_model,
                            working_directory,
                            "accident",
                        )

                    settings = ANALYSIS_PROFILES[profile]
                    device = (
                        None if device_label == "Auto" else
                        "cpu" if device_label == "CPU" else "0"
                    )
                    half_precision = (
                        device_label != "CPU" and _cuda_available()
                    )
                    with st.status(
                        f"Preparing {media_name} analysis",
                        expanded=True,
                    ) as status:
                        st.write("Loading road-user and accident models...")
                        progress_bar.progress(0.03, text="Loading detection models...")
                        vehicle_model = _load_yolo(vehicle_weights)
                        event_model = _load_yolo(str(event_model_path))
                        st.write("Running detection and classification...")
                        progress_bar.progress(
                            0.05,
                            text=f"Analyzing {media_name}...",
                        )

                        if media_type == "Image":
                            total_images = len(uploaded_files)
                            st.write(
                                f"Analyzing {total_images} image"
                                f"{'s' if total_images != 1 else ''}..."
                            )
                            for index, uploaded_image in enumerate(
                                uploaded_files,
                                start=1,
                            ):
                                progress_bar.progress(
                                    0.05 + 0.9 * (index - 1) / total_images,
                                    text=(
                                        f"Analyzing image {index} of "
                                        f"{total_images}..."
                                    ),
                                )
                                image_bytes = uploaded_image.getvalue()
                                try:
                                    decoded_image, image_cv2 = (
                                        _decode_uploaded_image(image_bytes)
                                    )
                                except AnalysisError as exc:
                                    image_results.append(
                                        {
                                            "source_name": uploaded_image.name,
                                            "error": str(exc),
                                        }
                                    )
                                    continue

                                analysis = analyze_frames(
                                    [VideoFrame(0, 0.0, decoded_image)],
                                    vehicle_model,
                                    event_model,
                                    device=device,
                                    image_size=settings["image_size"],
                                    half_precision=half_precision,
                                    track_road_users=False,
                                )
                                annotated_image = draw_frame_annotations(
                                    decoded_image,
                                    analysis["frames"][0],
                                    image_cv2,
                                )
                                full_image_bytes, preview_image_bytes = (
                                    _encode_annotated_image(
                                        annotated_image,
                                        image_cv2,
                                    )
                                )
                                frame = analysis["frames"][0]
                                image_results.append(
                                    {
                                        "source_name": uploaded_image.name,
                                        "original_image_bytes": (
                                            image_bytes
                                            if total_images == 1
                                            else None
                                        ),
                                        "annotated_image_bytes": full_image_bytes,
                                        "preview_image_bytes": preview_image_bytes,
                                        "frame": frame,
                                    }
                                )
                                image_rows.extend(
                                    {
                                        "Image": uploaded_image.name,
                                        **row,
                                    }
                                    for row in build_classification_rows(analysis)
                                )
                                progress_bar.progress(
                                    0.05 + 0.9 * index / total_images,
                                    text=(
                                        f"Completed image {index} of "
                                        f"{total_images}."
                                    ),
                                )

                            status.update(
                                label="Image batch analysis complete",
                                state="complete",
                                expanded=False,
                            )
                        else:
                            if source_video_path is None:
                                raise AnalysisError(
                                    "The uploaded video was not prepared."
                                )

                            def update_progress(
                                decoded_frames: int,
                                total_frames: int | None,
                            ) -> None:
                                if total_frames:
                                    progress_bar.progress(
                                        min(
                                            0.05 + 0.9 * decoded_frames / total_frames,
                                            0.95,
                                        ),
                                        text=(
                                            f"Analyzing video · {decoded_frames:,} "
                                            f"of {total_frames:,} frames decoded"
                                        ),
                                    )
                                else:
                                    progress_bar.progress(
                                        0.05,
                                        text=(
                                            f"Analyzing video · {decoded_frames:,} "
                                            "frames decoded"
                                        ),
                                    )

                            analysis = analyze_video(
                                source_video_path,
                                vehicle_model,
                                event_model,
                                device=device,
                                frame_stride=settings["frame_stride"],
                                image_size=settings["image_size"],
                                half_precision=half_precision,
                                progress_callback=update_progress,
                            )
                            status.update(
                                label="Video analysis complete",
                                state="complete",
                                expanded=False,
                            )

                if media_type == "Image":
                    st.session_state["image_review_results"] = {
                        "items": image_results,
                        "rows": image_rows,
                        "total": len(uploaded_files),
                        "profile": profile,
                    }
                else:
                    if source_video_path is None:
                        raise AnalysisError(
                            "Video analysis did not preserve the source file."
                        )
                    frames_file = tempfile.NamedTemporaryFile(
                        prefix="crashsense-analysis-",
                        suffix=".json",
                        delete=False,
                    )
                    frames_path = Path(frames_file.name)
                    analysis_frames_path = frames_path
                    frames_file.close()
                    with frames_path.open("w", encoding="utf-8") as frames_output:
                        json.dump(
                            analysis["frames"],
                            frames_output,
                            allow_nan=False,
                        )

                    st.session_state["video_review_result"] = {
                        "source_video_path": str(source_video_path),
                        "analysis_frames_path": str(frames_path),
                        "video_mime_type": _video_mime_type(source_video_path),
                        "source_name": uploaded_video.name,
                        "rows": build_classification_rows(analysis),
                        "summary": analysis["summary"],
                        "profile": profile,
                    }

                progress_bar.progress(1.0, text="Analysis complete.")
                loading_skeleton.empty()
                progress_bar.empty()
            except (AnalysisError, OSError, ValueError) as exc:
                progress_bar.empty()
                loading_skeleton.empty()
                for path in (source_video_path, analysis_frames_path):
                    if path is not None and path.is_file():
                        path.unlink()
                st.error(f"{media_type} analysis failed: {exc}")

    image_review = st.session_state.get("image_review_results")
    if image_review is None:
        legacy_image_result = st.session_state.get("image_review_result")
        if legacy_image_result is not None:
            image_review = {
                "items": [legacy_image_result],
                "rows": legacy_image_result.get("rows", []),
                "total": 1,
            }

    if image_review is not None:
        image_items = image_review["items"]
        analyzed_items = [
            item for item in image_items
            if item.get("annotated_image_bytes") is not None
        ]
        if len(image_items) == 1 and analyzed_items:
            image_result = image_items[0]
            frame = image_result["frame"]
            event_status = frame["event_status"].replace("_", " ")
            event_confidences = [
                item["confidence"] for item in frame["accident_detections"]
            ]
            highest_confidence = max(event_confidences, default=None)
            with st.container(border=True):
                st.caption(f"Reviewing image: {image_result['source_name']}")
                classification_columns = st.columns(3)
                classification_columns[0].metric(
                    "Model classification",
                    event_status,
                )
                classification_columns[1].metric(
                    "Model severity",
                    frame["severity"].replace("_", " "),
                )
                classification_columns[2].metric(
                    "Top event confidence",
                    (
                        f"{highest_confidence:.1%}"
                        if highest_confidence is not None
                        else "—"
                    ),
                )

            preview_bytes = image_result.get(
                "preview_image_bytes",
                image_result["annotated_image_bytes"],
            )
            if image_result.get("original_image_bytes") is not None:
                image_columns = st.columns(2, gap="large")
                with image_columns[0]:
                    st.image(
                        image_result["original_image_bytes"],
                        caption="Original image",
                        alt="Uploaded road image before model annotations",
                        width="stretch",
                    )
                with image_columns[1]:
                    st.image(
                        preview_bytes,
                        caption="Accident and severity annotations",
                        alt="Road image with model event boxes and severity labels",
                        width="stretch",
                    )
            else:
                st.image(
                    preview_bytes,
                    caption="Accident and severity annotations",
                    alt="Road image with model event boxes and severity labels",
                    width="stretch",
                )
            st.download_button(
                "Download annotated image",
                data=image_result["annotated_image_bytes"],
                file_name=(
                    f"{Path(image_result['source_name']).stem}.annotated.png"
                ),
                mime="image/png",
                icon=":material/download:",
            )
        else:
            st.subheader("Batch image results")
            st.caption(
                f"{len(analyzed_items)} of {image_review['total']} images "
                "analyzed · download each annotated image individually"
            )
            for start in range(0, len(image_items), 3):
                image_columns = st.columns(3)
                for index, (column, image_result) in enumerate(
                    zip(
                        image_columns,
                        image_items[start:start + 3],
                        strict=False,
                    ),
                    start=start,
                ):
                    with column:
                        with st.container(border=True):
                            st.caption(image_result["source_name"])
                            if image_result.get("error"):
                                st.error(
                                    f"Image was not analyzed: "
                                    f"{image_result['error']}"
                                )
                                continue

                            frame = image_result["frame"]
                            st.image(
                                image_result.get(
                                    "preview_image_bytes",
                                    image_result["annotated_image_bytes"],
                                ),
                                alt=(
                                    "Annotated road image: "
                                    f"{image_result['source_name']}"
                                ),
                                width="stretch",
                            )
                            st.badge(
                                frame["event_status"].replace("_", " "),
                                icon=":material/warning:",
                                color=(
                                    "orange"
                                    if frame["event_status"]
                                    == "ACCIDENT_CANDIDATE"
                                    else "gray"
                                ),
                            )
                            st.badge(
                                f"Severity: {frame['severity'].replace('_', ' ')}",
                                color="orange",
                            )
                            event_confidences = [
                                detection["confidence"]
                                for detection in frame["accident_detections"]
                            ]
                            highest_confidence = max(
                                event_confidences,
                                default=None,
                            )
                            st.caption(
                                "Top event confidence: "
                                + (
                                    f"{highest_confidence:.1%}"
                                    if highest_confidence is not None
                                    else "—"
                                )
                            )
                            st.download_button(
                                "Download annotated image",
                                data=image_result["annotated_image_bytes"],
                                file_name=(
                                    f"{index + 1:02d}-"
                                    f"{Path(image_result['source_name']).stem}"
                                    ".annotated.png"
                                ),
                                mime="image/png",
                                icon=":material/download:",
                                key=f"download_annotated_image_{index}",
                                width="stretch",
                            )

        if image_review["rows"]:
            st.dataframe(
                image_review["rows"],
                hide_index=True,
                alt="Accident labels, model severity, confidence, and image evidence",
            )
        elif not analyzed_items:
            st.info("No images were analyzed. Review the per-image errors above.")
        elif len(image_items) == 1:
            st.info(
                "No accident candidate was detected in this image. "
                "Severity is unknown."
            )
        return

    result = st.session_state.get("video_review_result")
    if result is not None and "source_video_path" not in result:
        _cleanup_result_files(result)
        st.session_state.pop("video_review_result", None)
        result = None
    if result is None:
        return

    summary = result["summary"]
    st.caption(f"Reviewing: {result['source_name']}")
    st.subheader("Analysis overview")
    st.caption(
        f"{result['profile']} profile · sampled every "
        f"{summary['frame_stride']} frame(s) · "
        f"{summary['video_frames_decoded']:,} frames decoded"
    )
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Frames analyzed",
        f"{summary['frames_processed']:,}",
        border=True,
    )
    metric_columns[1].metric(
        "Candidate frames",
        f"{summary['accident_candidate_frames']:,}",
        border=True,
    )
    metric_columns[2].metric(
        "Tracked detections",
        f"{summary['tracked_object_detections']:,}",
        border=True,
    )

    review_columns = st.columns([1, 1.35], gap="large")
    selected_row = None
    with review_columns[0]:
        st.subheader("Evidence review")
        if result["rows"]:
            selected_index = st.selectbox(
                "Jump to a candidate frame",
                range(len(result["rows"])),
                format_func=lambda index: (
                    f"Frame {result['rows'][index]['Frame']} · "
                    f"{result['rows'][index]['Time (seconds)']:.2f} seconds"
                ),
            )
            selected_row = result["rows"][selected_index]
            with st.container(border=True):
                st.badge(
                    selected_row["Severity"],
                    icon=":material/warning:",
                    color="orange",
                )
                st.markdown(
                    f"**Frame {selected_row['Frame']}** · "
                    f"{selected_row['Time (seconds)']:.2f} seconds"
                )
                st.caption(selected_row["Event detections (class, score, box)"])
                st.markdown("**Vehicles overlapping the candidate region**")
                st.caption(
                    selected_row[
                        "Vehicles in candidate region (class, track, score, box)"
                    ]
                )
        else:
            st.info(
                "No accident candidates were detected. This does not confirm "
                "that the video is accident-free."
            )

    with review_columns[1]:
        st.subheader("Source video")
        st.video(
            result["source_video_path"],
            start_time=(
                selected_row["Time (seconds)"] if selected_row else 0
            ),
            format=result["video_mime_type"],
            alt="Uploaded road video at the selected candidate timestamp",
        )

        if summary["accident_candidate_frames"]:

            @st.fragment
            def annotated_download_section() -> None:
                review_result = st.session_state["video_review_result"]
                annotated_video_path = review_result.get(
                    "annotated_video_path"
                )
                if annotated_video_path is None and st.button(
                    "Generate annotated download",
                    icon=":material/movie_edit:",
                    key="generate_annotated_video",
                ):
                    loading_skeleton = _show_loading_skeleton(
                        st,
                        "Generating annotated video",
                    )
                    render_progress = st.progress(
                        0,
                        text="Preparing annotated download...",
                    )
                    generated_video_path: Path | None = None
                    try:
                        output_file = tempfile.NamedTemporaryFile(
                            prefix="crashsense-review-",
                            suffix=".annotated.webm",
                            delete=False,
                        )
                        generated_video_path = Path(output_file.name)
                        output_file.close()
                        with Path(review_result["analysis_frames_path"]).open(
                            "r",
                            encoding="utf-8",
                        ) as frames_file:
                            analysis_frames = json.load(frames_file)

                        def update_render_progress(
                            rendered_frames: int,
                            total_frames: int | None,
                        ) -> None:
                            if total_frames:
                                render_progress.progress(
                                    min(rendered_frames / total_frames, 1.0),
                                    text=(
                                        f"Rendering video · {rendered_frames:,} "
                                        f"of {total_frames:,} frames"
                                    ),
                                )
                            else:
                                render_progress.progress(
                                    0.05,
                                    text=(
                                        f"Rendering video · {rendered_frames:,} "
                                        "frames processed"
                                    ),
                                )

                        with st.status(
                            "Generating annotated download",
                            expanded=True,
                        ) as status:
                            annotate_video(
                                Path(review_result["source_video_path"]),
                                analysis_frames,
                                generated_video_path,
                                progress_callback=update_render_progress,
                            )
                            status.update(
                                label="Annotated video ready",
                                state="complete",
                                expanded=False,
                            )
                        review_result = {
                            **review_result,
                            "annotated_video_path": str(generated_video_path),
                        }
                        st.session_state["video_review_result"] = review_result
                    except (
                        AnalysisError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ) as exc:
                        if (
                            generated_video_path is not None
                            and generated_video_path.is_file()
                        ):
                            generated_video_path.unlink()
                        st.error(f"Could not generate annotated video: {exc}")
                    finally:
                        loading_skeleton.empty()
                        render_progress.empty()
                    annotated_video_path = review_result.get(
                        "annotated_video_path"
                    )

                if annotated_video_path is not None:
                    with Path(annotated_video_path).open("rb") as annotated_file:
                        st.download_button(
                            "Download annotated video",
                            data=annotated_file,
                            file_name=(
                                f"{Path(review_result['source_name']).stem}"
                                ".annotated.webm"
                            ),
                            mime="video/webm",
                            icon=":material/download:",
                        )

            annotated_download_section()

    if result["rows"]:
        st.dataframe(
            result["rows"],
            hide_index=True,
            alt="Accident-candidate frames and their model-generated evidence",
        )


if __name__ == "__main__":
    run_app()
