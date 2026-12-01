"""Streamlit interface for the standalone video accident tracker."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from video_accident_tracker import (
    DEFAULT_EVENT_MODEL,
    AnalysisError,
    _load_yolo,
    analyze_video,
    annotate_video,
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
        st.badge("VIDEO INTELLIGENCE", icon=":material/radar:", color="orange")
        st.title("CrashSense video review")

    with st.container(border=True):
        st.subheader("Configure analysis")
        uploaded_video = st.file_uploader(
            "Road video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            help="Upload a road video to analyze locally with the selected YOLO models.",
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
            use_bundled_model = st.checkbox(
                "Use bundled accident model",
                value=DEFAULT_EVENT_MODEL.is_file(),
            )
            uploaded_event_model = None
            if not use_bundled_model:
                uploaded_event_model = st.file_uploader(
                    "Accident-detection checkpoint (.pt)",
                    type=["pt"],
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
            "Analyze video",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    if submitted:
        if uploaded_video is None:
            st.error("Choose a video file before starting analysis.")
        elif vehicle_model_mode == "Upload .pt" and uploaded_vehicle_model is None:
            st.error("Upload a road-user detection checkpoint (.pt) first.")
        elif vehicle_model_mode == "Model name or path" and not vehicle_model_path.strip():
            st.error("Enter a vehicle-tracking model path or model name.")
        elif not use_bundled_model and uploaded_event_model is None:
            st.error("Upload an accident-detection checkpoint or select the bundled model.")
        elif use_bundled_model and not DEFAULT_EVENT_MODEL.is_file():
            st.error(f"Bundled accident model not found: {DEFAULT_EVENT_MODEL}")
        else:
            previous_result = st.session_state.pop("video_review_result", None)
            if previous_result:
                _cleanup_result_files(previous_result)

            source_video_path: Path | None = None
            analysis_frames_path: Path | None = None
            loading_skeleton = _show_loading_skeleton(st, "Analyzing uploaded video")
            progress_bar = st.progress(0, text="Preparing the video...")
            try:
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

                    with st.status("Preparing analysis", expanded=True) as status:
                        st.write("Loading road-user and accident models...")
                        progress_bar.progress(0.03, text="Loading detection models...")
                        vehicle_model = _load_yolo(vehicle_weights)
                        event_model = _load_yolo(str(event_model_path))
                        st.write("Running detection and tracking...")
                        progress_bar.progress(0.05, text="Analyzing video...")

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

                        settings = ANALYSIS_PROFILES[profile]
                        analysis = analyze_video(
                            source_path,
                            vehicle_model,
                            event_model,
                            device=(
                                None if device_label == "Auto" else
                                "cpu" if device_label == "CPU" else "0"
                            ),
                            frame_stride=settings["frame_stride"],
                            image_size=settings["image_size"],
                            half_precision=(
                                device_label != "CPU" and _cuda_available()
                            ),
                            progress_callback=update_progress,
                        )
                        status.update(
                            label="Analysis complete",
                            state="complete",
                            expanded=False,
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
                    json.dump(analysis["frames"], frames_output, allow_nan=False)

                progress_bar.progress(1.0, text="Analysis complete.")
                loading_skeleton.empty()
                progress_bar.empty()
                st.session_state["video_review_result"] = {
                    "source_video_path": str(source_path),
                    "analysis_frames_path": str(frames_path),
                    "video_mime_type": _video_mime_type(source_path),
                    "source_name": uploaded_video.name,
                    "rows": build_classification_rows(analysis),
                    "summary": analysis["summary"],
                    "profile": profile,
                }
            except (AnalysisError, OSError, ValueError) as exc:
                progress_bar.empty()
                loading_skeleton.empty()
                for path in (source_video_path, analysis_frames_path):
                    if path is not None and path.is_file():
                        path.unlink()
                st.error(f"Video analysis failed: {exc}")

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
            annotated_video_path = result.get("annotated_video_path")
            if annotated_video_path is None:
                if st.button(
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
                        with Path(result["analysis_frames_path"]).open(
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
                                Path(result["source_video_path"]),
                                analysis_frames,
                                generated_video_path,
                                progress_callback=update_render_progress,
                            )
                            status.update(
                                label="Annotated video ready",
                                state="complete",
                                expanded=False,
                            )
                        render_progress.progress(
                            1.0,
                            text="Annotated video ready.",
                        )
                        result = {
                            **result,
                            "annotated_video_path": str(generated_video_path),
                        }
                        st.session_state["video_review_result"] = result
                    except (AnalysisError, OSError, ValueError) as exc:
                        if (
                            generated_video_path is not None
                            and generated_video_path.is_file()
                        ):
                            generated_video_path.unlink()
                        st.error(f"Could not generate annotated video: {exc}")
                    finally:
                        loading_skeleton.empty()
                        render_progress.empty()
                    annotated_video_path = result.get("annotated_video_path")

            if annotated_video_path is not None:
                with Path(annotated_video_path).open("rb") as annotated_file:
                    st.download_button(
                        "Download annotated video",
                        data=annotated_file,
                        file_name=(
                            f"{Path(result['source_name']).stem}.annotated.webm"
                        ),
                        mime="video/webm",
                        icon=":material/download:",
                    )

    if result["rows"]:
        st.dataframe(
            result["rows"],
            hide_index=True,
            alt="Accident-candidate frames and their model-generated evidence",
        )


if __name__ == "__main__":
    run_app()
