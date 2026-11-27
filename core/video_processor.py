from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class ExtractedFrame:
    index: int
    timestamp_sec: float
    timestamp_str: str
    full_image_path: Path
    cropped_image_path: Path
    diff_score: float


def format_timestamp(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"


def get_video_metadata(video_path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = frame_count / fps if fps > 0 else 0.0
    cap.release()

    return {
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 2),
        "duration_str": format_timestamp(duration_sec),
    }


def crop_normalized(
    frame_bgr: np.ndarray,
    crop_box: Tuple[float, float, float, float],
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x_min, y_min, x_max, y_max = crop_box

    x1 = max(0, min(w - 1, int(w * x_min)))
    y1 = max(0, min(h - 1, int(h * y_min)))
    x2 = max(x1 + 1, min(w, int(w * x_max)))
    y2 = max(y1 + 1, min(h, int(h * y_max)))

    return frame_bgr[y1:y2, x1:x2]


def extract_preview_frame(
    video_path: str | Path,
    at_second: float = 10.0,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_frame = min(max(0, int(at_second * fps)), max(0, total_frames - 1))

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None

    if crop_box is not None:
        frame = crop_normalized(frame, crop_box)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def extract_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 0.5,
    diff_threshold: float = 18.0,
    max_keyframes: int = 120,
    crop_box: Tuple[float, float, float, float] = (0.0, 0.05, 0.65, 0.95),
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> List[ExtractedFrame]:
    """
    Scans the full video at `sample_fps`, keeps frames where the cropped ROI changes
    beyond `diff_threshold`, and saves both full and cropped PNGs for downstream analysis.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(native_fps / max(0.1, sample_fps))))

    extracted: List[ExtractedFrame] = []
    prev_gray: Optional[np.ndarray] = None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame_idx % step == 0:
            cropped = crop_normalized(frame, crop_box)
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (320, 180))

            if prev_gray is None:
                diff_score = 100.0
            else:
                diff_score = float(np.mean(cv2.absdiff(gray_small, prev_gray)))

            if diff_score >= diff_threshold:
                timestamp_sec = frame_idx / native_fps
                ts_str = format_timestamp(timestamp_sec)
                idx = len(extracted) + 1

                full_file = out_path / f"frame_{idx:03d}_{ts_str.replace(':', '-')}_full.png"
                crop_file = out_path / f"frame_{idx:03d}_{ts_str.replace(':', '-')}_crop.png"

                cv2.imwrite(str(full_file), frame)
                cv2.imwrite(str(crop_file), cropped)

                extracted.append(
                    ExtractedFrame(
                        index=idx,
                        timestamp_sec=round(timestamp_sec, 2),
                        timestamp_str=ts_str,
                        full_image_path=full_file,
                        cropped_image_path=crop_file,
                        diff_score=round(diff_score, 2),
                    )
                )
                prev_gray = gray_small

                if len(extracted) >= max_keyframes:
                    break

            if progress_callback and total_frames > 0:
                progress_callback(
                    min(1.0, frame_idx / total_frames),
                    f"Scanning video at {format_timestamp(frame_idx / native_fps)} — {len(extracted)} key frames kept",
                )

        frame_idx += 1

    cap.release()
    if progress_callback:
        progress_callback(1.0, f"Extraction complete: {len(extracted)} key frames kept.")
    return extracted