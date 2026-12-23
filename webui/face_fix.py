"""Uncensored pure-ONNX multi-face lock & restoration pipeline (SCRFD + ArcFace + Inswapper128 + GFPGANv1.4).

Uses PyAV (`av`) for H.264 MP4 video I/O with lossless audio stream preservation.
All heavy native libraries (`cv2`, `onnx`, `onnxruntime`, `av`, `torch`) are imported lazily
so pure-NumPy geometry and `FaceIdentityTracker` logic can be unit-tested on any host.
"""

from __future__ import annotations

import gc
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_FACE_FIX_DIR = Path(
    os.environ.get("FACE_FIX_MODELS_DIR", "/workspace/ComfyUI/models/face_fix")
)
REQUIRED_MODEL_FILES = (
    "det_10g.onnx",
    "w600k_r50.onnx",
    "inswapper_128.onnx",
    "GFPGANv1.4.onnx",
)

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
ARCFACE_DST_128 = ARCFACE_DST_112.copy()
ARCFACE_DST_128[:, 0] += 8.0

FFHQ_DST_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    """Single detected face with bbox [x1,y1,x2,y2], score, 5-point landmarks, and optional embedding."""

    bbox: np.ndarray
    score: float
    kps: np.ndarray
    emb: np.ndarray | None = None


@dataclass
class SourceIdentity:
    """Identity anchor extracted from the start frame (optionally refined by a close-up ref image)."""

    idx: int
    match_emb: np.ndarray
    swap_latent: np.ndarray
    norm_center: tuple[float, float]


@dataclass
class _TrackState:
    seen: int = 0
    last_emb: np.ndarray | None = None
    last_kps: np.ndarray | None = None
    last_center: tuple[float, float] | None = None
    last_box_size: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def estimate_similarity_transform(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Closed-form Umeyama 2D similarity transform mapping src_pts (N,2) -> dst_pts (N,2) as (2,3) float32."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError(f"Invalid point shapes for similarity transform: {src.shape} vs {dst.shape}")

    n = float(src.shape[0])
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    src_var = float(np.sum(src_centered**2) / n)
    if src_var < 1e-12:
        return np.array([[1.0, 0.0, dst_mean[0] - src_mean[0]], [0.0, 1.0, dst_mean[1] - src_mean[1]]], dtype=np.float32)

    cov = (dst_centered.T @ src_centered) / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / src_var)
    trans = dst_mean - scale * (rot @ src_mean)

    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = trans.astype(np.float32)
    return mat


def align_face(
    bgr: np.ndarray, kps: np.ndarray, dst_pts: np.ndarray, out_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a BGR image to an aligned square face crop using 5-point landmarks."""
    import cv2

    mat = estimate_similarity_transform(kps, dst_pts)
    crop = cv2.warpAffine(
        bgr,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return crop, mat


def _nms_boxes(bboxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.40) -> list[int]:
    if bboxes.shape[0] == 0:
        return []
    x1 = bboxes[:, 0]
    y1 = bboxes[:, 1]
    x2 = bboxes[:, 2]
    y2 = bboxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(1e-8, areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _is_cuda_kernel_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "no kernel image",
            "cuda failure",
            "cudaexecutionprovider",
            "cudnn",
            "cublas",
            "unsupported ptx",
        )
    )


def _create_ort_session(
    model_path: Path, force_cpu: bool = False
) -> tuple[Any, str]:
    """Create an ONNX Runtime session preferring CUDA with automatic CPU fallback."""
    try:
        import torch as _torch  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    import onnxruntime as ort

    if not force_cpu and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001
            pass

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3

    available = set(ort.get_available_providers())
    if not force_cpu and "CUDAExecutionProvider" in available:
        try:
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            active = sess.get_providers()
            provider = "CUDA" if active and active[0] == "CUDAExecutionProvider" else "CPU"
            return sess, provider
        except Exception:  # noqa: BLE001
            pass

    sess = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return sess, "CPU"


class SCRFDDetector:
    """Pure-ONNX SCRFD-10G face detector producing bboxes and 5-point landmarks."""

    def __init__(
        self,
        model_path: Path,
        *,
        input_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.45,
        nms_thresh: float = 0.40,
        force_cpu: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.strides = (8, 16, 32)
        self.num_anchors = 2
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.session, self.provider = _create_ort_session(self.model_path, force_cpu=force_cpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        centers = self._center_cache.get(key)
        if centers is None:
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (grid * stride).reshape((-1, 2))
            centers = np.stack([centers] * self.num_anchors, axis=1).reshape((-1, 2))
            self._center_cache[key] = centers
        return centers

    def detect(self, bgr: np.ndarray) -> list[DetectedFace]:
        import cv2

        in_w, in_h = self.input_size
        h, w = bgr.shape[:2]
        im_ratio = float(h) / max(1.0, float(w))
        model_ratio = float(in_h) / max(1.0, float(in_w))
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / max(1.0, float(h))

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

        outputs = self.session.run(self.output_names, {self.input_name: blob})
        fmc = len(self.strides)
        if len(outputs) < fmc * 3:
            raise RuntimeError(
                f"SCRFD expected at least {fmc * 3} outputs, got {len(outputs)}"
            )

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for idx, stride in enumerate(self.strides):
            scores = np.asarray(outputs[idx], dtype=np.float32)
            bbox_preds = np.asarray(outputs[idx + fmc], dtype=np.float32)
            kps_preds = np.asarray(outputs[idx + fmc * 2], dtype=np.float32)
            if scores.ndim == 3:
                scores = scores[0]
            if bbox_preds.ndim == 3:
                bbox_preds = bbox_preds[0]
            if kps_preds.ndim == 3:
                kps_preds = kps_preds[0]

            scores_1d = scores.reshape(-1)
            bbox_preds = bbox_preds.reshape(-1, 4) * stride
            kps_preds = kps_preds.reshape(-1, 10) * stride
            centers = self._anchor_centers(in_h // stride, in_w // stride, stride)

            pos = np.where(scores_1d >= self.det_thresh)[0]
            if pos.size == 0:
                continue

            c = centers[pos]
            bp = bbox_preds[pos]
            bboxes = np.stack(
                [c[:, 0] - bp[:, 0], c[:, 1] - bp[:, 1], c[:, 0] + bp[:, 2], c[:, 1] + bp[:, 3]],
                axis=-1,
            )
            kp = kps_preds[pos]
            kps = np.empty((pos.size, 5, 2), dtype=np.float32)
            for j in range(5):
                kps[:, j, 0] = c[:, 0] + kp[:, 2 * j]
                kps[:, j, 1] = c[:, 1] + kp[:, 2 * j + 1]

            scores_list.append(scores_1d[pos])
            bboxes_list.append(bboxes)
            kps_list.append(kps)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_bboxes = np.concatenate(bboxes_list, axis=0) / max(det_scale, 1e-6)
        all_kps = np.concatenate(kps_list, axis=0) / max(det_scale, 1e-6)

        keep = _nms_boxes(all_bboxes, all_scores, self.nms_thresh)
        faces: list[DetectedFace] = []
        for idx in keep:
            bb = all_bboxes[idx].astype(np.float32)
            bb[0::2] = np.clip(bb[0::2], 0, max(0, w - 1))
            bb[1::2] = np.clip(bb[1::2], 0, max(0, h - 1))
            faces.append(
                DetectedFace(
                    bbox=bb,
                    score=float(all_scores[idx]),
                    kps=all_kps[idx].astype(np.float32),
                )
            )
        faces.sort(key=lambda f: float(f.bbox[0]))
        return faces


class ArcFaceEmbedder:
    """Pure-ONNX ArcFace W600K-R50 512-d face identity embedder."""

    def __init__(self, model_path: Path, *, force_cpu: bool = False) -> None:
        self.model_path = Path(model_path)
        self.session, self.provider = _create_ort_session(self.model_path, force_cpu=force_cpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        import cv2

        crop, _ = align_face(bgr, kps, ARCFACE_DST_112, 112)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None, ...]
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        return _normalize_vec(out)


class Inswapper128:
    """Pure-ONNX InsightFace inswapper_128 face swapper using the embedded `emap` matrix."""

    def __init__(self, model_path: Path, *, force_cpu: bool = False) -> None:
        import onnx
        from onnx import numpy_helper

        self.model_path = Path(model_path)
        model_proto = onnx.load(str(self.model_path))
        self.emap = numpy_helper.to_array(model_proto.graph.initializer[-1]).astype(np.float32)
        del model_proto

        self.session, self.provider = _create_ort_session(self.model_path, force_cpu=force_cpu)
        inputs = self.session.get_inputs()
        self.target_input_name = inputs[0].name
        self.source_input_name = inputs[1].name
        self.output_name = self.session.get_outputs()[0].name

    def compute_latent(self, normed_emb: np.ndarray) -> np.ndarray:
        emb = _normalize_vec(normed_emb).reshape(1, -1)
        latent = emb @ self.emap
        return _normalize_vec(latent).reshape(1, -1).astype(np.float32)

    def swap_crop(self, aligned_128_bgr: np.ndarray, latent: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(aligned_128_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...]
        out = self.session.run(
            [self.output_name],
            {
                self.target_input_name: blob,
                self.source_input_name: latent.astype(np.float32),
            },
        )[0]
        out_rgb = np.clip(out[0].transpose(1, 2, 0) * 255.0, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


class GFPGANRestorer:
    """Pure-ONNX GFPGAN v1.4 aligned 512x512 face restorer (RGB [-1, 1])."""

    def __init__(self, model_path: Path, *, force_cpu: bool = False) -> None:
        self.model_path = Path(model_path)
        self.session, self.provider = _create_ort_session(self.model_path, force_cpu=force_cpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def restore_crop(self, aligned_512_bgr: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(aligned_512_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (rgb / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        out_rgb = np.clip((out[0].transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def _color_match_lab(src_bgr: np.ndarray, ref_bgr: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Gently match LAB mean/std of src_bgr inside the inner face region to ref_bgr."""
    import cv2

    if strength <= 0.0:
        return src_bgr
    h, w = src_bgr.shape[:2]
    y0, y1 = int(h * 0.18), int(h * 0.85)
    x0, x1 = int(w * 0.20), int(w * 0.80)

    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    matched = src_lab.copy()
    for ch in range(3):
        s_roi = src_lab[y0:y1, x0:x1, ch]
        r_roi = ref_lab[y0:y1, x0:x1, ch]
        s_mean, s_std = float(s_roi.mean()), float(s_roi.std())
        r_mean, r_std = float(r_roi.mean()), float(r_roi.std())
        ratio = np.clip(r_std / max(s_std, 1e-3), 0.70, 1.35)
        adj = (src_lab[:, :, ch] - s_mean) * ratio + r_mean
        matched[:, :, ch] = (1.0 - strength) * src_lab[:, :, ch] + strength * adj

    return cv2.cvtColor(np.clip(matched, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _make_elliptical_mask(size: int, *, inset: float = 0.11, blur_frac: float = 0.14) -> np.ndarray:
    """Create a smooth feathered elliptical alpha mask in [0, 1] inside an aligned square crop."""
    import cv2

    mask = np.zeros((size, size), dtype=np.float32)
    cx = size * 0.5
    cy = size * 0.52
    rx = max(4.0, size * (0.5 - inset))
    ry = max(4.0, size * (0.5 - inset * 0.8))
    cv2.ellipse(
        mask,
        (int(round(cx)), int(round(cy))),
        (int(round(rx)), int(round(ry))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    k = int(round(size * blur_frac))
    if k % 2 == 0:
        k += 1
    k = max(3, k)
    return cv2.GaussianBlur(mask, (k, k), 0.0)


def _paste_aligned_face(
    target_bgr: np.ndarray,
    patch_bgr: np.ndarray,
    mat: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Inverse-warp an aligned face patch and alpha-blend it cleanly onto target_bgr."""
    import cv2

    h, w = target_bgr.shape[:2]
    inv_mat = cv2.invertAffineTransform(mat)
    warped_patch = cv2.warpAffine(
        patch_bgr,
        inv_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        mask,
        inv_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    alpha = np.clip(warped_mask, 0.0, 1.0)[..., None]
    blended = (
        alpha * warped_patch.astype(np.float32)
        + (1.0 - alpha) * target_bgr.astype(np.float32)
    )
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


class FaceIdentityTracker:
    """1-to-1 multi-person face matcher with temporal EMA landmark smoothing.

    Prevents newly entering strangers from receiving a start-frame identity and avoids
    identity swaps when two or more people appear in the start frame.
    """

    def __init__(
        self,
        identities: list[SourceIdentity],
        *,
        match_thresh: float = 0.22,
        ema_alpha: float = 0.70,
    ) -> None:
        self.identities = list(identities)
        self.match_thresh = float(match_thresh)
        self.ema_alpha = float(ema_alpha)
        self._tracks: dict[int, _TrackState] = {
            ident.idx: _TrackState() for ident in self.identities
        }

    @classmethod
    def from_detections(
        cls,
        start_faces: list[DetectedFace],
        start_size: tuple[int, int],
        *,
        compute_latent: Callable[[np.ndarray], np.ndarray],
        ref_face: DetectedFace | None = None,
        match_thresh: float = 0.22,
    ) -> FaceIdentityTracker:
        """Build source identities from start-frame faces, optionally upgraded with a close-up ref."""
        w, h = max(1, int(start_size[0])), max(1, int(start_size[1]))
        valid = [f for f in start_faces if f.emb is not None]
        valid.sort(key=lambda f: float(f.bbox[0]))

        identities: list[SourceIdentity] = []
        for idx, face in enumerate(valid):
            assert face.emb is not None
            emb = _normalize_vec(face.emb)
            cx = float((face.bbox[0] + face.bbox[2]) * 0.5) / w
            cy = float((face.bbox[1] + face.bbox[3]) * 0.5) / h
            identities.append(
                SourceIdentity(
                    idx=idx,
                    match_emb=emb,
                    swap_latent=compute_latent(emb),
                    norm_center=(cx, cy),
                )
            )

        if identities and ref_face is not None and ref_face.emb is not None:
            ref_emb = _normalize_vec(ref_face.emb)
            if len(identities) == 1:
                target = identities[0]
            else:
                target = max(
                    identities, key=lambda ident: float(np.dot(ident.match_emb, ref_emb))
                )
            target.swap_latent = compute_latent(ref_emb)
            target.match_emb = _normalize_vec(0.5 * target.match_emb + 0.5 * ref_emb)

        return cls(identities, match_thresh=match_thresh)

    def match_frame(
        self,
        detections: list[DetectedFace],
        frame_shape: tuple[int, int],
    ) -> list[tuple[SourceIdentity, DetectedFace, np.ndarray]]:
        """Assign detected faces 1-to-1 to source identities and return smoothed landmarks."""
        if not self.identities or not detections:
            return []

        fh, fw = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
        diag = max(1.0, math.hypot(float(fw), float(fh)))

        candidates: list[tuple[float, int, int]] = []
        for s_pos, src in enumerate(self.identities):
            track = self._tracks[src.idx]
            for d_pos, det in enumerate(detections):
                if det.emb is None:
                    continue
                det_emb = _normalize_vec(det.emb)
                sim_src = float(np.dot(src.match_emb, det_emb))
                sim_prev = (
                    float(np.dot(track.last_emb, det_emb))
                    if track.last_emb is not None
                    else sim_src
                )
                dcx = float((det.bbox[0] + det.bbox[2]) * 0.5)
                dcy = float((det.bbox[1] + det.bbox[3]) * 0.5)
                if track.last_center is not None:
                    ref_cx, ref_cy = track.last_center
                else:
                    ref_cx, ref_cy = src.norm_center[0] * fw, src.norm_center[1] * fh
                dist_px = math.hypot(dcx - ref_cx, dcy - ref_cy)
                spatial = max(0.0, 1.0 - dist_px / (0.35 * diag))

                direct_ok = sim_src >= self.match_thresh
                temporal_ok = (
                    track.seen > 0
                    and sim_prev >= self.match_thresh
                    and spatial >= 0.45
                    and sim_src >= self.match_thresh * 0.55
                )
                if not (direct_ok or temporal_ok):
                    continue

                score = max(sim_src, sim_prev * 0.92) + 0.12 * spatial
                candidates.append((score, s_pos, d_pos))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_src: set[int] = set()
        used_det: set[int] = set()
        matches: list[tuple[SourceIdentity, DetectedFace, np.ndarray]] = []

        for _score, s_pos, d_pos in candidates:
            if s_pos in used_src or d_pos in used_det:
                continue
            used_src.add(s_pos)
            used_det.add(d_pos)
            src = self.identities[s_pos]
            det = detections[d_pos]
            track = self._tracks[src.idx]
            raw_kps = np.asarray(det.kps, dtype=np.float32)
            box_size = max(
                1.0,
                float(max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])),
            )
            if track.last_kps is not None:
                max_disp = float(np.linalg.norm(raw_kps - track.last_kps, axis=1).max())
                if max_disp < 0.12 * box_size:
                    smooth_kps = (
                        self.ema_alpha * raw_kps + (1.0 - self.ema_alpha) * track.last_kps
                    ).astype(np.float32)
                else:
                    smooth_kps = raw_kps.copy()
            else:
                smooth_kps = raw_kps.copy()

            track.seen += 1
            track.last_emb = _normalize_vec(det.emb) if det.emb is not None else None
            track.last_kps = smooth_kps.copy()
            track.last_center = (
                float((det.bbox[0] + det.bbox[2]) * 0.5),
                float((det.bbox[1] + det.bbox[3]) * 0.5),
            )
            track.last_box_size = box_size
            matches.append((src, det, smooth_kps))

        return matches


class _FaceFixPipeline:
    """Bundle all four ONNX models with unified CUDA->CPU fallback."""

    def __init__(self, models_dir: Path, *, force_cpu: bool = False) -> None:
        self.models_dir = Path(models_dir)
        self.force_cpu = force_cpu
        self.detector = SCRFDDetector(self.models_dir / "det_10g.onnx", force_cpu=force_cpu)
        self.embedder = ArcFaceEmbedder(self.models_dir / "w600k_r50.onnx", force_cpu=force_cpu)
        self.swapper = Inswapper128(self.models_dir / "inswapper_128.onnx", force_cpu=force_cpu)
        self.restorer = GFPGANRestorer(self.models_dir / "GFPGANv1.4.onnx", force_cpu=force_cpu)
        providers = {
            self.detector.provider,
            self.embedder.provider,
            self.swapper.provider,
            self.restorer.provider,
        }
        self.provider_label = "CUDA" if providers == {"CUDA"} else ("CPU" if providers == {"CPU"} else "CUDA/CPU")
        self.mask_128 = _make_elliptical_mask(128, inset=0.11, blur_frac=0.16)
        self.mask_512 = _make_elliptical_mask(512, inset=0.09, blur_frac=0.14)

    def detect_and_embed(self, bgr: np.ndarray) -> list[DetectedFace]:
        faces = self.detector.detect(bgr)
        for face in faces:
            face.emb = self.embedder.embed(bgr, face.kps)
        return faces

    def apply_to_frame(
        self,
        bgr: np.ndarray,
        matches: list[tuple[SourceIdentity, DetectedFace, np.ndarray]],
        *,
        restore_blend: float,
    ) -> np.ndarray:
        out = bgr
        rb = max(0.0, min(1.0, float(restore_blend)))
        for src, _det, kps in matches:
            crop_128, mat_128 = align_face(out, kps, ARCFACE_DST_128, 128)
            swapped_128 = self.swapper.swap_crop(crop_128, src.swap_latent)
            swapped_128 = _color_match_lab(swapped_128, crop_128, strength=0.60)
            out = _paste_aligned_face(out, swapped_128, mat_128, self.mask_128)

            if rb > 0.0:
                crop_512, mat_512 = align_face(out, kps, FFHQ_DST_512, 512)
                restored_512 = self.restorer.restore_crop(crop_512)
                if rb < 0.999:
                    restored_512 = np.clip(
                        rb * restored_512.astype(np.float32)
                        + (1.0 - rb) * crop_512.astype(np.float32),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                restored_512 = _color_match_lab(restored_512, crop_512, strength=0.35)
                out = _paste_aligned_face(out, restored_512, mat_512, self.mask_512)
        return out

    def close(self) -> None:
        self.detector = None  # type: ignore[assignment]
        self.embedder = None  # type: ignore[assignment]
        self.swapper = None  # type: ignore[assignment]
        self.restorer = None  # type: ignore[assignment]


def _check_models_present(models_dir: Path) -> None:
    missing = [name for name in REQUIRED_MODEL_FILES if not (models_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            f"Face-Fix Modelle fehlen unter '{models_dir}': {', '.join(missing)}. "
            "Bitte /opt/app/download_models.py ausführen oder Face-Fix deaktivieren."
        )


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _clear_cuda_memory() -> None:
    gc.collect()
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
            if hasattr(_torch.cuda, "ipc_collect"):
                _torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


def apply_face_fix_to_video(
    input_video_path: str | Path,
    output_video_path: str | Path,
    start_image: Image.Image,
    *,
    ref_image: Image.Image | None = None,
    models_dir: Path = DEFAULT_FACE_FIX_DIR,
    restore_blend: float = 0.75,
    match_thresh: float = 0.22,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Lock faces in an MP4 video back to start_image (and optional ref_image) while preserving audio."""
    in_path = Path(input_video_path)
    out_path = Path(output_video_path)
    models_path = Path(models_dir)
    if not in_path.is_file():
        raise FileNotFoundError(f"Eingabe-Video nicht gefunden: {in_path}")
    _check_models_present(models_path)

    import av

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{out_path}.part")
    if tmp_path.exists():
        tmp_path.unlink()

    pipe: _FaceFixPipeline | None = None
    try:
        start_bgr = _pil_to_bgr(start_image)
        ref_bgr = _pil_to_bgr(ref_image) if ref_image is not None else None

        pipe = _FaceFixPipeline(models_path, force_cpu=False)
        try:
            start_faces = pipe.detect_and_embed(start_bgr)
        except Exception as exc:  # noqa: BLE001
            if pipe.provider_label != "CPU" and _is_cuda_kernel_error(exc):
                pipe.close()
                _clear_cuda_memory()
                pipe = _FaceFixPipeline(models_path, force_cpu=True)
                start_faces = pipe.detect_and_embed(start_bgr)
            else:
                raise

        if not start_faces:
            return {
                "frames_total": 0,
                "frames_swapped": 0,
                "faces_swapped_total": 0,
                "source_faces": 0,
                "provider": pipe.provider_label,
                "skipped_reason": "Kein Gesicht im Startbild erkannt – Original-Video beibehalten.",
            }

        ref_face: DetectedFace | None = None
        if ref_bgr is not None:
            ref_faces = pipe.detect_and_embed(ref_bgr)
            if ref_faces:
                ref_face = max(
                    ref_faces,
                    key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
                )

        tracker = FaceIdentityTracker.from_detections(
            start_faces,
            (start_bgr.shape[1], start_bgr.shape[0]),
            compute_latent=pipe.swapper.compute_latent,
            ref_face=ref_face,
            match_thresh=match_thresh,
        )

        frames_total = 0
        frames_swapped = 0
        faces_swapped_total = 0

        with av.open(str(in_path), mode="r") as in_container:
            if not in_container.streams.video:
                raise RuntimeError(f"Kein Video-Stream in {in_path}")
            in_video = in_container.streams.video[0]
            in_audio = in_container.streams.audio[0] if in_container.streams.audio else None

            fps_val = in_video.average_rate or in_video.base_rate or Fraction(24, 1)
            fps_frac = (
                Fraction(fps_val).limit_denominator(10000)
                if not isinstance(fps_val, Fraction)
                else fps_val
            )
            est_total = int(in_video.frames or 0)
            if est_total <= 0 and in_video.duration is not None and in_video.time_base is not None:
                dur_s = float(in_video.duration * in_video.time_base)
                est_total = max(0, int(round(dur_s * float(fps_frac))))

            with av.open(str(tmp_path), mode="w", format="mp4") as out_container:
                out_video = out_container.add_stream("libx264", rate=fps_frac)
                out_video.width = int(in_video.codec_context.width)
                out_video.height = int(in_video.codec_context.height)
                out_video.pix_fmt = "yuv420p"
                out_video.options = {"crf": "17", "preset": "fast", "movflags": "+faststart"}

                out_audio = None
                audio_copy = False
                audio_resampler = None
                if in_audio is not None:
                    try:
                        out_audio = out_container.add_stream_from_template(in_audio)
                        audio_copy = True
                    except Exception:  # noqa: BLE001
                        sr = int(getattr(in_audio.codec_context, "sample_rate", 0) or 44100)
                        out_audio = out_container.add_stream("aac", rate=sr)
                        audio_resampler = av.audio.resampler.AudioResampler(
                            format="fltp",
                            layout=getattr(in_audio.codec_context, "layout", "stereo") or "stereo",
                            rate=sr,
                        )
                        audio_copy = False

                demux_streams = [in_video, in_audio] if in_audio is not None else [in_video]
                for packet in in_container.demux(demux_streams):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Face-Fix durch Nutzer abgebrochen.")

                    if packet.stream == in_audio and out_audio is not None:
                        if packet.dts is None:
                            continue
                        if audio_copy:
                            packet.stream = out_audio
                            out_container.mux(packet)
                        else:
                            for aframe in packet.decode():
                                for rframe in audio_resampler.resample(aframe):
                                    for apkt in out_audio.encode(rframe):
                                        out_container.mux(apkt)
                        continue

                    if packet.stream != in_video:
                        continue

                    for vframe in packet.decode():
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Face-Fix durch Nutzer abgebrochen.")
                        bgr = vframe.to_ndarray(format="bgr24")
                        dets = pipe.detect_and_embed(bgr)
                        matches = tracker.match_frame(dets, bgr.shape[:2])
                        if matches:
                            try:
                                bgr = pipe.apply_to_frame(
                                    bgr, matches, restore_blend=restore_blend
                                )
                            except Exception as exc:  # noqa: BLE001
                                if pipe.provider_label != "CPU" and _is_cuda_kernel_error(exc):
                                    pipe.close()
                                    _clear_cuda_memory()
                                    pipe = _FaceFixPipeline(models_path, force_cpu=True)
                                    bgr = pipe.apply_to_frame(
                                        bgr, matches, restore_blend=restore_blend
                                    )
                                else:
                                    raise
                            frames_swapped += 1
                            faces_swapped_total += len(matches)
                        out_vframe = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                        out_vframe.pts = frames_total
                        for opkt in out_video.encode(out_vframe):
                            out_container.mux(opkt)
                        frames_total += 1
                        if progress_cb is not None and (
                            frames_total == 1
                            or frames_total % 5 == 0
                            or (est_total > 0 and frames_total >= est_total)
                        ):
                            progress_cb(frames_total, max(est_total, frames_total))

                if out_audio is not None and not audio_copy:
                    for rframe in audio_resampler.resample(None):
                        for apkt in out_audio.encode(rframe):
                            out_container.mux(apkt)
                    for apkt in out_audio.encode(None):
                        out_container.mux(apkt)

                for opkt in out_video.encode(None):
                    out_container.mux(opkt)

        os.replace(tmp_path, out_path)
        return {
            "frames_total": frames_total,
            "frames_swapped": frames_swapped,
            "faces_swapped_total": faces_swapped_total,
            "source_faces": len(tracker.identities),
            "provider": pipe.provider_label,
            "skipped_reason": None,
        }
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        if pipe is not None:
            pipe.close()
        _clear_cuda_memory()
