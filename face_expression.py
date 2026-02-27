# Copyright (c) 2026 Khalil ElAjmi
# Licensed under the MIT License.
# See LICENSE file in the project root for full license information.

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from utils.db import FaceDatabase
from utils.math_utils import cosine_distance, normalize_probs

EMOTIONS = ["Happy", "Sad", "Angry", "Surprised", "Neutral"]
EMOTION_COLORS = {
    "Happy": (46, 204, 113),
    "Sad": (52, 152, 219),
    "Angry": (231, 76, 60),
    "Surprised": (241, 196, 15),
    "Neutral": (149, 165, 166),
}


@dataclass
class FaceAnalysisResult:
    frame: np.ndarray
    found_face: bool
    name: str
    emotion: str
    emotion_probs: Dict[str, float]
    distance: float
    embedding: Optional[np.ndarray]
    bbox: Optional[Tuple[int, int, int, int]]
    landmarks: Optional[np.ndarray]
    fps: float


class FaceExpressionEngine:
    """Core engine responsible for face detection, embedding extraction, recognition and emotion estimation."""

    FEATURE_KEYS = ("mouth_open", "mouth_wide", "eye_open", "brow_raise", "brow_furrow")

    def __init__(
        self,
        db_path: str | Path = "face_db.json",
        emotion_model_path: str | Path = "emotion_model.json",
        custom_emotion_path: str | Path = "emotion_samples.json",
        embedding_size: int = 128,
    ) -> None:
        self.db = FaceDatabase(db_path)
        self.embedding_size = embedding_size
        self.threshold = 0.55
        self.distance_metric = "cosine"
        self.emotion_model_path = Path(emotion_model_path)
        self.emotion_model = None
        self.custom_emotion_path = Path(custom_emotion_path)
        self.custom_emotion_samples: List[Dict[str, object]] = self._load_custom_emotions(self.custom_emotion_path)

        self._mp_face_mesh = self._resolve_face_mesh()
        self._mp_drawing, self._mp_styles = self._resolve_drawing_utils()
        self.face_mesh = self._mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.mesh_color = (180, 120, 255)
        self.mesh_thickness = 1
        self.mesh_circle = 1

        self.facenet = self._load_facenet()

        self._landmark_proj: Optional[np.ndarray] = None
        self.last_landmarks: Optional[np.ndarray] = None
        self._emotion_ema: Dict[str, float] = {label: 0.0 for label in EMOTIONS}
        self._emotion_alpha = 0.65

        self.last_embedding: Optional[np.ndarray] = None
        self.last_crop: Optional[np.ndarray] = None
        self._last_tick = time.perf_counter()

    def _load_facenet(self):
        try:
            from keras_facenet import FaceNet

            return FaceNet()
        except Exception:
            return None

    @staticmethod
    def _load_emotion_model(path: Path) -> Optional[Dict[str, object]]:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("model_type") != "landmark_rules":
            return None
        return payload

    def _load_custom_emotions(self, path: Path) -> List[Dict[str, object]]:
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        samples = payload.get("samples") if isinstance(payload, dict) else None
        if not isinstance(samples, list):
            return []
        cleaned: List[Dict[str, object]] = []
        for item in samples:
            if not isinstance(item, dict):
                continue
            label = item.get("label")
            features = item.get("features")
            if label not in EMOTIONS or not isinstance(features, dict):
                continue
            cleaned.append({"label": label, "features": features})
        return cleaned

    def _save_custom_emotions(self) -> None:
        payload = {
            "samples": self.custom_emotion_samples,
        }
        self.custom_emotion_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _resolve_face_mesh():
        if hasattr(mp, "solutions"):
            return mp.solutions.face_mesh
        try:
            from mediapipe.python.solutions import face_mesh as mp_face_mesh

            return mp_face_mesh
        except Exception as exc:
            raise RuntimeError("MediaPipe Face Mesh is unavailable.") from exc

    @staticmethod
    def _resolve_drawing_utils():
        if hasattr(mp, "solutions"):
            return mp.solutions.drawing_utils, mp.solutions.drawing_styles
        try:
            from mediapipe.python.solutions import drawing_utils, drawing_styles

            return drawing_utils, drawing_styles
        except Exception as exc:
            raise RuntimeError("MediaPipe drawing utilities are unavailable.") from exc

    @staticmethod
    def _bounding_box_from_landmarks(points: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
        min_x = max(0, int(points[:, 0].min() * width) - 20)
        min_y = max(0, int(points[:, 1].min() * height) - 20)
        max_x = min(width - 1, int(points[:, 0].max() * width) + 20)
        max_y = min(height - 1, int(points[:, 1].max() * height) + 20)
        return min_x, min_y, max_x, max_y

    @staticmethod
    def _safe_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((160, 160, 3), dtype=np.uint8)
        return crop

    def _build_landmark_projection(self, feature_count: int) -> np.ndarray:
        rng = np.random.default_rng(42)
        proj = rng.normal(0.0, 1.0, size=(feature_count, self.embedding_size)).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
        return proj

    def _compute_landmark_embedding(self, points: np.ndarray) -> Optional[np.ndarray]:
        if points.ndim != 2 or points.shape[0] < 10:
            return None

        centered = points[:, :2] - points[:, :2].mean(axis=0, keepdims=True)
        flat = centered.reshape(-1).astype(np.float32)
        if flat.size < self.embedding_size:
            vec = np.pad(flat, (0, self.embedding_size - flat.size), mode="constant")
        else:
            if self._landmark_proj is None or self._landmark_proj.shape[0] != flat.size:
                self._landmark_proj = self._build_landmark_projection(flat.size)
            vec = flat @ self._landmark_proj
        norm = np.linalg.norm(vec)
        if norm <= 1e-6:
            return None
        return (vec / norm).astype(np.float32)

    def _compute_embedding(self, crop_bgr: np.ndarray, points: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if self.facenet is not None:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(crop_rgb, (160, 160), interpolation=cv2.INTER_AREA)
            try:
                emb = self.facenet.embeddings([resized])[0].astype(np.float32)
                if emb.size > self.embedding_size:
                    emb = emb[: self.embedding_size]
                elif emb.size < self.embedding_size:
                    emb = np.pad(emb, (0, self.embedding_size - emb.size), mode="constant")
                return emb
            except Exception:
                pass

        if points is None:
            return None
        return self._compute_landmark_embedding(points)

    def _heuristic_emotion(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        mean_val = gray.mean() / 255.0
        contrast = gray.std() / 128.0

        scores = np.array(
            [
                max(0.05, contrast * 0.6),
                max(0.05, (1.0 - mean_val) * 0.3),
                max(0.05, contrast * 0.2),
                max(0.05, mean_val * 0.2),
                max(0.05, 1.0 - abs(0.5 - mean_val) - contrast * 0.2),
            ],
            dtype=np.float32,
        )
        probs = normalize_probs(scores)
        return {label: float(value) for label, value in zip(EMOTIONS, probs)}

    @staticmethod
    def _safe_distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _extract_landmark_features(self, points: np.ndarray) -> Optional[Dict[str, float]]:
        if points.ndim != 2 or points.shape[0] < 387:
            return None

        def pt(idx: int) -> np.ndarray:
            return points[idx]

        eye_span = self._safe_distance(pt(33), pt(263))
        if eye_span <= 1e-6:
            return None

        mouth_width = self._safe_distance(pt(61), pt(291))
        mouth_open = self._safe_distance(pt(13), pt(14)) / max(1e-6, mouth_width)

        left_eye_open = self._safe_distance(pt(159), pt(145)) / max(1e-6, self._safe_distance(pt(33), pt(133)))
        right_eye_open = self._safe_distance(pt(386), pt(374)) / max(1e-6, self._safe_distance(pt(362), pt(263)))
        eye_open = (left_eye_open + right_eye_open) / 2.0

        brow_raise = (
            self._safe_distance(pt(70), pt(159)) + self._safe_distance(pt(300), pt(386))
        ) / (2.0 * eye_span)

        brow_furrow = self._safe_distance(pt(65), pt(295)) / eye_span

        return {
            "mouth_open": float(mouth_open),
            "mouth_wide": float(mouth_width / eye_span),
            "eye_open": float(eye_open),
            "brow_raise": float(brow_raise),
            "brow_furrow": float(brow_furrow),
        }

    def _apply_emotion_smoothing(self, probs: Dict[str, float]) -> Dict[str, float]:
        for label in EMOTIONS:
            prev = self._emotion_ema.get(label, 0.0)
            curr = float(probs.get(label, 0.0))
            self._emotion_ema[label] = self._emotion_alpha * curr + (1.0 - self._emotion_alpha) * prev
        scores = np.array([self._emotion_ema[label] for label in EMOTIONS], dtype=np.float32)
        smoothed = normalize_probs(scores)
        return {label: float(value) for label, value in zip(EMOTIONS, smoothed)}

    def _predict_emotion(self, crop_bgr: np.ndarray, points: Optional[np.ndarray]) -> Dict[str, float]:
        heuristic = self._heuristic_emotion(crop_bgr)
        if points is None:
            return self._apply_emotion_smoothing(heuristic)

        if self.custom_emotion_samples:
            sample_probs = self._predict_emotion_from_samples(points)
            return self._apply_emotion_smoothing(sample_probs)

        neutral_only = {label: (1.0 if label == "Neutral" else 0.0) for label in EMOTIONS}
        return self._apply_emotion_smoothing(neutral_only)

    def _predict_emotion_from_samples(self, points: np.ndarray) -> Dict[str, float]:
        features = self._extract_landmark_features(points)
        if not features:
            return {label: 1.0 / len(EMOTIONS) for label in EMOTIONS}

        target = self._features_to_vector(features)
        distances: List[Tuple[str, float]] = []
        for item in self.custom_emotion_samples:
            label = item.get("label")
            sample_features = item.get("features")
            if label not in EMOTIONS or not isinstance(sample_features, dict):
                continue
            vec = self._features_to_vector(sample_features)
            dist = float(np.linalg.norm(target - vec))
            distances.append((label, dist))

        if not distances:
            return {label: 1.0 / len(EMOTIONS) for label in EMOTIONS}

        distances.sort(key=lambda item: item[1])
        k = min(5, len(distances))
        scores = {label: 0.0 for label in EMOTIONS}
        for label, dist in distances[:k]:
            weight = 1.0 / (dist + 1e-6)
            scores[label] += weight

        probs = normalize_probs(np.array([scores[label] for label in EMOTIONS], dtype=np.float32))
        return {label: float(value) for label, value in zip(EMOTIONS, probs)}

    def _features_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        return np.array([float(features.get(key, 0.0)) for key in self.FEATURE_KEYS], dtype=np.float32)

    def _apply_emotion_rules(self, features: Dict[str, float], probs: Dict[str, float]) -> Dict[str, float]:
        mouth_open = features.get("mouth_open", 0.0)
        mouth_wide = features.get("mouth_wide", 0.0)
        brow_raise = features.get("brow_raise", 0.0)

        surprise = probs.get("Surprised", 0.0)
        if mouth_open < 0.30 or brow_raise < 0.14:
            probs["Surprised"] = surprise * 0.55

        if mouth_wide > 0.92 and mouth_open > 0.22:
            probs["Happy"] = probs.get("Happy", 0.0) * 1.25

        if mouth_open < 0.16 and mouth_wide < 0.82:
            probs["Sad"] = probs.get("Sad", 0.0) * 1.15

        return probs

    def _recognize(self, embedding: Optional[np.ndarray]) -> Tuple[str, float]:
        if embedding is None:
            return "Unknown", 1.0

        best_name = "Unknown"
        best_distance = 1.0

        for name, db_emb in self.db.all_embeddings():
            candidate = db_emb
            if candidate.size > self.embedding_size:
                candidate = candidate[: self.embedding_size]
            elif candidate.size < self.embedding_size:
                candidate = np.pad(candidate, (0, self.embedding_size - candidate.size), mode="constant")

            distance = cosine_distance(embedding, candidate)
            if distance < best_distance:
                best_distance = distance
                best_name = name

        if best_distance >= self.threshold:
            return "Unknown", float(best_distance)
        return best_name, float(best_distance)

    def process_frame(self, frame_bgr: np.ndarray) -> FaceAnalysisResult:
        now = time.perf_counter()
        dt = max(1e-6, now - self._last_tick)
        self._last_tick = now
        fps = 1.0 / dt

        frame = frame_bgr.copy()
        h, w = frame.shape[:2]
        found_face = False
        name = "Unknown"
        emotion = "Neutral"
        probs = {k: (1.0 if k == "Neutral" else 0.0) for k in EMOTIONS}
        distance = 1.0
        embedding = None
        bbox = None
        landmarks = None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        if result.multi_face_landmarks:
            found_face = True
            mesh = result.multi_face_landmarks[0]
            landmarks = mesh.landmark
            pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
            bbox = self._bounding_box_from_landmarks(pts, w, h)

            crop = self._safe_crop(frame, bbox)
            self.last_crop = crop.copy()
            self.last_landmarks = pts.copy()
            landmarks = pts.copy()

            embedding = self._compute_embedding(crop, pts)
            self.last_embedding = embedding.copy() if embedding is not None else None

            name, distance = self._recognize(embedding)
            probs = self._predict_emotion(crop, pts)
            emotion = max(probs, key=probs.get)

            x1, y1, x2, y2 = bbox
            box_color = EMOTION_COLORS.get(emotion, (180, 120, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            label = f"{name} | {emotion}"
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
            )

            # Mesh is rendered in the side panel UI, not on the face.

        return FaceAnalysisResult(
            frame=frame,
            found_face=found_face,
            name=name,
            emotion=emotion,
            emotion_probs=probs,
            distance=distance,
            embedding=embedding,
            bbox=bbox,
            landmarks=landmarks,
            fps=float(fps),
        )

    def set_threshold(self, threshold: float) -> None:
        self.threshold = float(np.clip(threshold, 0.4, 0.8))

    def register_last_face(self, person_name: str) -> bool:
        if not person_name:
            return False
        if self.last_embedding is None and self.last_crop is not None:
            self.last_embedding = self._compute_embedding(self.last_crop, self.last_landmarks)
        if self.last_embedding is None:
            return False
        self.db.add_embedding(person_name.strip(), self.last_embedding)
        return True

    def record_emotion_sample(self, label: str) -> bool:
        if label not in EMOTIONS or self.last_landmarks is None:
            return False
        features = self._extract_landmark_features(self.last_landmarks)
        if not features:
            return False
        self.custom_emotion_samples.append({"label": label, "features": features})
        self._save_custom_emotions()
        return True

    def facenet_test_report(self, threshold: float | None = None) -> str:
        if self.last_embedding is None:
            return "No active face embedding."

        current_threshold = self.threshold if threshold is None else threshold
        lines: List[str] = [f"Threshold: {current_threshold:.3f}"]
        distances: List[Tuple[str, float]] = []

        for name, db_emb in self.db.all_embeddings():
            vec = db_emb
            if vec.size > self.embedding_size:
                vec = vec[: self.embedding_size]
            elif vec.size < self.embedding_size:
                vec = np.pad(vec, (0, self.embedding_size - vec.size), mode="constant")

            dist = cosine_distance(self.last_embedding, vec)
            distances.append((name, float(dist)))

        if not distances:
            lines.append("Face DB empty.")
            return "\n".join(lines)

        distances.sort(key=lambda item: item[1])
        top = distances[:5]
        for idx, (name, dist) in enumerate(top, start=1):
            tag = "MATCH" if dist < current_threshold else "NO_MATCH"
            lines.append(f"{idx}. {name:<20} d={dist:.4f} {tag}")

        return "\n".join(lines)

    def save_last_capture(self, path: str | Path) -> bool:
        if self.last_crop is None:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), self.last_crop))
