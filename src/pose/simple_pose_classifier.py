# -*- coding: utf-8 -*-
"""Simple pose classifier scaffolding.

This module is no longer a pure hand-written rule classifier. It now provides:

1. A reusable feature extractor for upper-body MediaPipe Pose sequences.
2. A lightweight rule-based baseline for quick demos.
3. A traditional-model wrapper that can load sklearn-style classifiers.

The external API remains compatible with the current realtime app:

- ``predict_emotion(...)``
- ``predict_with_neutral_priority(...)``

Recommended long-term usage is:

1. Extract features with :class:`PoseFeatureExtractor`
2. Train a traditional classifier offline
3. Load that classifier with :class:`TraditionalPoseClassifier`
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import joblib
except ImportError:  # pragma: no cover - optional dependency
    joblib = None


KEYPOINT_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
]

UPPER_BODY_NUM_JOINTS = len(KEYPOINT_NAMES)
HEAD_INDICES = list(range(0, 11))
SHOULDER_INDICES = [11, 12]
ELBOW_INDICES = [13, 14]
WRIST_INDICES = [15, 16]

DEFAULT_3CLASS_LABELS = ["neutral", "negative", "positive"]
DEFAULT_4CLASS_LABELS = ["angry", "sad", "neutral", "happy"]
DEFAULT_STATS = ("mean", "std", "min", "max", "range", "median", "p10", "p90", "slope")


def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Return the angle in degrees formed by p1-p2-p3."""
    v1 = p1 - p2
    v2 = p3 - p2
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6
    cos_angle = float(np.dot(v1, v2) / denom)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def calculate_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Return Euclidean distance between two points."""
    return float(np.linalg.norm(p1 - p2))


def _safe_float(value: float) -> float:
    """Convert NaN/inf to finite float."""
    if not np.isfinite(value):
        return 0.0
    return float(value)


def _linear_slope(values: np.ndarray) -> float:
    """Return a simple slope estimate for a 1D sequence."""
    if values.size <= 1:
        return 0.0
    x = np.arange(values.size, dtype=np.float32)
    x_centered = x - x.mean()
    y_centered = values - values.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-6:
        return 0.0
    return _safe_float(float(np.dot(x_centered, y_centered) / denom))


def _softmax(scores: Sequence[float]) -> np.ndarray:
    """Compute a stable softmax."""
    arr = np.asarray(scores, dtype=np.float32)
    arr = arr - np.max(arr)
    exp_arr = np.exp(arr)
    return exp_arr / np.sum(exp_arr)


def _normalize_label(label: str) -> str:
    """Normalize raw labels to a small stable set."""
    mapping = {
        "neu": "neutral",
        "ang": "angry",
        "hap": "happy",
        "sad": "sad",
        "neg": "negative",
        "pos": "positive",
    }
    lower = label.lower()
    return mapping.get(lower, lower)


def _ensure_upper_body_shape(keypoints: np.ndarray) -> np.ndarray:
    """Normalize input to shape (T, 23, 4)."""
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D keypoints, got shape={arr.shape}")
    if arr.shape[1] < UPPER_BODY_NUM_JOINTS:
        raise ValueError(
            f"Expected at least {UPPER_BODY_NUM_JOINTS} joints, got {arr.shape[1]}"
        )
    if arr.shape[2] < 4:
        raise ValueError(f"Expected 4 channels [x,y,z,visibility], got {arr.shape[2]}")
    return arr[:, :UPPER_BODY_NUM_JOINTS, :4].astype(np.float32, copy=False)


@dataclass
class FeatureExtractionResult:
    """Container for extracted pose features."""

    features: Dict[str, float]
    frame_features: Dict[str, np.ndarray]
    normalized_keypoints: np.ndarray
    feature_names: List[str]
    feature_vector: np.ndarray


class PoseFeatureExtractor:
    """Extract handcrafted upper-body pose features from MediaPipe sequences."""

    def __init__(
        self,
        stats: Sequence[str] = DEFAULT_STATS,
        velocity_threshold: float = 0.015,
    ) -> None:
        self.stats = tuple(stats)
        self.velocity_threshold = float(velocity_threshold)

    def normalize_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Normalize pose sequence by shoulder center and shoulder width."""
        seq = _ensure_upper_body_shape(keypoints).copy()
        xyz = seq[:, :, :3]

        left_shoulder = xyz[:, 11, :]
        right_shoulder = xyz[:, 12, :]
        shoulder_center = (left_shoulder + right_shoulder) * 0.5
        shoulder_width = np.linalg.norm(right_shoulder - left_shoulder, axis=1, keepdims=True)
        shoulder_width = np.maximum(shoulder_width, 1e-4)

        xyz = xyz - shoulder_center[:, None, :]
        xyz = xyz / shoulder_width[:, None, :]
        seq[:, :, :3] = xyz
        return seq

    def extract_frame_features(self, keypoints: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract per-frame features from a normalized pose sequence."""
        seq = self.normalize_keypoints(keypoints)
        xyz = seq[:, :, :3]
        vis = seq[:, :, 3]
        xy = xyz[:, :, :2]

        nose = xy[:, 0, :]
        left_eye = xy[:, 2, :]
        right_eye = xy[:, 5, :]
        head_center = (left_eye + right_eye) * 0.5
        left_shoulder = xy[:, 11, :]
        right_shoulder = xy[:, 12, :]
        left_elbow = xy[:, 13, :]
        right_elbow = xy[:, 14, :]
        left_wrist = xy[:, 15, :]
        right_wrist = xy[:, 16, :]

        shoulder_center = (left_shoulder + right_shoulder) * 0.5
        shoulder_vec = right_shoulder - left_shoulder
        shoulder_width = np.linalg.norm(shoulder_vec, axis=1) + 1e-6
        shoulder_angle = np.degrees(np.arctan2(shoulder_vec[:, 1], shoulder_vec[:, 0]))

        head_offset = nose - shoulder_center
        head_height = head_offset[:, 1]
        head_lateral = head_offset[:, 0]
        head_depth = xyz[:, 0, 2] - (xyz[:, 11, 2] + xyz[:, 12, 2]) * 0.5
        head_angle = np.degrees(np.arctan2(head_lateral, np.abs(head_height) + 1e-6))
        body_lean = np.abs(head_lateral) / shoulder_width

        left_arm_angle = np.array(
            [calculate_angle(ls, le, lw) for ls, le, lw in zip(left_shoulder, left_elbow, left_wrist)],
            dtype=np.float32,
        )
        right_arm_angle = np.array(
            [calculate_angle(rs, re, rw) for rs, re, rw in zip(right_shoulder, right_elbow, right_wrist)],
            dtype=np.float32,
        )
        arm_angle_mean = (left_arm_angle + right_arm_angle) * 0.5

        left_wrist_height = left_wrist[:, 1] - left_shoulder[:, 1]
        right_wrist_height = right_wrist[:, 1] - right_shoulder[:, 1]
        wrist_height_mean = (left_wrist_height + right_wrist_height) * 0.5

        wrist_distance = np.linalg.norm(left_wrist - right_wrist, axis=1)
        elbow_distance = np.linalg.norm(left_elbow - right_elbow, axis=1)
        shoulder_ratio = shoulder_width / (np.linalg.norm(head_center - shoulder_center, axis=1) + 1e-6)
        limb_contraction = (
            np.linalg.norm(left_wrist - shoulder_center, axis=1)
            + np.linalg.norm(right_wrist - shoulder_center, axis=1)
        ) * 0.5
        symmetry = (
            np.abs(np.linalg.norm(left_wrist - left_shoulder, axis=1) - np.linalg.norm(right_wrist - right_shoulder, axis=1))
            + np.abs(left_wrist_height - right_wrist_height)
        ) * 0.5

        upper_box_width = np.max(xy[:, :17, 0], axis=1) - np.min(xy[:, :17, 0], axis=1)
        upper_box_height = np.max(xy[:, :17, 1], axis=1) - np.min(xy[:, :17, 1], axis=1)
        openness = upper_box_width * upper_box_height

        velocities = np.diff(xyz[:, :, :3], axis=0, prepend=xyz[:1, :, :3])
        speed = np.linalg.norm(velocities, axis=2)
        accel = np.diff(velocities, axis=0, prepend=velocities[:1])
        accel_mag = np.linalg.norm(accel, axis=2)

        head_speed = speed[:, 0]
        head_accel = accel_mag[:, 0]
        shoulder_speed = speed[:, 11:13].mean(axis=1)
        wrist_speed = speed[:, 15:17].mean(axis=1)
        upper_motion = speed[:, :17].mean(axis=1)
        vertical_motion = np.abs(velocities[:, :17, 1]).mean(axis=1)
        depth_motion = np.abs(velocities[:, :17, 2]).mean(axis=1)
        lateral_motion = np.abs(velocities[:, :17, 0]).mean(axis=1)
        stillness = (upper_motion < self.velocity_threshold).astype(np.float32)

        quality_visibility_mean = vis[:, :17].mean(axis=1)
        quality_visibility_low = (vis[:, :17] < 0.5).mean(axis=1)
        missing_ratio = (vis[:, :17] < 0.2).mean(axis=1)

        frame_features = {
            "shoulder_angle": shoulder_angle.astype(np.float32),
            "shoulder_height": ((left_shoulder[:, 1] + right_shoulder[:, 1]) * 0.5 - nose[:, 1]).astype(np.float32),
            "shoulder_width": shoulder_width.astype(np.float32),
            "head_angle": head_angle.astype(np.float32),
            "head_height": head_height.astype(np.float32),
            "head_lateral": head_lateral.astype(np.float32),
            "head_depth": head_depth.astype(np.float32),
            "left_arm_angle": left_arm_angle,
            "right_arm_angle": right_arm_angle,
            "arm_angle_mean": arm_angle_mean.astype(np.float32),
            "wrist_height_mean": wrist_height_mean.astype(np.float32),
            "body_lean": body_lean.astype(np.float32),
            "shoulder_ratio": shoulder_ratio.astype(np.float32),
            "wrist_distance": wrist_distance.astype(np.float32),
            "elbow_distance": elbow_distance.astype(np.float32),
            "limb_contraction": limb_contraction.astype(np.float32),
            "symmetry": symmetry.astype(np.float32),
            "openness": openness.astype(np.float32),
            "head_speed": head_speed.astype(np.float32),
            "head_accel": head_accel.astype(np.float32),
            "shoulder_speed": shoulder_speed.astype(np.float32),
            "wrist_speed": wrist_speed.astype(np.float32),
            "upper_motion": upper_motion.astype(np.float32),
            "vertical_motion": vertical_motion.astype(np.float32),
            "depth_motion": depth_motion.astype(np.float32),
            "lateral_motion": lateral_motion.astype(np.float32),
            "stillness": stillness.astype(np.float32),
            "visibility_mean": quality_visibility_mean.astype(np.float32),
            "visibility_low_ratio": quality_visibility_low.astype(np.float32),
            "missing_ratio": missing_ratio.astype(np.float32),
        }
        return frame_features

    def aggregate_frame_features(self, frame_features: Mapping[str, np.ndarray]) -> Dict[str, float]:
        """Aggregate per-frame features into a fixed-length feature dictionary."""
        aggregated: Dict[str, float] = {}
        num_frames = 0
        for values in frame_features.values():
            num_frames = max(num_frames, int(values.shape[0]))

        aggregated["quality_num_frames"] = float(num_frames)
        aggregated["quality_effective_frames"] = float(
            num_frames - int(np.sum(frame_features.get("missing_ratio", np.zeros(num_frames)) > 0.8))
        )

        for name, values in frame_features.items():
            arr = np.asarray(values, dtype=np.float32)
            if arr.size == 0:
                arr = np.zeros(1, dtype=np.float32)

            for stat in self.stats:
                key = f"{name}_{stat}"
                if stat == "mean":
                    aggregated[key] = _safe_float(float(np.mean(arr)))
                elif stat == "std":
                    aggregated[key] = _safe_float(float(np.std(arr)))
                elif stat == "min":
                    aggregated[key] = _safe_float(float(np.min(arr)))
                elif stat == "max":
                    aggregated[key] = _safe_float(float(np.max(arr)))
                elif stat == "range":
                    aggregated[key] = _safe_float(float(np.max(arr) - np.min(arr)))
                elif stat == "median":
                    aggregated[key] = _safe_float(float(np.median(arr)))
                elif stat == "p10":
                    aggregated[key] = _safe_float(float(np.percentile(arr, 10)))
                elif stat == "p90":
                    aggregated[key] = _safe_float(float(np.percentile(arr, 90)))
                elif stat == "slope":
                    aggregated[key] = _linear_slope(arr)
                else:
                    raise ValueError(f"Unsupported stat: {stat}")

        aggregated["quality_active_ratio"] = _safe_float(
            float(np.mean(frame_features.get("upper_motion", np.zeros(num_frames)) > self.velocity_threshold))
        )
        return aggregated

    def extract(self, keypoints: np.ndarray) -> FeatureExtractionResult:
        """Extract normalized pose features and a stable feature vector."""
        normalized = self.normalize_keypoints(keypoints)
        frame_features = self.extract_frame_features(normalized)
        features = self.aggregate_frame_features(frame_features)
        feature_names = sorted(features.keys())
        feature_vector = np.asarray([features[name] for name in feature_names], dtype=np.float32)
        return FeatureExtractionResult(
            features=features,
            frame_features=dict(frame_features),
            normalized_keypoints=normalized,
            feature_names=feature_names,
            feature_vector=feature_vector,
        )


class RuleBasedPoseClassifier:
    """A lightweight rule-based baseline built on top of extracted features."""

    def __init__(self, num_classes: int = 3) -> None:
        if num_classes not in (3, 4):
            raise ValueError("num_classes must be 3 or 4")
        self.num_classes = num_classes
        self.labels = DEFAULT_3CLASS_LABELS if num_classes == 3 else DEFAULT_4CLASS_LABELS

    def predict_proba(self, features: Mapping[str, float]) -> Dict[str, float]:
        """Predict heuristic probabilities from aggregated features."""
        if self.num_classes == 3:
            scores = self._score_three_class(features)
        else:
            scores = self._score_four_class(features)

        probs = _softmax([scores[label] for label in self.labels])
        return {label: float(prob) for label, prob in zip(self.labels, probs)}

    def _score_three_class(self, features: Mapping[str, float]) -> Dict[str, float]:
        negative_score = 0.0
        positive_score = 0.0
        neutral_score = 0.0

        if features["shoulder_height_mean"] < -0.05:
            negative_score += 1.0
        if features["head_height_mean"] > 0.08:
            negative_score += 1.0
        if features["arm_angle_mean_mean"] < 125:
            negative_score += 0.8
        if features["limb_contraction_mean"] < 0.8:
            negative_score += 0.6
        if features["body_lean_mean"] > 0.25:
            negative_score += 0.4
        if features["upper_motion_mean"] > 0.03:
            negative_score += 0.3

        if abs(features["shoulder_height_mean"]) < 0.05:
            positive_score += 0.6
        if 105 < features["arm_angle_mean_mean"] < 150:
            positive_score += 0.8
        if -8 < features["head_angle_mean"] < 2:
            positive_score += 0.4
        if features["body_lean_mean"] < 0.2:
            positive_score += 0.4
        if features["upper_motion_mean"] > 0.02 and features["stillness_mean"] < 0.8:
            positive_score += 0.3

        if features["stillness_mean"] > 0.75:
            neutral_score += 0.8
        if features["body_lean_mean"] < 0.12:
            neutral_score += 0.6
        if abs(features["head_angle_mean"]) < 5:
            neutral_score += 0.5
        if 130 < features["arm_angle_mean_mean"] < 165:
            neutral_score += 0.4
        if features["visibility_mean_mean"] > 0.6:
            neutral_score += 0.2

        return {"neutral": neutral_score, "negative": negative_score, "positive": positive_score}

    def _score_four_class(self, features: Mapping[str, float]) -> Dict[str, float]:
        angry_score = 0.0
        sad_score = 0.0
        neutral_score = 0.0
        happy_score = 0.0

        if features["shoulder_height_mean"] < -0.05:
            angry_score += 0.8
        if features["arm_angle_mean_mean"] < 125:
            angry_score += 0.8
        if features["body_lean_mean"] > 0.25:
            angry_score += 0.5
        if features["upper_motion_mean"] > 0.03:
            angry_score += 0.4

        if features["head_height_mean"] > 0.08:
            sad_score += 0.9
        if features["shoulder_height_mean"] > 0.08:
            sad_score += 0.8
        if features["limb_contraction_mean"] < 0.8:
            sad_score += 0.5
        if features["upper_motion_mean"] < 0.015:
            sad_score += 0.4

        if features["stillness_mean"] > 0.75:
            neutral_score += 0.9
        if features["body_lean_mean"] < 0.12:
            neutral_score += 0.6
        if abs(features["head_angle_mean"]) < 5:
            neutral_score += 0.5
        if 130 < features["arm_angle_mean_mean"] < 165:
            neutral_score += 0.5

        if abs(features["shoulder_height_mean"]) < 0.05:
            happy_score += 0.5
        if 105 < features["arm_angle_mean_mean"] < 150:
            happy_score += 0.7
        if features["body_lean_mean"] < 0.2:
            happy_score += 0.3
        if 0.02 < features["upper_motion_mean"] < 0.05:
            happy_score += 0.4

        return {
            "angry": angry_score,
            "sad": sad_score,
            "neutral": neutral_score,
            "happy": happy_score,
        }


class TraditionalPoseClassifier:
    """Wrapper for sklearn-style traditional classifiers."""

    def __init__(
        self,
        model: Any,
        feature_names: Sequence[str],
        labels: Optional[Sequence[str]] = None,
        extractor: Optional[PoseFeatureExtractor] = None,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.labels = [_normalize_label(label) for label in labels] if labels else self._infer_labels(model)
        self.extractor = extractor or PoseFeatureExtractor()

    @classmethod
    def load(
        cls,
        model_path: str,
        metadata_path: Optional[str] = None,
        extractor: Optional[PoseFeatureExtractor] = None,
    ) -> "TraditionalPoseClassifier":
        """Load a classifier and optional metadata from disk."""
        path = Path(model_path)
        if path.suffix in {".joblib", ".jl"}:
            if joblib is None:
                raise RuntimeError("joblib is required to load .joblib model files")
            payload = joblib.load(path)
        else:
            with open(path, "rb") as f:
                payload = pickle.load(f)

        metadata: Dict[str, Any] = {}
        if metadata_path:
            metadata_file = Path(metadata_path)
            if metadata_file.suffix in {".joblib", ".jl"}:
                if joblib is None:
                    raise RuntimeError("joblib is required to load .joblib metadata files")
                metadata = dict(joblib.load(metadata_file))
            else:
                with open(metadata_file, "rb") as f:
                    metadata = dict(pickle.load(f))

        if isinstance(payload, dict) and "model" in payload:
            metadata = {**payload, **metadata}
            model = metadata["model"]
        else:
            model = payload

        feature_names = metadata.get("feature_names")
        if not feature_names:
            raise ValueError("Traditional model metadata must include feature_names")

        labels = metadata.get("labels") or metadata.get("class_names")
        return cls(model=model, feature_names=feature_names, labels=labels, extractor=extractor)

    def _infer_labels(self, model: Any) -> List[str]:
        """Infer labels from a sklearn-like model if possible."""
        classes = getattr(model, "classes_", None)
        if classes is None:
            raise ValueError("labels must be provided when model.classes_ is unavailable")
        return [_normalize_label(str(label)) for label in classes]

    def vectorize_features(self, features: Mapping[str, float]) -> np.ndarray:
        """Convert a feature dict into the model's expected vector order."""
        return np.asarray([float(features.get(name, 0.0)) for name in self.feature_names], dtype=np.float32)

    def predict_proba_from_features(self, features: Mapping[str, float]) -> Dict[str, float]:
        """Predict probabilities from a feature dict."""
        vector = self.vectorize_features(features).reshape(1, -1)

        if hasattr(self.model, "predict_proba"):
            probs = np.asarray(self.model.predict_proba(vector)[0], dtype=np.float32)
        elif hasattr(self.model, "decision_function"):
            decision = np.asarray(self.model.decision_function(vector), dtype=np.float32)
            if decision.ndim == 1:
                decision = np.stack([-decision, decision], axis=1)
            probs = _softmax(decision[0])
        else:
            pred = self.model.predict(vector)
            pred_label = _normalize_label(str(pred[0]))
            probs = np.zeros(len(self.labels), dtype=np.float32)
            probs[self.labels.index(pred_label)] = 1.0

        return {label: float(prob) for label, prob in zip(self.labels, probs)}

    def predict_proba(self, keypoints: np.ndarray) -> Dict[str, float]:
        """Predict probabilities directly from keypoints."""
        extracted = self.extractor.extract(keypoints)
        return self.predict_proba_from_features(extracted.features)

    def predict(self, keypoints: np.ndarray) -> Dict[str, Any]:
        """Predict label, confidence, and extracted features."""
        extracted = self.extractor.extract(keypoints)
        probs = self.predict_proba_from_features(extracted.features)
        label = max(probs, key=probs.get)
        return {
            "label": label,
            "conf": probs[label],
            "probs": probs,
            "features": extracted.features,
            "feature_names": extracted.feature_names,
            "feature_vector": extracted.feature_vector.tolist(),
        }


def extract_features(keypoints: np.ndarray) -> Dict[str, float]:
    """Compatibility wrapper: return aggregated handcrafted features."""
    return PoseFeatureExtractor().extract(keypoints).features


def extract_feature_vector(keypoints: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Return a stable feature vector and its feature-name order."""
    extracted = PoseFeatureExtractor().extract(keypoints)
    return extracted.feature_vector, extracted.feature_names


def classify_emotion(features: Dict[str, float], num_classes: int = 3) -> Dict[str, float]:
    """Compatibility wrapper for the rule-based baseline."""
    classifier = RuleBasedPoseClassifier(num_classes=num_classes)
    return classifier.predict_proba(features)


def predict_emotion(
    keypoints: np.ndarray,
    num_classes: int = 3,
    classifier: Optional[Any] = None,
) -> Dict[str, Any]:
    """Predict emotion using a provided classifier or the rule-based baseline.

    Args:
        keypoints: Pose array with shape (23, 4) or (T, 23, 4).
        num_classes: Number of labels for the rule-based baseline.
        classifier: Optional classifier object. Supported forms:
            - ``TraditionalPoseClassifier``
            - Any object with ``predict(keypoints)`` returning the standard dict
            - Any object with ``predict_proba(features)``

    Returns:
        Standardized prediction dictionary.
    """
    extracted = PoseFeatureExtractor().extract(keypoints)

    if classifier is None:
        probs = classify_emotion(extracted.features, num_classes=num_classes)
    elif isinstance(classifier, TraditionalPoseClassifier):
        probs = classifier.predict_proba_from_features(extracted.features)
    elif hasattr(classifier, "predict"):
        result = classifier.predict(keypoints)
        result.setdefault("features", extracted.features)
        result.setdefault("feature_names", extracted.feature_names)
        result.setdefault("feature_vector", extracted.feature_vector.tolist())
        return result
    elif hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(extracted.features)
    else:
        raise TypeError("Unsupported classifier type")

    label = max(probs, key=probs.get)
    return {
        "label": label,
        "conf": float(probs[label]),
        "probs": dict(probs),
        "features": extracted.features,
        "feature_names": extracted.feature_names,
        "feature_vector": extracted.feature_vector.tolist(),
    }


def predict_with_neutral_priority(
    keypoints: np.ndarray,
    neutral_thresh: float = 0.3,
    num_classes: int = 3,
    classifier: Optional[Any] = None,
) -> Dict[str, Any]:
    """Predict emotion, forcing ``neutral`` if its probability exceeds a threshold."""
    result = predict_emotion(keypoints, num_classes=num_classes, classifier=classifier)
    neutral_prob = float(result["probs"].get("neutral", 0.0))
    if neutral_prob >= neutral_thresh:
        result["label"] = "neutral"
        result["conf"] = neutral_prob
    return result


if __name__ == "__main__":
    kp_neutral = np.zeros((23, 4), dtype=np.float32)
    kp_neutral[0] = [0.5, 0.3, 0.0, 0.9]
    kp_neutral[2] = [0.48, 0.28, 0.0, 0.9]
    kp_neutral[5] = [0.52, 0.28, 0.0, 0.9]
    kp_neutral[11] = [0.45, 0.4, 0.0, 0.9]
    kp_neutral[12] = [0.55, 0.4, 0.0, 0.9]
    kp_neutral[13] = [0.43, 0.55, 0.0, 0.9]
    kp_neutral[14] = [0.57, 0.55, 0.0, 0.9]
    kp_neutral[15] = [0.42, 0.7, 0.0, 0.9]
    kp_neutral[16] = [0.58, 0.7, 0.0, 0.9]

    extractor = PoseFeatureExtractor()
    extracted = extractor.extract(kp_neutral)
    print("feature_count =", len(extracted.feature_names))
    print("neutral prediction =", predict_emotion(kp_neutral, num_classes=3))
