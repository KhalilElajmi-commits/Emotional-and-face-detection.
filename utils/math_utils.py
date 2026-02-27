# Copyright (c) 2026 Khalil ElAjmi
# Licensed under the MIT License.
# See LICENSE file in the project root for full license information.

from __future__ import annotations

import numpy as np


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 1.0
    similarity = float(np.dot(a, b) / (a_norm * b_norm))
    return 1.0 - similarity


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def normalize_probs(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = np.clip(values, 1e-9, None)
    total = float(values.sum())
    if total <= 0:
        return np.ones_like(values) / len(values)
    return values / total


def reduce_to_2d(vectors: np.ndarray) -> np.ndarray:
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)

    centered = vectors - vectors.mean(axis=0, keepdims=True)
    if centered.shape[0] == 1:
        return np.array([[0.0, 0.0]], dtype=np.float32)

    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    if s.size < 2:
        coords = np.column_stack([u[:, 0] * s[0], np.zeros((u.shape[0],), dtype=np.float32)])
        return coords.astype(np.float32)
    coords = np.column_stack([u[:, 0] * s[0], u[:, 1] * s[1]])
    return coords.astype(np.float32)
