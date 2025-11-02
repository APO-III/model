"""
Funciones auxiliares reutilizables
"""

import numpy as np
from typing import Tuple, List
import cv2


def ensure_dir(directory: str) -> None:
    """Crea directorio si no existe"""
    Path(directory).mkdir(parents=True, exist_ok=True)


def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Calcula el ángulo entre tres puntos (p1-p2-p3)

    Args:
        p1, p2, p3: Arrays de shape (2,) o (3,) con coordenadas

    Returns:
        Ángulo en grados [0, 180]
    """
    v1 = p1 - p2
    v2 = p3 - p2

    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))

    return np.degrees(angle)


def calculate_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Distancia euclidiana entre dos puntos"""
    return np.linalg.norm(p1 - p2)


def normalize_by_height(
    landmarks: np.ndarray, nose_idx: int = 0, hip_idx: int = 23
) -> np.ndarray:
    """
    Normaliza landmarks por la altura de la persona

    Args:
        landmarks: Array de shape (num_landmarks, 3) o (num_landmarks, 2)
        nose_idx: Índice del punto de la nariz
        hip_idx: Índice de una cadera

    Returns:
        Landmarks normalizados
    """
    if len(landmarks) == 0:
        return landmarks

    # Altura = distancia nariz a cadera
    height = calculate_distance(landmarks[nose_idx], landmarks[hip_idx])

    if height < 1e-6:  # Evitar división por cero
        return landmarks

    return landmarks / height


def resample_video_frames(
    frames: List[np.ndarray], target_fps: int = 30, source_fps: int = None
) -> List[np.ndarray]:
    """
    Resamplea frames de video a un FPS objetivo

    Args:
        frames: Lista de frames (numpy arrays)
        target_fps: FPS objetivo
        source_fps: FPS original (si es None, se estima)

    Returns:
        Lista de frames resampleados
    """
    if source_fps is None or source_fps == target_fps:
        return frames

    num_frames = len(frames)
    ratio = target_fps / source_fps
    target_num_frames = int(num_frames * ratio)

    indices = np.linspace(0, num_frames - 1, target_num_frames).astype(int)

    return [frames[i] for i in indices]


def smooth_landmarks(
    landmarks_sequence: np.ndarray, window_size: int = 5
) -> np.ndarray:
    """
    Suaviza secuencia de landmarks con filtro de media móvil

    Args:
        landmarks_sequence: Array de shape (num_frames, num_landmarks, 3)
        window_size: Tamaño de la ventana de suavizado

    Returns:
        Landmarks suavizados
    """
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(landmarks_sequence, size=window_size, axis=0)
