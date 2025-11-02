"""
Extracción de features desde landmarks
"""

import numpy as np
from typing import Tuple, Optional
from scipy.signal import find_peaks
from scipy.spatial.distance import euclidean

from src.utils.helpers import calculate_angle, calculate_distance
from src.utils.logger import project_logger

logger = project_logger


class FeatureExtractor:
    """
    Extrae features de una secuencia de landmarks
    Features diseñadas para ser invariantes a la fisiología
    """

    # Índices de MediaPipe (33 landmarks)
    LANDMARK_INDICES = {
        "nose": 0,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28,
        "left_heel": 29,
        "right_heel": 30,
        "left_foot_index": 31,
        "right_foot_index": 32,
    }

    def __init__(self):
        self.feature_cache = {}

    def extract_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extrae todas las features de una secuencia de landmarks

        Args:
            landmarks: Array de shape (num_frames, 33, 4) [x, y, z, visibility]

        Returns:
            Array de shape (num_frames, num_features)
        """
        num_frames = len(landmarks)
        all_features = []

        # Normalizar landmarks por altura
        landmarks_normalized = self._normalize_by_height(landmarks)

        for frame_idx in range(num_frames):
            frame_landmarks = landmarks_normalized[frame_idx]

            # Extraer features por grupo
            angles = self._extract_angles(frame_landmarks)
            distances = self._extract_distances(frame_landmarks)
            ratios = self._extract_ratios(frame_landmarks)
            directions = self._extract_directions(frame_landmarks)

            # Velocidades requieren frame anterior
            if frame_idx > 0:
                prev_landmarks = landmarks_normalized[frame_idx - 1]
                velocities = self._extract_velocities(prev_landmarks, frame_landmarks)
            else:
                velocities = np.zeros(10)  # Primera frame: velocidad = 0

            # Temporal features requieren ventana
            if frame_idx >= 10:  # Necesitamos al menos 10 frames
                window = landmarks_normalized[max(0, frame_idx - 10) : frame_idx + 1]
                temporal = self._extract_temporal(window)
            else:
                temporal = np.zeros(8)

            # Concatenar todas las features
            frame_features = np.concatenate(
                [
                    angles,  # 12
                    distances,  # 8
                    ratios,  # 6
                    directions,  # 6
                    velocities,  # 10
                    temporal,  # 8
                ]
            )

            all_features.append(frame_features)

        features_array = np.array(all_features)  # Shape: (num_frames, 50)

        # Suavizar features con filtro de media móvil
        features_array = self._smooth_features(features_array, window_size=5)

        return features_array

    # ============= NORMALIZACIÓN =============

    def _normalize_by_height(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normaliza landmarks por la altura de la persona
        CRÍTICO para invariancia fisiológica
        """
        normalized = landmarks.copy()

        for frame_idx in range(len(landmarks)):
            frame = landmarks[frame_idx]

            # Calcular altura: nariz a promedio de caderas
            nose = frame[self.LANDMARK_INDICES["nose"], :3]
            left_hip = frame[self.LANDMARK_INDICES["left_hip"], :3]
            right_hip = frame[self.LANDMARK_INDICES["right_hip"], :3]
            hip_center = (left_hip + right_hip) / 2

            height = calculate_distance(nose, hip_center)

            if height < 0.01:  # Evitar división por cero
                continue

            # Normalizar x, y, z (no visibility)
            normalized[frame_idx, :, :3] = frame[:, :3] / height

            # Centrar en el origen (cadera)
            normalized[frame_idx, :, :3] -= hip_center / height

        return normalized

    # ============= GRUPO 1: ÁNGULOS =============

    def _extract_angles(self, landmarks: np.ndarray) -> np.ndarray:
        """Extrae 12 ángulos articulares"""
        idx = self.LANDMARK_INDICES

        angles = []

        # Ángulo cadera izq (muslo-tronco)
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["left_shoulder"], :3],
                landmarks[idx["left_hip"], :3],
                landmarks[idx["left_knee"], :3],
            )
        )

        # Ángulo cadera der
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["right_shoulder"], :3],
                landmarks[idx["right_hip"], :3],
                landmarks[idx["right_knee"], :3],
            )
        )

        # Ángulo rodilla izq
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["left_hip"], :3],
                landmarks[idx["left_knee"], :3],
                landmarks[idx["left_ankle"], :3],
            )
        )

        # Ángulo rodilla der
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["right_hip"], :3],
                landmarks[idx["right_knee"], :3],
                landmarks[idx["right_ankle"], :3],
            )
        )

        # Ángulo tobillo izq
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["left_knee"], :3],
                landmarks[idx["left_ankle"], :3],
                landmarks[idx["left_foot_index"], :3],
            )
        )

        # Ángulo tobillo der
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["right_knee"], :3],
                landmarks[idx["right_ankle"], :3],
                landmarks[idx["right_foot_index"], :3],
            )
        )

        # Ángulo cadera frontal izq (abducción)
        left_hip = landmarks[idx["left_hip"], :3]
        right_hip = landmarks[idx["right_hip"], :3]
        left_knee = landmarks[idx["left_knee"], :3]

        # Vector vertical
        vertical = np.array([0, -1, 0])
        hip_to_knee = left_knee - left_hip
        angle_frontal_left = np.arccos(
            np.clip(
                np.dot(hip_to_knee, vertical) / (np.linalg.norm(hip_to_knee) + 1e-8),
                -1,
                1,
            )
        )
        angles.append(np.degrees(angle_frontal_left))

        # Ángulo cadera frontal der
        hip_to_knee = landmarks[idx["right_knee"], :3] - right_hip
        angle_frontal_right = np.arccos(
            np.clip(
                np.dot(hip_to_knee, vertical) / (np.linalg.norm(hip_to_knee) + 1e-8),
                -1,
                1,
            )
        )
        angles.append(np.degrees(angle_frontal_right))

        # Ángulo hombro izq
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["left_hip"], :3],
                landmarks[idx["left_shoulder"], :3],
                landmarks[idx["left_elbow"], :3],
            )
        )

        # Ángulo hombro der
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["right_hip"], :3],
                landmarks[idx["right_shoulder"], :3],
                landmarks[idx["right_elbow"], :3],
            )
        )

        # Ángulo codo izq
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["left_shoulder"], :3],
                landmarks[idx["left_elbow"], :3],
                landmarks[idx["left_wrist"], :3],
            )
        )

        # Ángulo codo der
        angles.append(
            self._calc_angle_safe(
                landmarks[idx["right_shoulder"], :3],
                landmarks[idx["right_elbow"], :3],
                landmarks[idx["right_wrist"], :3],
            )
        )

        return np.array(angles)

    # ============= GRUPO 2: DISTANCIAS =============

    def _extract_distances(self, landmarks: np.ndarray) -> np.ndarray:
        """Extrae 8 distancias normalizadas"""
        idx = self.LANDMARK_INDICES

        distances = []

        # Stride length (distancia entre tobillos)
        stride = calculate_distance(
            landmarks[idx["left_ankle"], :3], landmarks[idx["right_ankle"], :3]
        )
        distances.append(stride)

        # Step width (separación lateral)
        step_width = abs(
            landmarks[idx["left_ankle"], 0] - landmarks[idx["right_ankle"], 0]
        )
        distances.append(step_width)

        # Arm swing left (distancia muñeca-cadera)
        arm_swing_l = calculate_distance(
            landmarks[idx["left_wrist"], :3], landmarks[idx["left_hip"], :3]
        )
        distances.append(arm_swing_l)

        # Arm swing right
        arm_swing_r = calculate_distance(
            landmarks[idx["right_wrist"], :3], landmarks[idx["right_hip"], :3]
        )
        distances.append(arm_swing_r)

        # Shoulder-hip distance (postura)
        shoulder_center = (
            landmarks[idx["left_shoulder"], :3] + landmarks[idx["right_shoulder"], :3]
        ) / 2
        hip_center = (
            landmarks[idx["left_hip"], :3] + landmarks[idx["right_hip"], :3]
        ) / 2
        torso_length = calculate_distance(shoulder_center, hip_center)
        distances.append(torso_length)

        # Knee-ankle distance left
        knee_ankle_l = calculate_distance(
            landmarks[idx["left_knee"], :3], landmarks[idx["left_ankle"], :3]
        )
        distances.append(knee_ankle_l)

        # Knee-ankle distance right
        knee_ankle_r = calculate_distance(
            landmarks[idx["right_knee"], :3], landmarks[idx["right_ankle"], :3]
        )
        distances.append(knee_ankle_r)

        # Feet ground clearance (altura promedio de pies)
        feet_height = (
            landmarks[idx["left_ankle"], 1] + landmarks[idx["right_ankle"], 1]
        ) / 2
        distances.append(abs(feet_height))

        return np.array(distances)

    # ============= GRUPO 3: RATIOS =============

    def _extract_ratios(self, landmarks: np.ndarray) -> np.ndarray:
        """Extrae 6 ratios independientes de tamaño"""
        idx = self.LANDMARK_INDICES

        ratios = []

        # Leg extension ratio left (extensión de pierna)
        hip_knee_l = calculate_distance(
            landmarks[idx["left_hip"], :3], landmarks[idx["left_knee"], :3]
        )
        knee_ankle_l = calculate_distance(
            landmarks[idx["left_knee"], :3], landmarks[idx["left_ankle"], :3]
        )
        ratio_l = knee_ankle_l / (hip_knee_l + 1e-8)
        ratios.append(ratio_l)

        # Leg extension ratio right
        hip_knee_r = calculate_distance(
            landmarks[idx["right_hip"], :3], landmarks[idx["right_knee"], :3]
        )
        knee_ankle_r = calculate_distance(
            landmarks[idx["right_knee"], :3], landmarks[idx["right_ankle"], :3]
        )
        ratio_r = knee_ankle_r / (hip_knee_r + 1e-8)
        ratios.append(ratio_r)

        # Arm-body ratio left
        shoulder_elbow_l = calculate_distance(
            landmarks[idx["left_shoulder"], :3], landmarks[idx["left_elbow"], :3]
        )
        shoulder_hip_l = calculate_distance(
            landmarks[idx["left_shoulder"], :3], landmarks[idx["left_hip"], :3]
        )
        arm_ratio_l = shoulder_elbow_l / (shoulder_hip_l + 1e-8)
        ratios.append(arm_ratio_l)

        # Arm-body ratio right
        shoulder_elbow_r = calculate_distance(
            landmarks[idx["right_shoulder"], :3], landmarks[idx["right_elbow"], :3]
        )
        shoulder_hip_r = calculate_distance(
            landmarks[idx["right_shoulder"], :3], landmarks[idx["right_hip"], :3]
        )
        arm_ratio_r = shoulder_elbow_r / (shoulder_hip_r + 1e-8)
        ratios.append(arm_ratio_r)

        # Step length ratio (normalizado por altura de persona)
        stride = calculate_distance(
            landmarks[idx["left_ankle"], :3], landmarks[idx["right_ankle"], :3]
        )
        # Ya está normalizado por altura en _normalize_by_height
        ratios.append(stride)

        # Symmetry index (simetría izq/der)
        left_leg_length = hip_knee_l + knee_ankle_l
        right_leg_length = hip_knee_r + knee_ankle_r
        symmetry = min(left_leg_length, right_leg_length) / (
            max(left_leg_length, right_leg_length) + 1e-8
        )
        ratios.append(symmetry)

        return np.array(ratios)

    # ============= GRUPO 4: DIRECCIONES =============

    def _extract_directions(self, landmarks: np.ndarray) -> np.ndarray:
        """Extrae 6 vectores de dirección normalizados"""
        idx = self.LANDMARK_INDICES

        directions = []

        # Movement direction Z (hacia/desde cámara)
        hip_center = (
            landmarks[idx["left_hip"], :3] + landmarks[idx["right_hip"], :3]
        ) / 2
        # Z positivo = acercándose, negativo = alejándose
        directions.append(hip_center[2])

        # Body orientation (frontal vs espalda)
        # Usar vector hombros vs caderas
        shoulder_center = (
            landmarks[idx["left_shoulder"], :3] + landmarks[idx["right_shoulder"], :3]
        ) / 2
        body_vector = shoulder_center - hip_center
        # Proyección en eje Z
        orientation = body_vector[2]
        directions.append(orientation)

        # Lean forward/backward (inclinación adelante/atrás)
        # Ángulo del torso respecto a vertical
        vertical = np.array([0, -1, 0])
        torso_vector = shoulder_center - hip_center
        lean_fb = np.dot(torso_vector, vertical) / (np.linalg.norm(torso_vector) + 1e-8)
        directions.append(lean_fb)

        # Lean left/right (inclinación lateral)
        # Diferencia de altura entre hombros
        shoulder_tilt = (
            landmarks[idx["left_shoulder"], 1] - landmarks[idx["right_shoulder"], 1]
        )
        directions.append(shoulder_tilt)

        # Hip rotation (rotación de caderas)
        hip_vector = landmarks[idx["right_hip"], :3] - landmarks[idx["left_hip"], :3]
        hip_rotation = np.arctan2(hip_vector[2], hip_vector[0])
        directions.append(hip_rotation)

        # Shoulder rotation (rotación de hombros)
        shoulder_vector = (
            landmarks[idx["right_shoulder"], :3] - landmarks[idx["left_shoulder"], :3]
        )
        shoulder_rotation = np.arctan2(shoulder_vector[2], shoulder_vector[0])
        directions.append(shoulder_rotation)

        return np.array(directions)

    # ============= GRUPO 5: VELOCIDADES =============

    def _extract_velocities(
        self, prev_landmarks: np.ndarray, curr_landmarks: np.ndarray
    ) -> np.ndarray:
        """Extrae 10 velocidades (diferencia entre frames)"""
        idx = self.LANDMARK_INDICES

        velocities = []

        # Velocidad tobillo izq (x, y, z)
        vel_l_ankle = (
            curr_landmarks[idx["left_ankle"], :3]
            - prev_landmarks[idx["left_ankle"], :3]
        )
        velocities.extend(vel_l_ankle)

        # Velocidad tobillo der (x, y, z)
        vel_r_ankle = (
            curr_landmarks[idx["right_ankle"], :3]
            - prev_landmarks[idx["right_ankle"], :3]
        )
        velocities.extend(vel_r_ankle)

        # Velocidad centro de masa (z)
        hip_center_curr = (
            curr_landmarks[idx["left_hip"], :3] + curr_landmarks[idx["right_hip"], :3]
        ) / 2
        hip_center_prev = (
            prev_landmarks[idx["left_hip"], :3] + prev_landmarks[idx["right_hip"], :3]
        ) / 2
        vel_com_z = hip_center_curr[2] - hip_center_prev[2]
        velocities.append(vel_com_z)

        # Velocidad vertical hombros (rebote)
        shoulder_y_curr = (
            curr_landmarks[idx["left_shoulder"], 1]
            + curr_landmarks[idx["right_shoulder"], 1]
        ) / 2
        shoulder_y_prev = (
            prev_landmarks[idx["left_shoulder"], 1]
            + prev_landmarks[idx["right_shoulder"], 1]
        ) / 2
        vel_shoulder_y = shoulder_y_curr - shoulder_y_prev
        velocities.append(vel_shoulder_y)

        # Velocidad angular rodilla izq
        angle_curr_l = self._calc_angle_safe(
            curr_landmarks[idx["left_hip"], :3],
            curr_landmarks[idx["left_knee"], :3],
            curr_landmarks[idx["left_ankle"], :3],
        )
        angle_prev_l = self._calc_angle_safe(
            prev_landmarks[idx["left_hip"], :3],
            prev_landmarks[idx["left_knee"], :3],
            prev_landmarks[idx["left_ankle"], :3],
        )
        ang_vel_l = angle_curr_l - angle_prev_l
        velocities.append(ang_vel_l)

        # Velocidad angular rodilla der
        angle_curr_r = self._calc_angle_safe(
            curr_landmarks[idx["right_hip"], :3],
            curr_landmarks[idx["right_knee"], :3],
            curr_landmarks[idx["right_ankle"], :3],
        )
        angle_prev_r = self._calc_angle_safe(
            prev_landmarks[idx["right_hip"], :3],
            prev_landmarks[idx["right_knee"], :3],
            prev_landmarks[idx["right_ankle"], :3],
        )
        ang_vel_r = angle_curr_r - angle_prev_r
        velocities.append(ang_vel_r)

        return np.array(velocities)

    # ============= GRUPO 6: TEMPORAL =============

    def _extract_temporal(self, window: np.ndarray) -> np.ndarray:
        """
        Extrae 8 features temporales de una ventana

        Args:
            window: Array de shape (window_size, 33, 4)
        """
        idx = self.LANDMARK_INDICES

        temporal = []

        # Cadence (frecuencia de pasos)
        # Detectar picos en altura de tobillos
        left_ankle_y = window[:, idx["left_ankle"], 1]
        peaks_l, _ = find_peaks(left_ankle_y, distance=5)
        cadence = len(peaks_l) / (len(window) / 30)  # pasos/segundo
        temporal.append(cadence)

        # Gait phase left (fase de marcha: 0=contacto, 0.5=swing, 1=contacto)
        # Aproximación: normalizar altura del tobillo
        phase_l = (left_ankle_y[-1] - left_ankle_y.min()) / (
            left_ankle_y.max() - left_ankle_y.min() + 1e-8
        )
        temporal.append(phase_l)

        # Gait phase right
        right_ankle_y = window[:, idx["right_ankle"], 1]
        phase_r = (right_ankle_y[-1] - right_ankle_y.min()) / (
            right_ankle_y.max() - right_ankle_y.min() + 1e-8
        )
        temporal.append(phase_r)

        # Contact left (pie en el suelo)
        contact_l = 1.0 if abs(left_ankle_y[-1] - left_ankle_y.min()) < 0.05 else 0.0
        temporal.append(contact_l)

        # Contact right
        contact_r = 1.0 if abs(right_ankle_y[-1] - right_ankle_y.min()) < 0.05 else 0.0
        temporal.append(contact_r)

        # Double support (ambos pies en suelo)
        double_support = 1.0 if (contact_l and contact_r) else 0.0
        temporal.append(double_support)

        # Acceleration forward (aceleración en z)
        hip_center_z = (
            window[:, idx["left_hip"], 2] + window[:, idx["right_hip"], 2]
        ) / 2
        if len(hip_center_z) >= 3:
            vel_z = np.diff(hip_center_z)
            acc_z = np.diff(vel_z)
            acceleration = acc_z[-1] if len(acc_z) > 0 else 0.0
        else:
            acceleration = 0.0
        temporal.append(acceleration)

        # Jerk (cambio de aceleración)
        if len(hip_center_z) >= 4:
            vel_z = np.diff(hip_center_z)
            acc_z = np.diff(vel_z)
            jerk_z = np.diff(acc_z)
            jerk = jerk_z[-1] if len(jerk_z) > 0 else 0.0
        else:
            jerk = 0.0
        temporal.append(jerk)

        return np.array(temporal)

    # ============= UTILIDADES =============

    def _calc_angle_safe(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calcula ángulo con manejo de errores"""
        try:
            return calculate_angle(p1, p2, p3)
        except:
            return 0.0

    def _smooth_features(
        self, features: np.ndarray, window_size: int = 5
    ) -> np.ndarray:
        """Suaviza features con media móvil"""
        from scipy.ndimage import uniform_filter1d

        if len(features) < window_size:
            return features

        return uniform_filter1d(features, size=window_size, axis=0)
