"""
Definición de features a extraer de los landmarks
"""

from typing import List, Dict
from dataclasses import dataclass


@dataclass
class FeatureGroup:
    """Grupo de features relacionadas"""

    name: str
    feature_names: List[str]
    description: str
    count: int


# ============= DEFINICIÓN DE FEATURES =============

# Grupo 1: Ángulos Articulares (12 features)
ANGLE_FEATURES = FeatureGroup(
    name="angles",
    feature_names=[
        # Piernas (8 features)
        "angle_left_hip",  # Ángulo cadera izq: muslo-tronco
        "angle_right_hip",  # Ángulo cadera der
        "angle_left_knee",  # Ángulo rodilla izq: muslo-pantorrilla
        "angle_right_knee",  # Ángulo rodilla der
        "angle_left_ankle",  # Ángulo tobillo izq
        "angle_right_ankle",  # Ángulo tobillo der
        "angle_left_hip_frontal",  # Ángulo cadera en plano frontal (abducción)
        "angle_right_hip_frontal",
        # Brazos (4 features)
        "angle_left_shoulder",  # Ángulo hombro izq
        "angle_right_shoulder",  # Ángulo hombro der
        "angle_left_elbow",  # Ángulo codo izq
        "angle_right_elbow",  # Ángulo codo der
    ],
    description="Ángulos de articulaciones principales",
    count=12,
)

# Grupo 2: Distancias Normalizadas (8 features)
DISTANCE_FEATURES = FeatureGroup(
    name="distances",
    feature_names=[
        "stride_length",  # Distancia entre tobillos (longitud de zancada)
        "step_width",  # Ancho de paso (separación lateral)
        "arm_swing_left",  # Amplitud de balanceo brazo izq
        "arm_swing_right",  # Amplitud de balanceo brazo der
        "shoulder_hip_dist",  # Distancia hombros-caderas (postura)
        "knee_ankle_dist_left",  # Distancia rodilla-tobillo izq
        "knee_ankle_dist_right",  # Distancia rodilla-tobillo der
        "feet_ground_clearance",  # Altura promedio de pies respecto al suelo
    ],
    description="Distancias normalizadas por altura",
    count=8,
)

# Grupo 3: Ratios y Proporciones (6 features)
RATIO_FEATURES = FeatureGroup(
    name="ratios",
    feature_names=[
        "leg_extension_ratio_left",  # Extensión de pierna izq (rodilla/cadera)
        "leg_extension_ratio_right",  # Extensión de pierna der
        "arm_body_ratio_left",  # Ratio brazo/tronco izq
        "arm_body_ratio_right",  # Ratio brazo/tronco der
        "step_length_ratio",  # Ratio longitud/altura
        "symmetry_index",  # Índice de simetría izq/der
    ],
    description="Ratios independientes de tamaño corporal",
    count=6,
)

# Grupo 4: Vectores de Dirección (6 features)
DIRECTION_FEATURES = FeatureGroup(
    name="directions",
    feature_names=[
        "movement_direction_z",  # Dirección de movimiento (hacia/desde cámara)
        "body_orientation",  # Orientación del cuerpo (frontal/espalda)
        "lean_forward_backward",  # Inclinación adelante/atrás
        "lean_left_right",  # Inclinación lateral
        "hip_rotation",  # Rotación de caderas
        "shoulder_rotation",  # Rotación de hombros
    ],
    description="Vectores normalizados de dirección",
    count=6,
)

# Grupo 5: Velocidades (10 features)
VELOCITY_FEATURES = FeatureGroup(
    name="velocities",
    feature_names=[
        "velocity_left_ankle_x",  # Velocidad horizontal tobillo izq
        "velocity_left_ankle_y",  # Velocidad vertical tobillo izq
        "velocity_left_ankle_z",  # Velocidad depth tobillo izq
        "velocity_right_ankle_x",  # Velocidad horizontal tobillo der
        "velocity_right_ankle_y",  # Velocidad vertical tobillo der
        "velocity_right_ankle_z",  # Velocidad depth tobillo der
        "velocity_hip_center_z",  # Velocidad del centro de masa (z)
        "velocity_shoulders_y",  # Velocidad vertical hombros (rebote)
        "angular_velocity_left_knee",  # Velocidad angular rodilla izq
        "angular_velocity_right_knee",  # Velocidad angular rodilla der
    ],
    description="Velocidades lineales y angulares",
    count=10,
)

# Grupo 6: Features Temporales (8 features)
TEMPORAL_FEATURES = FeatureGroup(
    name="temporal",
    feature_names=[
        "cadence",  # Cadencia de pasos (freq)
        "gait_phase_left",  # Fase de marcha pierna izq (0-1)
        "gait_phase_right",  # Fase de marcha pierna der (0-1)
        "contact_left",  # Contacto con suelo pierna izq (binario)
        "contact_right",  # Contacto con suelo pierna der (binario)
        "double_support",  # Ambos pies en suelo (binario)
        "acceleration_forward",  # Aceleración hacia adelante
        "jerk_z",  # Jerk (cambio de aceleración) en z
    ],
    description="Características temporales del movimiento",
    count=8,
)

# ============= CONFIGURACIÓN TOTAL =============

ALL_FEATURE_GROUPS = [
    ANGLE_FEATURES,
    DISTANCE_FEATURES,
    RATIO_FEATURES,
    DIRECTION_FEATURES,
    VELOCITY_FEATURES,
    TEMPORAL_FEATURES,
]

# Total de features
TOTAL_FEATURES = sum(group.count for group in ALL_FEATURE_GROUPS)

# Lista plana de todos los nombres
ALL_FEATURE_NAMES = []
for group in ALL_FEATURE_GROUPS:
    ALL_FEATURE_NAMES.extend(group.feature_names)

# Validación
assert len(ALL_FEATURE_NAMES) == TOTAL_FEATURES, "Error en conteo de features"

print(f"✅ Definidas {TOTAL_FEATURES} features en {len(ALL_FEATURE_GROUPS)} grupos")
