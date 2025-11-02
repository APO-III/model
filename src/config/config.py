"""
Configuración global del proyecto
Todos los hyperparámetros y constantes en un solo lugar
"""

import os
from pathlib import Path

# ============= PATHS =============
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = MODELS_DIR / "logs"

# Sources
SOURCE_1_RAW = DATA_DIR / "source-1" / "raw"
SOURCE_1_PROCESSED = DATA_DIR / "source-1" / "processed"
SOURCE_2_RAW = DATA_DIR / "source-2"

# Processed data
LANDMARKS_DIR = DATA_DIR / "processed" / "landmarks"
FEATURES_DIR = DATA_DIR / "processed" / "features"
GOLDEN_DIR = DATA_DIR / "processed" / "golden"

# Crear directorios si no existen
for dir_path in [LANDMARKS_DIR, FEATURES_DIR, GOLDEN_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============= CLASES =============
# Solo 2 clases para tu MVP
CLASSES = {"walk_forward": 0, "walk_backward": 1}

NUM_CLASSES = len(CLASSES)
CLASS_NAMES = list(CLASSES.keys())

# ============= MEDIAPIPE =============
# Landmarks de interés (índices de MediaPipe Pose)
LANDMARKS_OF_INTEREST = {
    # Parte superior
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    # Parte inferior (CRÍTICO para caminar)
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

# Confianza mínima de detección
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# ============= VIDEO =============
TARGET_FPS = 30  # Resamplear todos los videos a 30 fps
TARGET_WIDTH = 640
TARGET_HEIGHT = 480

# ============= FEATURES =============
# Ventana temporal (número de frames para una secuencia)
WINDOW_SIZE = 30  # ~1 segundo a 30 fps
STRIDE = 15  # Overlap del 50%

# Número de features por frame (definiremos esto en Fase 3)
NUM_FEATURES_PER_FRAME = 50  # Placeholder, lo calcularemos

# ============= MODELO =============
# Arquitectura LSTM
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
DENSE_UNITS = 64
DROPOUT_RATE = 0.3

# Entrenamiento
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
PATIENCE = 15  # Early stopping

# ============= DATA SPLIT =============
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Semilla para reproducibilidad
RANDOM_SEED = 42

# ============= AUGMENTATION =============
# Data augmentation flags
USE_HORIZONTAL_FLIP = True
USE_SPEED_AUGMENTATION = True
SPEED_FACTORS = [0.8, 1.0, 1.2]  # 80%, 100%, 120% velocidad

# ============= INFERENCE =============
# Para inferencia en tiempo real
INFERENCE_BUFFER_SIZE = WINDOW_SIZE
CONFIDENCE_THRESHOLD = 0.7  # Umbral de confianza para predicción

# ============= LOGGING =============
VERBOSE = True
LOG_INTERVAL = 10  # Log cada 10 batches

print(f"✅ Configuración cargada desde: {__file__}")
print(f"📂 Directorio del proyecto: {PROJECT_ROOT}")
print(f"🎯 Clases: {CLASS_NAMES}")
print(f"🎬 Ventana temporal: {WINDOW_SIZE} frames")
