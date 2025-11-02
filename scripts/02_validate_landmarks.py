"""
Script para validar landmarks extraídos

Usage:
    python scripts/02_validate_landmarks.py
"""

import numpy as np
from pathlib import Path
import sys
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import LANDMARKS_DIR, CLASS_NAMES
from src.utils.logger import project_logger

logger = project_logger


def validate_landmarks():
    """Valida la extracción de landmarks"""

    logger.info("=" * 60)
    logger.info("🔍 VALIDACIÓN DE LANDMARKS")
    logger.info("=" * 60)

    stats = {}

    for class_name in CLASS_NAMES:
        class_dir = LANDMARKS_DIR / "source-1" / class_name

        if not class_dir.exists():
            logger.warning(f"⚠️ No encontrado: {class_dir}")
            continue

        npy_files = list(class_dir.glob("*.npy"))

        if len(npy_files) == 0:
            logger.warning(f"⚠️ Sin archivos .npy en {class_name}")
            continue

        # Analizar cada archivo
        lengths = []
        visibilities = []

        for npy_file in npy_files:
            landmarks = np.load(npy_file)
            lengths.append(len(landmarks))

            # Visibility promedio
            vis = landmarks[:, :, 3].mean()
            visibilities.append(vis)

        stats[class_name] = {
            "count": len(npy_files),
            "avg_length": np.mean(lengths),
            "min_length": np.min(lengths),
            "max_length": np.max(lengths),
            "avg_visibility": np.mean(visibilities),
        }

        logger.info(f"\n📊 {class_name}:")
        logger.info(f"  - Archivos: {stats[class_name]['count']}")
        logger.info(f"  - Frames promedio: {stats[class_name]['avg_length']:.1f}")
        logger.info(
            f"  - Rango: [{stats[class_name]['min_length']}, {stats[class_name]['max_length']}]"
        )
        logger.info(
            f"  - Visibility promedio: {stats[class_name]['avg_visibility']:.3f}"
        )

    # Visualizar un ejemplo
    visualize_sample_landmarks(CLASS_NAMES[0])


def visualize_sample_landmarks(class_name: str):
    """Visualiza un ejemplo de landmarks"""

    class_dir = LANDMARKS_DIR / "source-1" / class_name
    npy_files = list(class_dir.glob("*.npy"))

    if len(npy_files) == 0:
        return

    # Cargar primer archivo
    landmarks = np.load(npy_files[0])

    # Plot de landmarks en el primer frame
    frame_0 = landmarks[0]  # Shape: (33, 4)

    plt.figure(figsize=(10, 10))
    plt.scatter(frame_0[:, 0], -frame_0[:, 1], c=frame_0[:, 3], cmap="viridis", s=100)
    plt.colorbar(label="Visibility")
    plt.title(f"Landmarks - Frame 0 - {class_name}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(f"landmarks_sample_{class_name}.png")
    logger.info(f"📊 Visualización guardada: landmarks_sample_{class_name}.png")


if __name__ == "__main__":
    validate_landmarks()
