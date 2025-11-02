"""
Script para aplicar feature selection y generar dataset limpio

Usage:
    python scripts/06_feature_selection.py
"""

import numpy as np
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import FEATURES_DIR, CLASS_NAMES
from src.features.feature_definitions import ALL_FEATURE_NAMES
from src.utils.logger import project_logger

logger = project_logger

# Features a ELIMINAR (índices)
FEATURES_TO_REMOVE = [
    # ANGLES (2 eliminadas)
    6,  # angle_left_hip_frontal - Varianza ~0
    7,  # angle_right_hip_frontal - Varianza ~0
    # RATIOS (2 eliminadas)
    24,  # step_length_ratio - Varianza ~0
    25,  # symmetry_index - No discriminativa
    # VELOCITIES (3 eliminadas)
    38,  # velocity_hip_center_z - Valores ~1e-18 (ruido numérico)
    39,  # velocity_shoulders_y - Demasiado ruido
    42,  # velocity_right_ankle_z - Alta correlación con left
    # TEMPORAL (4 eliminadas)
    46,  # gait_phase_left - Alta correlación con contact_left
    47,  # gait_phase_right - Alta correlación con contact_right
    48,  # acceleration_forward - Varianza ~0
    49,  # jerk_z - Varianza ~0
]


def remove_features(features: np.ndarray, indices_to_remove: list) -> np.ndarray:
    """
    Elimina features específicas del array

    Args:
        features: Array de shape (num_frames, num_features)
        indices_to_remove: Lista de índices a eliminar

    Returns:
        Array con features eliminadas
    """
    mask = np.ones(features.shape[1], dtype=bool)
    mask[indices_to_remove] = False
    return features[:, mask]


def get_selected_feature_names(indices_to_remove: list) -> list:
    """Obtiene nombres de features seleccionadas"""
    selected_names = []
    for i, name in enumerate(ALL_FEATURE_NAMES):
        if i not in indices_to_remove:
            selected_names.append(name)
    return selected_names


def main():
    logger.info("=" * 60)
    logger.info("🔍 FEATURE SELECTION")
    logger.info("=" * 60)
    logger.info(f"📊 Features originales: {len(ALL_FEATURE_NAMES)}")
    logger.info(f"❌ Features a eliminar: {len(FEATURES_TO_REMOVE)}")
    logger.info(
        f"✅ Features finales: {len(ALL_FEATURE_NAMES) - len(FEATURES_TO_REMOVE)}"
    )
    logger.info("")

    # Mostrar features eliminadas
    logger.info("🗑️  Features eliminadas:")
    for idx in FEATURES_TO_REMOVE:
        logger.info(f"  [{idx:2d}] {ALL_FEATURE_NAMES[idx]}")
    logger.info("")

    # Procesar cada clase
    total_processed = 0

    for class_name in CLASS_NAMES:
        class_dir = FEATURES_DIR / "source-1" / class_name

        if not class_dir.exists():
            continue

        npy_files = sorted(class_dir.glob("*_features.npy"))

        logger.info(f"📂 Procesando {class_name}: {len(npy_files)} archivos")

        for npy_file in npy_files:
            # Cargar features originales
            features = np.load(npy_file)

            # Aplicar feature selection
            features_selected = remove_features(features, FEATURES_TO_REMOVE)

            # Sobrescribir archivo
            np.save(npy_file, features_selected)

            # Actualizar metadata JSON
            json_file = npy_file.with_suffix(".json")
            if json_file.exists():
                with open(json_file, "r") as f:
                    metadata = json.load(f)

                metadata["num_features"] = features_selected.shape[1]
                metadata["feature_names"] = get_selected_feature_names(
                    FEATURES_TO_REMOVE
                )
                metadata["removed_features"] = [
                    ALL_FEATURE_NAMES[i] for i in FEATURES_TO_REMOVE
                ]
                metadata["shape"] = list(features_selected.shape)

                with open(json_file, "w") as f:
                    json.dump(metadata, f, indent=2)

            total_processed += 1

    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ FEATURE SELECTION COMPLETADA")
    logger.info("=" * 60)
    logger.info(f"📊 Archivos procesados: {total_processed}")
    logger.info(
        f"📊 Dimensión final: {len(ALL_FEATURE_NAMES) - len(FEATURES_TO_REMOVE)} features"
    )

    # Guardar lista de features seleccionadas
    selected_names = get_selected_feature_names(FEATURES_TO_REMOVE)
    output_path = FEATURES_DIR / "selected_features.json"

    with open(output_path, "w") as f:
        json.dump(
            {
                "num_features": len(selected_names),
                "feature_names": selected_names,
                "removed_indices": FEATURES_TO_REMOVE,
                "removed_names": [ALL_FEATURE_NAMES[i] for i in FEATURES_TO_REMOVE],
            },
            f,
            indent=2,
        )

    logger.info(f"📄 Features seleccionadas guardadas en: {output_path}")


if __name__ == "__main__":
    main()
