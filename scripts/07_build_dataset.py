"""
Script para construir el golden dataset completo

Usage:
    python scripts/07_build_dataset.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset_builder import DatasetBuilder
from src.utils.logger import project_logger

logger = project_logger


def main():
    logger.info("=" * 60)
    logger.info("🏗️  CONSTRUCCIÓN DEL GOLDEN DATASET")
    logger.info("=" * 60)

    # Inicializar builder
    builder = DatasetBuilder()

    # 1. Construir dataset con ventanas y augmentation
    X, y, video_ids = builder.build_dataset(apply_augmentation=True)

    # 2. Split estratificado
    X_train, X_val, X_test, y_train, y_val, y_test = builder.split_dataset(
        X, y, video_ids
    )

    # 3. Normalizar (fit solo en train)
    X_train_norm, X_val_norm, X_test_norm, scaler = builder.normalize_dataset(
        X_train, X_val, X_test
    )

    # 4. Guardar dataset
    builder.save_dataset(
        X_train_norm, X_val_norm, X_test_norm, y_train, y_val, y_test, scaler
    )

    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ DATASET LISTO PARA ENTRENAMIENTO")
    logger.info("=" * 60)
    logger.info(
        f"📂 Archivos guardados en: {Path(__file__).parent.parent / 'data' / 'processed' / 'golden'}"
    )


if __name__ == "__main__":
    main()
