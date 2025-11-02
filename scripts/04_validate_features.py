"""
Script para validar features generadas

Usage:
    python scripts/04_validate_features.py
"""

import numpy as np
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import FEATURES_DIR, CLASS_NAMES
from src.features.feature_definitions import ALL_FEATURE_GROUPS, TOTAL_FEATURES
from src.utils.logger import project_logger

logger = project_logger


def validate_features():
    """Valida las features generadas"""

    logger.info("=" * 60)
    logger.info("🔍 VALIDACIÓN DE FEATURES")
    logger.info("=" * 60)
    logger.info(f"📊 Features esperadas por frame: {TOTAL_FEATURES}")
    logger.info("")

    stats = {}
    all_features_list = []

    for class_name in CLASS_NAMES:
        class_dir = FEATURES_DIR / "source-1" / class_name

        if not class_dir.exists():
            logger.warning(f"⚠️ No encontrado: {class_dir}")
            continue

        npy_files = list(class_dir.glob("*_features.npy"))

        if len(npy_files) == 0:
            logger.warning(f"⚠️ Sin archivos de features en {class_name}")
            continue

        # Analizar cada archivo
        lengths = []
        feature_shapes = []

        for npy_file in npy_files:
            features = np.load(npy_file)
            lengths.append(len(features))
            feature_shapes.append(features.shape[1])

            # Acumular features para análisis estadístico
            all_features_list.append(features)

            # Verificar NaN o Inf
            if np.isnan(features).any():
                logger.warning(f"⚠️ NaN detectados en: {npy_file.name}")
            if np.isinf(features).any():
                logger.warning(f"⚠️ Inf detectados en: {npy_file.name}")

        # Verificar consistencia de shapes
        if len(set(feature_shapes)) > 1:
            logger.error(
                f"❌ Shapes inconsistentes en {class_name}: {set(feature_shapes)}"
            )
        else:
            expected_shape = feature_shapes[0]
            if expected_shape != TOTAL_FEATURES:
                logger.error(
                    f"❌ Shape incorrecta en {class_name}: {expected_shape} (esperado: {TOTAL_FEATURES})"
                )

        stats[class_name] = {
            "count": len(npy_files),
            "avg_length": np.mean(lengths),
            "min_length": np.min(lengths),
            "max_length": np.max(lengths),
            "feature_dim": feature_shapes[0] if feature_shapes else 0,
        }

        logger.info(f"📊 {class_name}:")
        logger.info(f"  - Archivos: {stats[class_name]['count']}")
        logger.info(f"  - Frames promedio: {stats[class_name]['avg_length']:.1f}")
        logger.info(
            f"  - Rango: [{stats[class_name]['min_length']}, {stats[class_name]['max_length']}]"
        )
        logger.info(f"  - Dimensión features: {stats[class_name]['feature_dim']}")
        logger.info("")

    # Análisis estadístico de features
    if len(all_features_list) > 0:
        analyze_feature_statistics(all_features_list)


def analyze_feature_statistics(features_list):
    """Analiza estadísticas de las features generadas"""

    logger.info("=" * 60)
    logger.info("📈 ESTADÍSTICAS DE FEATURES")
    logger.info("=" * 60)

    # Concatenar todas las features
    all_features = np.vstack(features_list)

    logger.info(f"📊 Total de frames analizados: {len(all_features)}")
    logger.info(f"📊 Shape total: {all_features.shape}")
    logger.info("")

    # Estadísticas por feature
    means = np.mean(all_features, axis=0)
    stds = np.std(all_features, axis=0)
    mins = np.min(all_features, axis=0)
    maxs = np.max(all_features, axis=0)

    # Identificar features problemáticas
    zero_variance_idx = np.where(stds < 1e-6)[0]
    if len(zero_variance_idx) > 0:
        logger.warning(f"⚠️ Features con varianza ~0: {len(zero_variance_idx)}")
        logger.warning(f"   Índices: {zero_variance_idx.tolist()}")

    # Features con valores extremos
    extreme_idx = np.where(np.abs(means) > 100)[0]
    if len(extreme_idx) > 0:
        logger.warning(f"⚠️ Features con media extrema (>100): {len(extreme_idx)}")
        logger.warning(f"   Índices: {extreme_idx.tolist()}")

    # Mostrar estadísticas por grupo
    logger.info("\n📊 Estadísticas por grupo de features:")

    start_idx = 0
    for group in ALL_FEATURE_GROUPS:
        end_idx = start_idx + group.count

        group_means = means[start_idx:end_idx]
        group_stds = stds[start_idx:end_idx]

        logger.info(f"\n{group.name.upper()} ({group.count} features):")
        logger.info(f"  - Media promedio: {np.mean(group_means):.4f}")
        logger.info(f"  - Std promedio: {np.mean(group_stds):.4f}")
        logger.info(
            f"  - Rango: [{np.min(mins[start_idx:end_idx]):.4f}, "
            f"{np.max(maxs[start_idx:end_idx]):.4f}]"
        )

        start_idx = end_idx

    # Guardar estadísticas
    stats_path = FEATURES_DIR / "feature_statistics.npz"
    np.savez(
        stats_path,
        means=means,
        stds=stds,
        mins=mins,
        maxs=maxs,
        feature_names=ALL_FEATURE_GROUPS,
    )

    logger.info(f"\n💾 Estadísticas guardadas en: {stats_path}")


if __name__ == "__main__":
    validate_features()
