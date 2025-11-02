"""
Script para generar features desde landmarks extraídos

Usage:
    python scripts/03_generate_features.py --sources source-1 --classes walk_forward walk_backward
"""

import argparse
import numpy as np
from pathlib import Path
import sys
import json
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import LANDMARKS_DIR, FEATURES_DIR, CLASS_NAMES
from src.features.feature_engineering import FeatureExtractor
from src.features.feature_definitions import ALL_FEATURE_NAMES, TOTAL_FEATURES
from src.data.base import FeatureSequence, VideoMetadata
from src.utils.logger import project_logger

logger = project_logger


def load_landmark_files(sources: list, classes: list):
    """
    Carga todos los archivos de landmarks disponibles

    Returns:
        Lista de tuplas (landmark_path, metadata_path)
    """
    landmark_files = []

    for source in sources:
        for class_name in classes:
            # Directorio según source
            if source == "source-1":
                landmark_dir = LANDMARKS_DIR / source / class_name
            else:
                landmark_dir = LANDMARKS_DIR / source

            if not landmark_dir.exists():
                logger.warning(f"⚠️ Directorio no encontrado: {landmark_dir}")
                continue

            # Buscar archivos .npy
            npy_files = sorted(landmark_dir.glob("*.npy"))

            for npy_file in npy_files:
                json_file = npy_file.with_suffix(".json")

                if json_file.exists():
                    landmark_files.append((npy_file, json_file))
                else:
                    logger.warning(f"⚠️ Metadata no encontrada para: {npy_file.name}")

    return landmark_files


def process_landmark_file(
    landmark_path: Path, metadata_path: Path, extractor: FeatureExtractor
) -> FeatureSequence:
    """
    Procesa un archivo de landmarks y extrae features

    Returns:
        FeatureSequence con features extraídas
    """
    # Cargar landmarks
    landmarks = np.load(landmark_path)

    # Cargar metadata
    with open(metadata_path, "r") as f:
        metadata_dict = json.load(f)

    # Reconstruir VideoMetadata
    video_metadata = VideoMetadata(
        video_path=Path(metadata_dict["video_path"]),
        activity_label=metadata_dict["activity_label"],
        activity_id=metadata_dict["activity_id"],
        source=metadata_dict["source"],
        person_id=metadata_dict["person_id"],
        is_multi_activity=metadata_dict.get("is_multi_activity", False),
        start_frame=metadata_dict.get("start_frame"),
        end_frame=metadata_dict.get("end_frame"),
    )

    # Extraer features
    features = extractor.extract_features(landmarks)

    # Crear FeatureSequence
    feature_seq = FeatureSequence(
        features=features, metadata=video_metadata, feature_names=ALL_FEATURE_NAMES
    )

    return feature_seq


def save_features(feature_seq: FeatureSequence, output_dir: Path):
    """
    Guarda features en disco

    Estructura:
    features/
      ├── source-1/
      │   ├── walk_forward/
      │   │   ├── walk_forward1_features.npy
      │   │   └── walk_forward1_features.json
    """
    # Crear directorio de salida
    if feature_seq.metadata.is_multi_activity:
        filename = (
            f"{feature_seq.metadata.person_id}_"
            f"{feature_seq.metadata.activity_label}_"
            f"{feature_seq.metadata.start_frame}-"
            f"{feature_seq.metadata.end_frame}_features.npy"
        )
        save_dir = output_dir / feature_seq.metadata.source
    else:
        filename = feature_seq.metadata.video_path.stem + "_features.npy"
        save_dir = (
            output_dir
            / feature_seq.metadata.source
            / feature_seq.metadata.activity_label
        )

    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename

    # Guardar features
    np.save(save_path, feature_seq.features)

    # Guardar metadata
    metadata_path = save_path.with_suffix(".json")
    with open(metadata_path, "w") as f:
        json.dump(
            {
                "video_path": str(feature_seq.metadata.video_path),
                "activity_label": feature_seq.metadata.activity_label,
                "activity_id": feature_seq.metadata.activity_id,
                "source": feature_seq.metadata.source,
                "person_id": feature_seq.metadata.person_id,
                "num_frames": len(feature_seq.features),
                "num_features": feature_seq.features.shape[1],
                "feature_names": feature_seq.feature_names,
                "shape": list(feature_seq.features.shape),
            },
            f,
            indent=2,
        )

    logger.debug(f"💾 Guardado: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generar features desde landmarks")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["source-1"],
        choices=["source-1", "source-2", "all"],
        help="Sources a procesar",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["walk_forward", "walk_backward"],
        help="Clases a procesar",
    )

    args = parser.parse_args()

    # Resolver 'all' sources
    if "all" in args.sources:
        sources = ["source-1", "source-2"]
    else:
        sources = args.sources

    logger.info("=" * 60)
    logger.info("🧮 GENERACIÓN DE FEATURES")
    logger.info("=" * 60)
    logger.info(f"📊 Total de features por frame: {TOTAL_FEATURES}")
    logger.info(f"📂 Sources: {sources}")
    logger.info(f"🏷️  Clases: {args.classes}")
    logger.info("")

    # Cargar archivos de landmarks
    landmark_files = load_landmark_files(sources, args.classes)

    if len(landmark_files) == 0:
        logger.error("❌ No se encontraron archivos de landmarks")
        return

    logger.info(f"📁 Archivos de landmarks encontrados: {len(landmark_files)}")
    logger.info("")

    # Inicializar extractor
    extractor = FeatureExtractor()

    # Procesar cada archivo
    success_count = 0
    failed_count = 0

    for landmark_path, metadata_path in tqdm(landmark_files, desc="Generando features"):
        try:
            # Extraer features
            feature_seq = process_landmark_file(landmark_path, metadata_path, extractor)

            # Validar features
            if np.isnan(feature_seq.features).any():
                logger.warning(f"⚠️ Features con NaN detectadas: {landmark_path.name}")
                # Reemplazar NaN con 0
                feature_seq.features = np.nan_to_num(feature_seq.features, nan=0.0)

            # Guardar
            save_features(feature_seq, FEATURES_DIR)

            success_count += 1

        except Exception as e:
            logger.error(f"❌ Error procesando {landmark_path.name}: {e}")
            failed_count += 1
            continue

    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ GENERACIÓN COMPLETADA")
    logger.info("=" * 60)
    logger.info(f"✅ Exitosos: {success_count}")
    logger.info(f"❌ Fallidos: {failed_count}")
    logger.info(f"📊 Total: {success_count + failed_count}")
    logger.info("")


if __name__ == "__main__":
    main()
