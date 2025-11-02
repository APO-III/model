"""
Script para extraer landmarks de todos los videos

Usage:
    python scripts/01_extract_landmarks.py --sources source-1 source-2 --classes walk_forward walk_backward
"""

import argparse
from pathlib import Path
import sys

# Agregar src al path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.video_loader import VideoLoader
from src.data.landmark_extractor import LandmarkExtractor
from src.utils.logger import project_logger

logger = project_logger


def main():
    parser = argparse.ArgumentParser(description="Extraer landmarks de videos")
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
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Mostrar visualización durante procesamiento",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("🎬 EXTRACCIÓN DE LANDMARKS CON MEDIAPIPE")
    logger.info("=" * 60)

    # Inicializar loader
    loader = VideoLoader()

    # Cargar videos según sources
    video_list = []

    if "all" in args.sources or "source-1" in args.sources:
        video_list.extend(loader.get_source1_videos(args.classes))

    if "all" in args.sources or "source-2" in args.sources:
        video_list.extend(loader.get_source2_videos(args.classes))

    if len(video_list) == 0:
        logger.error("❌ No se encontraron videos para procesar")
        return

    logger.info(f"📊 Videos a procesar: {len(video_list)}")

    # Inicializar extractor
    extractor = LandmarkExtractor()

    # Procesar videos
    try:
        results = extractor.extract_batch(video_list, save_output=True)

        logger.info("=" * 60)
        logger.info(f"✅ PROCESAMIENTO COMPLETADO")
        logger.info(f"📊 Exitosos: {len(results)}/{len(video_list)}")
        logger.info("=" * 60)

    except KeyboardInterrupt:
        logger.warning("⚠️ Procesamiento interrumpido por usuario")
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
