"""
Logger personalizado para el proyecto
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(name: str, log_file: Path = None, level=logging.INFO):
    """
    Configura un logger con formato consistente

    Args:
        name: Nombre del logger
        log_file: Path al archivo de log (opcional)
        level: Nivel de logging

    Returns:
        Logger configurado
    """
    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Handler para consola
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Handler para archivo (opcional)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Logger global del proyecto
project_logger = setup_logger(
    "ActivityRecognition",
    log_file=Path(__file__).parent.parent.parent
    / "logs"
    / f"run_{datetime.now():%Y%m%d_%H%M%S}.log",
)
