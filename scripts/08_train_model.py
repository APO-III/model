"""
Script para entrenar el modelo LSTM

Usage:
    python scripts/08_train_model.py [--model lstm|simple|cnn_lstm] [--epochs 100]
"""

import argparse
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import GOLDEN_DIR, NUM_CLASSES
from src.models.lstm_model import create_lstm_model, create_simple_lstm, create_cnn_lstm
from src.models.trainer import ModelTrainer
from src.utils.logger import project_logger

logger = project_logger


def load_dataset():
    """Carga el dataset preprocesado"""
    logger.info("📁 Cargando dataset...")

    train_data = np.load(GOLDEN_DIR / "train.npz")
    val_data = np.load(GOLDEN_DIR / "val.npz")
    test_data = np.load(GOLDEN_DIR / "test.npz")

    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    logger.info(f"  ✅ Train: {X_train.shape}")
    logger.info(f"  ✅ Val: {X_val.shape}")
    logger.info(f"  ✅ Test: {X_test.shape}")
    logger.info("")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo de clasificación")
    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        choices=["lstm", "simple", "cnn_lstm"],
        help="Tipo de modelo a entrenar",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Número máximo de epochs"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("🚀 ENTRENAMIENTO DEL MODELO")
    logger.info("=" * 60)
    logger.info(f"🎯 Modelo: {args.model}")
    logger.info(f"🎯 Max epochs: {args.epochs}")
    logger.info("")

    # Cargar dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset()

    # Obtener input shape
    input_shape = (X_train.shape[1], X_train.shape[2])  # (window_size, num_features)

    # Crear modelo
    if args.model == "lstm":
        model = create_lstm_model(input_shape, num_classes=NUM_CLASSES, summary=True)
        model_name = "lstm_bidirectional"
    elif args.model == "simple":
        model = create_simple_lstm(input_shape, num_classes=NUM_CLASSES)
        model_name = "lstm_simple"
    else:
        model = create_cnn_lstm(input_shape, num_classes=NUM_CLASSES)
        model_name = "cnn_lstm"

    # Crear trainer
    trainer = ModelTrainer(model, model_name=model_name)

    # Entrenar
    history = trainer.train(X_train, y_train, X_val, y_val, epochs=args.epochs)

    # Guardar historial
    trainer.save_history()

    # Cargar mejor modelo
    trainer.load_best_model()

    # Evaluar en test
    metrics = trainer.evaluate(X_test, y_test)

    # Log metrics
    logger.info("📊 Métricas de evaluación:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value}")
    logger.info("")

    logger.info("=" * 60)
    logger.info("🎉 PROCESO COMPLETADO")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
