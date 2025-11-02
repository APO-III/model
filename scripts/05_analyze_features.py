"""
Script para análisis y visualización de features

Usage:
    python scripts/05_analyze_features.py
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.config.config import FEATURES_DIR, CLASS_NAMES, PROJECT_ROOT
from src.features.feature_definitions import ALL_FEATURE_GROUPS, ALL_FEATURE_NAMES
from src.utils.logger import project_logger

logger = project_logger

# Configurar estilo de gráficas
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


def load_all_features():
    """
    Carga todas las features organizadas por clase

    Returns:
        Dict: {class_name: list of feature arrays}
    """
    features_by_class = {class_name: [] for class_name in CLASS_NAMES}

    for class_name in CLASS_NAMES:
        class_dir = FEATURES_DIR / "source-1" / class_name

        if not class_dir.exists():
            continue

        npy_files = sorted(class_dir.glob("*_features.npy"))

        for npy_file in npy_files:
            features = np.load(npy_file)
            features_by_class[class_name].append(features)

    return features_by_class


def plot_feature_distributions(features_by_class, output_dir):
    """
    Grafica distribuciones de features por clase
    """
    logger.info("📊 Generando gráficas de distribuciones...")

    # Concatenar todas las features por clase
    class_features = {}
    for class_name, feature_list in features_by_class.items():
        if len(feature_list) > 0:
            class_features[class_name] = np.vstack(feature_list)

    # Crear figura grande con subplots
    n_groups = len(ALL_FEATURE_GROUPS)
    fig, axes = plt.subplots(n_groups, 1, figsize=(15, 4 * n_groups))

    if n_groups == 1:
        axes = [axes]

    start_idx = 0

    for group_idx, group in enumerate(ALL_FEATURE_GROUPS):
        ax = axes[group_idx]
        end_idx = start_idx + group.count

        # Para cada clase, calcular media de features en este grupo
        for class_name, features in class_features.items():
            group_features = features[:, start_idx:end_idx]
            means = np.mean(group_features, axis=0)
            stds = np.std(group_features, axis=0)

            x = np.arange(len(means))
            ax.errorbar(
                x, means, yerr=stds, label=class_name, marker="o", capsize=5, alpha=0.7
            )

        ax.set_title(
            f"{group.name.upper()} - {group.description}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Feature Index")
        ax.set_ylabel("Value (mean ± std)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        start_idx = end_idx

    plt.tight_layout()
    output_path = output_dir / "feature_distributions_by_group.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✅ Guardado: {output_path}")
    plt.close()


def plot_feature_comparison(features_by_class, output_dir):
    """
    Comparación directa de features entre clases
    """
    logger.info("📊 Generando comparación entre clases...")

    # Concatenar features por clase
    class_features = {}
    for class_name, feature_list in features_by_class.items():
        if len(feature_list) > 0:
            class_features[class_name] = np.vstack(feature_list)

    # Seleccionar features más discriminativas
    # (mayor diferencia entre medias de clases)

    means_per_class = {}
    for class_name, features in class_features.items():
        means_per_class[class_name] = np.mean(features, axis=0)

    # Calcular diferencia entre clases
    class_names_list = list(class_features.keys())
    if len(class_names_list) == 2:
        diff = np.abs(
            means_per_class[class_names_list[0]] - means_per_class[class_names_list[1]]
        )

        # Top 20 features más discriminativas
        top_indices = np.argsort(diff)[-20:][::-1]

        # Graficar
        fig, ax = plt.subplots(figsize=(14, 8))

        x = np.arange(len(top_indices))
        width = 0.35

        for i, class_name in enumerate(class_names_list):
            values = means_per_class[class_name][top_indices]
            ax.bar(x + i * width, values, width, label=class_name, alpha=0.8)

        ax.set_xlabel("Feature Index", fontsize=12)
        ax.set_ylabel("Mean Value", fontsize=12)
        ax.set_title(
            "Top 20 Most Discriminative Features", fontsize=14, fontweight="bold"
        )
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(
            [ALL_FEATURE_NAMES[i] for i in top_indices], rotation=45, ha="right"
        )
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        output_path = output_dir / "top_discriminative_features.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"✅ Guardado: {output_path}")
        plt.close()

        # Guardar lista de features discriminativas
        discriminative_features = {
            "feature_indices": top_indices.tolist(),
            "feature_names": [ALL_FEATURE_NAMES[i] for i in top_indices],
            "differences": diff[top_indices].tolist(),
        }

        json_path = output_dir / "discriminative_features.json"
        with open(json_path, "w") as f:
            json.dump(discriminative_features, f, indent=2)

        logger.info(f"✅ Features discriminativas guardadas: {json_path}")


def plot_correlation_matrix(features_by_class, output_dir):
    """
    Matriz de correlación entre features
    """
    logger.info("📊 Generando matriz de correlación...")

    # Usar todas las features juntas
    all_features = []
    for feature_list in features_by_class.values():
        all_features.extend(feature_list)

    if len(all_features) == 0:
        logger.warning("⚠️ No hay features para analizar")
        return

    all_features = np.vstack(all_features)

    # Calcular correlación
    corr_matrix = np.corrcoef(all_features.T)

    # Graficar
    fig, ax = plt.subplots(figsize=(20, 18))

    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    # Agregar colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Correlation", rotation=270, labelpad=20)

    # Etiquetas
    ax.set_xticks(np.arange(len(ALL_FEATURE_NAMES)))
    ax.set_yticks(np.arange(len(ALL_FEATURE_NAMES)))
    ax.set_xticklabels(ALL_FEATURE_NAMES, rotation=90, ha="right", fontsize=8)
    ax.set_yticklabels(ALL_FEATURE_NAMES, fontsize=8)

    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")

    plt.tight_layout()
    output_path = output_dir / "feature_correlation_matrix.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✅ Guardado: {output_path}")
    plt.close()

    # Identificar features altamente correlacionadas (>0.9)
    high_corr_pairs = []
    for i in range(len(corr_matrix)):
        for j in range(i + 1, len(corr_matrix)):
            if abs(corr_matrix[i, j]) > 0.9:
                high_corr_pairs.append(
                    {
                        "feature_1": ALL_FEATURE_NAMES[i],
                        "feature_2": ALL_FEATURE_NAMES[j],
                        "correlation": float(corr_matrix[i, j]),
                    }
                )

    if len(high_corr_pairs) > 0:
        logger.warning(
            f"⚠️ {len(high_corr_pairs)} pares de features altamente correlacionadas (>0.9)"
        )

        # Guardar en JSON
        json_path = output_dir / "high_correlation_pairs.json"
        with open(json_path, "w") as f:
            json.dump(high_corr_pairs, f, indent=2)
        logger.info(f"✅ Pares correlacionados guardados: {json_path}")


def plot_temporal_patterns(features_by_class, output_dir):
    """
    Visualiza patrones temporales de features clave
    """
    logger.info("📊 Generando patrones temporales...")

    # Features clave para visualizar (índices)
    key_features = [
        2,  # angle_left_knee
        3,  # angle_right_knee
        32,  # movement_direction_z
        38,  # velocity_hip_center_z
    ]

    feature_names_to_plot = [ALL_FEATURE_NAMES[i] for i in key_features]

    fig, axes = plt.subplots(len(key_features), 1, figsize=(15, 12))

    for feat_idx, feature_idx in enumerate(key_features):
        ax = axes[feat_idx]

        for class_name, feature_list in features_by_class.items():
            if len(feature_list) == 0:
                continue

            # Tomar primer video como ejemplo
            example_features = feature_list[0]
            feature_values = example_features[:, feature_idx]

            ax.plot(feature_values, label=class_name, alpha=0.7, linewidth=2)

        ax.set_title(feature_names_to_plot[feat_idx], fontsize=12, fontweight="bold")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "temporal_patterns.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✅ Guardado: {output_path}")
    plt.close()


def plot_velocity_distributions(features_by_class, output_dir):
    """
    Distribuciones de velocidades (features más importantes)
    """
    logger.info("📊 Generando distribuciones de velocidades...")

    # Índices de velocidades: 38-47
    velocity_start = 38
    velocity_end = 48

    class_features = {}
    for class_name, feature_list in features_by_class.items():
        if len(feature_list) > 0:
            class_features[class_name] = np.vstack(feature_list)

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for i, feature_idx in enumerate(range(velocity_start, velocity_end)):
        ax = axes[i]

        for class_name, features in class_features.items():
            velocity_values = features[:, feature_idx]

            # Histograma
            ax.hist(velocity_values, bins=50, alpha=0.6, label=class_name, density=True)

        ax.set_title(ALL_FEATURE_NAMES[feature_idx], fontsize=10)
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Velocity Features Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    output_path = output_dir / "velocity_distributions.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✅ Guardado: {output_path}")
    plt.close()


def main():
    logger.info("=" * 60)
    logger.info("📊 ANÁLISIS Y VISUALIZACIÓN DE FEATURES")
    logger.info("=" * 60)

    # Crear directorio de salida
    output_dir = PROJECT_ROOT / "analysis" / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cargar features
    logger.info("📁 Cargando features...")
    features_by_class = load_all_features()

    # Verificar que hay datos
    total_samples = sum(len(f) for f in features_by_class.values())
    if total_samples == 0:
        logger.error("❌ No se encontraron features")
        return

    logger.info(f"✅ Cargadas features de {total_samples} videos")
    logger.info("")

    # Generar visualizaciones
    plot_feature_distributions(features_by_class, output_dir)
    plot_feature_comparison(features_by_class, output_dir)
    plot_correlation_matrix(features_by_class, output_dir)
    plot_temporal_patterns(features_by_class, output_dir)
    plot_velocity_distributions(features_by_class, output_dir)

    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ ANÁLISIS COMPLETADO")
    logger.info("=" * 60)
    logger.info(f"📂 Gráficas guardadas en: {output_dir}")


if __name__ == "__main__":
    main()
