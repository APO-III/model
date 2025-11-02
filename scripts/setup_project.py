"""
Script para verificar y configurar la estructura del proyecto
"""

from pathlib import Path


def create_init_files():
    """Crea archivos __init__.py necesarios"""

    project_root = Path(__file__).parent.parent

    init_files = [
        project_root / "src" / "__init__.py",
        project_root / "src" / "config" / "__init__.py",
        project_root / "src" / "data" / "__init__.py",
        project_root / "src" / "utils" / "__init__.py",
        project_root / "src" / "features" / "__init__.py",
        project_root / "src" / "models" / "__init__.py",
        project_root / "src" / "evaluation" / "__init__.py",
        project_root / "src" / "inference" / "__init__.py",
    ]

    for init_file in init_files:
        init_file.parent.mkdir(parents=True, exist_ok=True)
        if not init_file.exists():
            init_file.write_text('"""Package init file"""\n')
            print(f"✅ Creado: {init_file}")
        else:
            print(f"⏭️  Ya existe: {init_file}")

    print("\n✅ Estructura de paquetes verificada")


if __name__ == "__main__":
    create_init_files()
