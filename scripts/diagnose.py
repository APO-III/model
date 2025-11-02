"""
Script de diagnóstico para verificar imports
"""

import sys
from pathlib import Path

# Agregar src al path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

print("=" * 60)
print("🔍 DIAGNÓSTICO DE IMPORTS")
print("=" * 60)
print(f"Project root: {project_root}")
print(f"Python path: {sys.path[:3]}")
print()

# Test 1: Config
try:
    from src.config import config

    print("✅ Config importado correctamente")
    print(f"   - CLASSES: {config.CLASSES}")
except Exception as e:
    print(f"❌ Error importando config: {e}")

# Test 2: Base
try:
    from src.data.base import VideoMetadata, LandmarkSequence

    print("✅ Base classes importadas correctamente")
except Exception as e:
    print(f"❌ Error importando base: {e}")

# Test 3: VideoLoader
try:
    from src.data.video_loader import VideoLoader

    print("✅ VideoLoader importado correctamente")
except Exception as e:
    print(f"❌ Error importando VideoLoader: {e}")

# Test 4: LandmarkExtractor
try:
    from src.data.landmark_extractor import LandmarkExtractor

    print("✅ LandmarkExtractor importado correctamente")

    # Intentar instanciar
    extractor = LandmarkExtractor()
    print("   - Instanciación exitosa")
    extractor.close()

except Exception as e:
    print(f"❌ Error importando LandmarkExtractor: {e}")
    import traceback

    traceback.print_exc()

print()
print("=" * 60)
print("🔍 FIN DEL DIAGNÓSTICO")
print("=" * 60)
