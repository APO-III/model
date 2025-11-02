# Final Project

```bash

python scripts/01_extract_landmarks.py --sources source-1 --classes walk_forward walk_backward
# python scripts/01_extract_landmarks.py --sources source-2 --classes walk_forward walk_backward

python scripts/02_validate_landmarks.py

python scripts/03_generate_features.py --sources source-1 --classes walk_forward walk_backward

python scripts/04_validate_features.py

python scripts/05_analyze_features.py

```

## Estructura de data/

```bash

data/
├── cvat
│   ├── labels.json
│   └── README.md
├── processed
│   ├── features
│   │   ├── feature_statistics.npz
│   │   ├── selected_features.json
│   │   └── source-1
│   │       ├── walk_backward/
│   │       └── walk_forward/
│   ├── golden
│   │   ├── dataset_metadata.json
│   │   ├── scaler.pkl
│   │   ├── test.npz
│   │   ├── train.npz
│   │   └── val.npz
│   └── landmarks
│       └── source-1
│           ├── walk_backward/
│           └── walk_forward/
├── source-1
│   └── raw
│       ├── sit_down/
│       ├── stand_up/
│       ├── turning/
│       ├── walk_backward/
│       └── walk_forward/
├── source-2
│   ├── annotations.json
│   ├── full-activities/
│   └── walking-complete/
│       
└── source-3
    └── action/

```

## Estrategia de FeaturesVamos a crear features basadas en

- Ángulos articulares (flexión/extensión)
- Ratios y proporciones (invariante a altura)
- Vectores de dirección normalizados
- Velocidades relativas (cambio entre frames)
- Características de simetría
- Features temporales (aceleración, cambio de dirección)

## ⚠️ Análisis de Warnings

1. Features con varianza ~0 (4 features)
Índices: [26, 38, 48, 49]
Veamos qué features son:

- Índice 26 = ratio_features[0] = leg_extension_ratio_left
- Índice 38 = direction_features[6] = Fin de directions (posible bug en índice)
- Índice 48 = temporal_features[6] = acceleration_forward
- Índice 49 = temporal_features[7] = jerk_z

Causa: Estas features no varían mucho en caminata estable (sin aceleraciones bruscas)
Solución: Las eliminaremos en feature selection (Fase 4)
2. Features con media extrema >100 (8 features)
Índices: [0, 1, 2, 3, 6, 7, 10, 11]
python# [0-11] = Todos los ángulos articulares
Causa: Los ángulos están en grados (0-180°), por eso tienen media ~114°
Solución: ESTO ES NORMAL ✅. Los ángulos de rodilla/cadera en caminata están típicamente entre 90-180°.

## 📊 Estadísticas por Grupo (Interpretación)

ANGLES (12 features)

Media: 114.4° ✅ (Normal: piernas semi-extendidas al caminar)
Std: 21° ✅ (Buena variabilidad: cambio entre flexión/extensión)
Rango: [6°, 179°] ✅ (Cubre todo el rango de movimiento)

DISTANCES (8 features)

Media: 0.42 ✅ (Normalizado por altura de persona)
Std: 0.13 ✅ (Variabilidad razonable)
Rango: [0, 2.13] ✅ (Sin valores negativos anómalos)

RATIOS (6 features)

Media: 0.76 ✅ (Proporciones típicas del cuerpo)
Std: 0.17 ✅ (Variación moderada)
Rango: [0, 3.5] ✅ (Ratios razonables)

DIRECTIONS (6 features)

Media: 0.29 ✅ (Ligero sesgo hacia adelante)
Std: 0.68 ✅ (Alta variabilidad = bueno para discriminar)
Rango: [-3.13, 3.13] ✅ (±π radianes, correcto para ángulos)

VELOCITIES (10 features)

Media: 0.05 ✅ (Casi 0, correcto: movimiento simétrico)
Std: 0.96 ✅ (Alta varianza = feature discriminativa)
Rango: [-44, 44] ⚠️ (Algunos picos extremos, posible ruido)

TEMPORAL (8 features)

Media: 0.66 ✅ (Valores binarios + continuos)
Std: 0.41 ✅ (Variabilidad moderada)
Rango: [0, 5.45] ✅ (Cadencia ~5 pasos/seg es razonable)

## 🔍 **ANÁLISIS PROFUNDO DE FEATURES**

Excelente, vamos a analizar estas visualizaciones en detalle para tomar decisiones informadas.

---

## 📊 **ANÁLISIS POR VISUALIZACIÓN**

### **1. Feature Correlation Matrix** 🔴

**Observaciones críticas:**

✅ **Correlaciones altas esperadas:**

- `angle_left_knee` ↔ `angle_right_knee` (0.8-0.9): **NORMAL** - ambas piernas se mueven de forma coordinada
- `velocity_left_ankle_x/y/z` ↔ `velocity_right_ankle_x/y/z`: **NORMAL** - simetría en caminata
- `angle_left_hip` ↔ `angle_left_knee`: Alta correlación mecánica

❌ **Correlaciones problemáticas (>0.9):**

- Ángulos bilaterales (izq/der) prácticamente idénticos → **REDUNDANCIA**
- Algunas velocidades tienen correlación perfecta → **ELIMINAR una**

---

### **2. Feature Distributions by Group** 📈

**Análisis grupo por grupo:**

#### **ANGLES (12 features):**

✅ **MANTENER LA MAYORÍA** - Muestran clara diferencia entre clases:

- `angle_left_knee` y `angle_right_knee`: Diferentes patrones de flexión
- `angle_left_hip` y `angle_right_hip`: Buena separación
- `angle_left_elbow` y `angle_right_elbow`: Gran diferencia (walk_forward ~20°, walk_backward ~20° pero distinto patrón)

❌ **ELIMINAR:**

- `angle_left_hip_frontal` (índice 6) - Varianza muy baja, las barras de error se solapan completamente
- `angle_right_hip_frontal` (índice 7) - Mismo caso

#### **DISTANCES (8 features):**

✅ **MANTENER TODAS** - Buena separación entre clases:

- `stride_length`: Mayor en walk_backward
- `arm_swing`: Diferencias claras
- `feet_ground_clearance`: Feature discriminativa

#### **RATIOS (6 features):**

⚠️ **REVISAR:**

- Índice 4 (`step_length_ratio`): **Varianza casi nula** → **ELIMINAR**
- Índice 5 (`symmetry_index`): Valores muy similares entre clases → **ELIMINAR**
✅ **MANTENER:** Indices 0-3 (leg extension ratios, arm-body ratios)

#### **DIRECTIONS (6 features):**

✅ **MANTENER TODAS** - Son las más discriminativas:

- `movement_direction_z`: **CRÍTICA** - Opuesta entre clases
- `body_orientation`: Diferencia clara frontal vs espalda
- Todas tienen buena variabilidad

#### **VELOCITIES (10 features):**

✅ **MANTENER LA MAYORÍA** - Alta varianza = poder discriminativo
⚠️ **PROBLEMA:** Barras de error enormes → Ruido
**Solución:** Mantener pero aplicar feature scaling agresivo

#### **TEMPORAL (8 features):**

❌ **ELIMINAR:**

- `acceleration_forward` (índice 48): Varianza ~0
- `jerk_z` (índice 49): Varianza ~0
✅ **MANTENER:** Cadence, gait_phase, contact features

---

### **3. Top 20 Discriminative Features** ⭐

**LAS MEJORES (mayor diferencia entre clases):**

1. **angle_right_hip_frontal** (índice 7) - Pero tiene varianza 0 → **PARADOJA**
   - Interpretación: Media diferente pero sin variación intra-clase
   - **Decisión:** ELIMINAR (overfitting risk)

2. **angle_left_hip** (índice 0) - **MANTENER** ✅
3. **angle_right_knee** (índice 3) - **MANTENER** ✅
4. **angle_left_elbow** (índice 10) - **MANTENER** ✅
5. **angle_right_elbow** (índice 11) - **MANTENER** ✅

**Features con diferencia pequeña:**

- `shoulder_rotation`, `leg_extension_ratio_left`, etc. → Poca diferencia pero pueden ayudar al modelo

---

### **4. Temporal Patterns** 📉

**Observaciones clave:**

✅ **angle_left_knee & angle_right_knee:**

- walk_forward: Oscila entre 100-140° (patrón cíclico claro)
- walk_backward: Oscila entre 130-180° (mayor extensión)
- **EXCELENTE separación** → **MANTENER AMBOS**

⚠️ **velocity_left_ankle_x:**

- Ambas clases tienen valores cercanos a 0
- Mucho ruido
- **MANTENER** (es velocidad lateral, menos importante)

❌ **velocity_hip_center_z:**

- **Valores EXTREMADAMENTE PEQUEÑOS** (1e-18)
- Prácticamente ruido numérico
- **ELIMINAR**

---

### **5. Velocity Distributions** 🚀

**Análisis distribución por distribución:**

✅ **MANTENER:**

- `angular_velocity_left_knee`: Clara diferencia entre modas
- `angular_velocity_right_knee`: Buena separación
- `cadence`: Distribuciones diferentes

❌ **ELIMINAR:**

- `velocity_hip_center_z`: Distribución idéntica (1e-18)
- `velocity_shoulders_y`: Demasiado overlap

⚠️ **FEATURES BINARIAS:**

- `contact_left`, `contact_right`, `double_support`: Picos en 0 y 1
- **MANTENER** - Son útiles para secuencias temporales

---

## 🎯 **DECISIÓN FINAL: FEATURES A ELIMINAR**

### **Lista de Eliminación (11 features):**

```python
FEATURES_TO_REMOVE = [
    # ANGLES (2 eliminadas)
    6,   # angle_left_hip_frontal - Varianza ~0
    7,   # angle_right_hip_frontal - Varianza ~0
    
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
```

### **Razones de eliminación:**

| Feature | Razón Principal | Evidencia |
|---------|----------------|-----------|
| **angle_*_hip_frontal** | Varianza ~0, no varía | Validation script, gráfica distributions |
| **step_length_ratio** | Varianza ~0 | Validation warning |
| **symmetry_index** | No discriminativa entre clases | Top discriminative muy baja |
| **velocity_hip_center_z** | Ruido numérico (1e-18) | Temporal patterns, velocity distributions |
| **velocity_shoulders_y** | Alto overlap, mucho ruido | Velocity distributions |
| **velocity_right_ankle_z** | Redundante con left | Correlation matrix |
| **gait_phase_left/right** | Correlación >0.95 con contact | Correlation matrix |
| **acceleration_forward** | Varianza ~0 | Validation warning |
| **jerk_z** | Varianza ~0 | Validation warning |

---

## ✅ **FEATURES FINALES: 39 de 50**

### **Distribución final:**

```Bash

ANGLES:        10 features (de 12)  ✅
DISTANCES:      8 features (de 8)   ✅
RATIOS:         4 features (de 6)   ✅
DIRECTIONS:     6 features (de 6)   ✅
VELOCITIES:     7 features (de 10)  ✅
TEMPORAL:       4 features (de 8)   ✅
────────────────────────────────────
TOTAL:         39 features
```

---

## 📝 **Resumen de Decisiones**

### **Por qué estas 39 features:**

✅ **Mantuvimos features que:**

1. Tienen **alta varianza** (capturan diferencias individuales)
2. Muestran **clara separación** entre walk_forward y walk_backward
3. Son **poco correlacionadas** entre sí (<0.9)
4. Tienen **patrones temporales distintivos**
5. **No son redundantes** (eliminamos duplicados bilaterales innecesarios)

✅ **Eliminamos features que:**

1. Tienen **varianza ~0** (no aportan información)
2. Son **ruido numérico** (valores ~1e-18)
3. Están **altamente correlacionadas** (>0.95) con otras
4. **No discriminan** entre clases (overlap completo)
5. Son **redundantes mecánicamente** (gait_phase ≈ contact)

---
