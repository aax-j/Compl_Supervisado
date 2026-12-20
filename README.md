# Tarea Complementaria 1 — Aprendizaje Supervisado: Predicción de Renuncia Laboral

Sistema de aprendizaje supervisado para predecir si un empleado renunciará en los próximos 6 meses a partir de un dataset sintético coherente (`N = 600` registros) y reglas de negocio reales, desarrollado para **Base de Conocimiento** (Ingeniería de Software, 7mo Semestre · Docente: Ing. Isaac Torres).

- **Carpeta de entrega (Google Drive):** [Ver carpeta en Google Drive](https://drive.google.com/drive/folders/1wynTD8g1SwpVg8j3G3Op6LqWJWvH0y77?usp=sharing)

---

## Estructura del repositorio

```text
Compl_Supervisado/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── empleados_renuncia.csv                 # Dataset coherente (600 filas, 11 columnas, 0 nulos)
├── src/
│   ├── dataset_generator.py                   # Generación y validación estricta de coherencia laboral
│   └── analysis_pipeline.py                   # EDA, 3 modelos, 5-fold CV, GridSearchCV, figuras y métricas
├── notebooks/
│   └── Tarea_1_Aprendizaje_Supervisado.ipynb  # Notebook autocontenido (local y Google Colab)
└── outputs/
    ├── figures/                               # 7 visualizaciones PNG (EDA, ROC, CM, Feature Importance, CV)
    └── metrics/
        └── results.json                       # Métricas consolidadas exactas
```

---

## Resultados principales (Conjunto de prueba 20%, `n = 120`)

| Algoritmo | Accuracy | Precisión | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión Logística | 0.7500 | 0.5128 | 0.6452 | 0.5714 | 0.8199 |
| Random Forest | 0.7500 | 0.5143 | 0.5806 | 0.5455 | 0.8057 |
| **Gradient Boosting (XGBoost)** | **0.8000** | **0.5946** | **0.7097** | **0.6471** | **0.8267** |

- **Distribución de clases:** `446` permanencias (`74.33%`) y `154` renuncias (`25.67%`).
- **Top 3 correlaciones con `renuncia`:** `satisfaccion_laboral` (`-0.5185`), `horas_extra_semana` (`+0.4025`) y `num_proyectos_año` (`+0.3244`).
- **Optimización (`k = 5` Stratified CV + `GridSearchCV`):** el F1-Score en validación cruzada subió de `0.6456 ± 0.0372` a `0.6900 ± 0.0620` (`n_estimators=50`, `max_depth=2`, `learning_rate=0.08`, `subsample=0.75`), manteniendo `Recall = 0.7097` (`22/31` renuncias detectadas) en el conjunto de prueba (`F1 = 0.6111`, `AUC-ROC = 0.8184`).

---

## Cómo clonar y ejecutar desde cero

### 1. Clonar el repositorio e instalar dependencias

**Windows (PowerShell):**
```powershell
git clone https://github.com/aax-j/Compl_Supervisado.git
cd Compl_Supervisado
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/aax-j/Compl_Supervisado.git
cd Compl_Supervisado
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline por scripts
```powershell
# Genera y valida data/empleados_renuncia.csv
python src/dataset_generator.py

# Ejecuta EDA, entrenamiento de los 3 modelos, 5-fold CV, GridSearchCV y guarda figuras + results.json
python src/analysis_pipeline.py
```

### 3. Ejecutar el Notebook (Local o Google Colab)
- **Local:** abre `notebooks/Tarea_1_Aprendizaje_Supervisado.ipynb` en Jupyter/VS Code y ejecuta todas las celdas, o desde consola:
  ```powershell
  python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Tarea_1_Aprendizaje_Supervisado.ipynb
  ```
- **Google Colab:** abre `notebooks/Tarea_1_Aprendizaje_Supervisado.ipynb` directamente desde GitHub en [colab.research.google.com](https://colab.research.google.com/) y selecciona **Entorno de ejecución → Ejecutar todas**. El notebook es 100% autocontenido.
