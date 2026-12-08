# Sistema Inteligente de Predicción de Demanda y Recomendación de Abastecimiento para Cafeterías

Proyecto final de la asignatura **Fundamentos de Inteligencia Artificial**. Este sistema aplica **Aprendizaje Supervisado (Clasificación Multiclase)** sobre registros históricos de punto de venta (POS) para predecir el nivel de demanda por franja horaria (`Baja`, `Media`, `Alta`) y generar recomendaciones operativas de abastecimiento de insumos y asignación de personal.

## 1. Arquitectura y Enfoque Técnico
- **Paradigma:** Aprendizaje Supervisado (Clasificación tabular multiclase).
- **Modelo Línea Base (Baseline):** Regresión Logística Multiclase (`LogisticRegression`).
- **Modelo Principal:** Bosque Aleatorio (`RandomForestClassifier`).
- **Reproducibilidad:** Semilla fija global `random_state=42` y partición estratificada Train/Test (80% / 20%).

## 2. Fuente y Licencia de los Datos
- **Dataset:** *Coffee Shop Sales* (transacciones POS de tres sucursales de cafetería).
- **Origen:** Kaggle / Maven Analytics Public Datasets.
- **Licencia:** CC0 1.0 Universal (Dominio Público).
- **Privacidad:** El conjunto de datos contiene únicamente registros transaccionales anónimos (`transaction_id`, fecha, hora, categoría, precio y cantidad), sin datos personales identificables (PII).

## 3. Instalación y Configuración Local
1. Clonar el repositorio:
   ```bash
   git clone [https://github.com/usuario/coffee-demand-prediction-ia.git](https://github.com/usuario/coffee-demand-prediction-ia.git)
   cd coffee-demand-prediction-ia
