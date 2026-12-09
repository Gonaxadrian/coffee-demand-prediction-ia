import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="muted")

# 1. Carga y limpieza de datos (misma lógica que Celdas 1 y 2)
URL_DATASET = "https://raw.githubusercontent.com/thedatanook/Coffee-Shop-Sales-Analysis/main/Coffee%20Shop%20Sales.csv"
columnas_requeridas = {"transaction_date", "transaction_time", "transaction_qty", "unit_price", "product_category"}

df_raw = pd.read_csv(URL_DATASET)
df_clean = df_raw.dropna(subset=list(columnas_requeridas)).drop_duplicates().copy()

df_clean["fecha"] = pd.to_datetime(df_clean["transaction_date"], format="mixed", dayfirst=True, errors="coerce")
df_clean["hora"] = pd.to_datetime(df_clean["transaction_time"], format="mixed", errors="coerce").dt.hour
df_clean = df_clean.dropna(subset=["fecha", "hora"]).copy()
df_clean["hora"] = df_clean["hora"].astype(int)
df_clean["dia_semana"] = df_clean["fecha"].dt.dayofweek
df_clean = df_clean[(df_clean["transaction_qty"] > 0) & (df_clean["unit_price"] > 0)].copy()

grupo_cols = ["fecha", "hora", "dia_semana", "product_category"]
if "store_location" in df_clean.columns:
    grupo_cols.insert(0, "store_location")

df_modelo = (
    df_clean.groupby(grupo_cols, as_index=False)
    .agg(unidades_vendidas=("transaction_qty", "sum"), precio=("unit_price", "mean"))
    .rename(columns={"product_category": "categoria"})
)
df_modelo["precio"] = df_modelo["precio"].round(2)

q33, q66 = df_modelo["unidades_vendidas"].quantile([0.33, 0.66])
df_modelo["nivel_demanda"] = df_modelo["unidades_vendidas"].apply(
    lambda u: "Baja" if u <= q33 else ("Media" if u <= q66 else "Alta")
)

diccionario_datos = pd.DataFrame([
    {"Variable": "hora", "Tipo": "int64", "Rol": "Feature (Entrada)", "Descripción": "Hora del día (06:00 - 20:00)"},
    {"Variable": "dia_semana", "Tipo": "int64", "Rol": "Feature (Entrada)", "Descripción": "Día de la semana (0=Lunes a 6=Domingo)"},
    {"Variable": "categoria", "Tipo": "object", "Rol": "Feature (Entrada)", "Descripción": "Familia del producto vendido"},
    {"Variable": "precio", "Tipo": "float64", "Rol": "Feature (Entrada)", "Descripción": "Precio unitario promedio en USD"},
    {"Variable": "unidades_vendidas", "Tipo": "int64", "Rol": "Auxiliar", "Descripción": "Total de unidades vendidas por franja"},
    {"Variable": "nivel_demanda", "Tipo": "object", "Rol": "Target (Salida)", "Descripción": "Clasificación operativa (Baja, Media, Alta)"}
])

# 2. Entrenamiento Baseline vs Random Forest (misma lógica que Celda 4)
FEATURES = ["hora", "dia_semana", "categoria", "precio"]
TARGET = "nivel_demanda"
CLASES_ORDEN = ["Baja", "Media", "Alta"]

X = df_modelo[FEATURES]
y = df_modelo[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

preprocesador = ColumnTransformer([
    ("num", StandardScaler(), ["hora", "dia_semana", "precio"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["categoria"])
])

pipeline_baseline = Pipeline([("prep", preprocesador), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
pipeline_rf = Pipeline([
    ("prep", preprocesador),
    ("clf", RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=5, random_state=RANDOM_STATE, n_jobs=-1))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
resultados_resumen = []
for nombre, modelo in [("Baseline (Regresión Logística)", pipeline_baseline), ("Modelo Principal (Random Forest)", pipeline_rf)]:
    cv_f1 = cross_val_score(modelo, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    resultados_resumen.append({
        "Modelo": nombre,
        "CV F1-Macro (Train)": f"{cv_f1.mean():.4f} ± {cv_f1.std():.4f}",
        "Accuracy (Test)": round(accuracy_score(y_test, y_pred), 4),
        "Precision Macro (Test)": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "Recall Macro (Test)": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "F1-Score Macro (Test)": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4)
    })

df_metricas = pd.DataFrame(resultados_resumen)
cm = confusion_matrix(y_test, pipeline_rf.predict(X_test), labels=CLASES_ORDEN)

# 3. Lógica del prototipo (misma lógica que Celda 5)
DIAS_MAPA = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
NOMBRE_A_DIA = {v: k for k, v in DIAS_MAPA.items()}
CATEGORIAS_CONOCIDAS = set(df_modelo["categoria"].unique())
CATEGORIAS_LISTA = sorted(list(CATEGORIAS_CONOCIDAS))

RECOMENDACIONES_ABASTECIMIENTO = {
    "Baja": "Abastecimiento mínimo (stock base 30%). Mantener 1 barista en barra y priorizar producción bajo pedido para evitar merma de insumos perecederos.",
    "Media": "Abastecimiento estándar (stock operativo 65%). Asignar 2 baristas, pre-dosificar molido de café y reponer exhibidor de panadería al 70%.",
    "Alta": "Abastecimiento intensivo (stock máximo 100%). Activar 3+ baristas, pre-calentar equipos auxiliares y asegurar reserva crítica de leche, vasos y café en grano."
}

def predecir_demanda(hora: int, dia_semana: int, categoria: str, precio: float) -> dict:
    alertas = []
    if not (6 <= hora <= 20):
        alertas.append(f"Hora ({hora}:00) fuera del horario operativo histórico (06:00-20:00).")
    if not (0 <= dia_semana <= 6):
        alertas.append(f"Día de semana ({dia_semana}) fuera de rango [0-6].")
    if categoria not in CATEGORIAS_CONOCIDAS:
        alertas.append(f"Categoría '{categoria}' no vista en entrenamiento (codificada como desconocida).")
    if not (0.5 <= precio <= 45.0):
        alertas.append(f"Precio (${precio:.2f}) atípico respecto al rango histórico observado.")

    entrada_df = pd.DataFrame([{"hora": int(hora), "dia_semana": int(dia_semana), "categoria": str(categoria), "precio": float(precio)}])
    prediccion = pipeline_rf.predict(entrada_df)[0]
    probas = pipeline_rf.predict_proba(entrada_df)[0]
    mapa_probas = {c: round(float(p), 4) for c, p in zip(list(pipeline_rf.classes_), probas)}

    return {
        "entrada": {"hora": f"{hora:02d}:00", "dia": DIAS_MAPA.get(dia_semana, str(dia_semana)), "categoria": categoria, "precio_usd": round(precio, 2)},
        "nivel_demanda_predicho": prediccion,
        "confianza_prediccion": mapa_probas[prediccion],
        "distribucion_probabilidades": mapa_probas,
        "recomendacion_abastecimiento": RECOMENDACIONES_ABASTECIMIENTO[prediccion],
        "alertas_dominio": alertas if alertas else ["Ninguna (entrada dentro de dominio válido)"]
    }

# 4. Interfaz visual Gradio (idéntica a Celda 7)
CUSTOM_CSS = """
.header-banner { background: linear-gradient(135deg, #2C1810 0%, #5C3A21 60%, #8B5A2B 100%); color: #FFF8F0; padding: 24px 28px; border-radius: 14px; margin-bottom: 16px; }
.header-banner h1 { margin: 0 0 6px 0; font-size: 1.75rem; color: #FFF8F0 !important; }
.header-banner p { margin: 0; font-size: 0.98rem; color: #F3E5D8 !important; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
.kpi-card { background: #FFFFFF; border: 1px solid #E6D8C8; border-left: 5px solid #8B5A2B; border-radius: 10px; padding: 14px 16px; }
.kpi-title { font-size: 0.80rem; text-transform: uppercase; color: #6B5B4D; font-weight: 600; }
.kpi-value { font-size: 1.55rem; font-weight: 800; color: #2C1810; margin-top: 4px; }
.kpi-sub { font-size: 0.80rem; color: #2E7D32; margin-top: 2px; font-weight: 600; }
"""

def generar_tarjeta_resultado(res: dict) -> str:
    nivel = res["nivel_demanda_predicho"]
    conf = res["confianza_prediccion"] * 100
    entrada = res["entrada"]
    rec = res["recomendacion_abastecimiento"]
    alertas = res["alertas_dominio"]
    colores = {
        "Baja": ("#E8F4FD", "#1565C0", "#0D47A1", "DEMANDA BAJA"),
        "Media": ("#FFF8E1", "#EF6C00", "#E65100", "DEMANDA MEDIA"),
        "Alta": ("#FDECEA", "#C62828", "#B71C1C", "DEMANDA ALTA")
    }
    bg, border, text_col, etiqueta = colores.get(nivel, ("#F5F5F5", "#616161", "#212121", nivel))
    tiene_alerta = alertas[0] != "Ninguna (entrada dentro de dominio válido)"
    alerta_bg, alerta_border, alerta_text = ("#FFF3CD", "#FFB300", "#7A4F01") if tiene_alerta else ("#E8F5E9", "#43A047", "#1B5E20")
    lista_alertas_html = "".join([f"<li style='margin:3px 0;'>{a}</li>" for a in alertas])

    return f"""
    <div style="background:{bg}; border:2px solid {border}; border-radius:14px; padding:20px; margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <span style="font-size:0.82rem; font-weight:700; color:{text_col};">RESULTADO DE INFERENCIA</span>
                <h2 style="margin:4px 0 0 0; font-size:1.85rem; color:{text_col};">{etiqueta}</h2>
            </div>
            <div style="background:#FFFFFF; border:1px solid {border}; border-radius:10px; padding:10px 16px; text-align:center;">
                <div style="font-size:0.75rem; color:#555; font-weight:600;">CONFIANZA DEL MODELO</div>
                <div style="font-size:1.45rem; font-weight:800; color:{text_col};">{conf:.2f}%</div>
            </div>
        </div>
        <div style="margin-top:14px; padding-top:12px; border-top:1px solid rgba(0,0,0,0.08); font-size:0.92rem; color:#2C1810;">
            <strong>Consulta evaluada:</strong> {entrada['dia']} a las <strong>{entrada['hora']}</strong> |
            Categoría: <strong>{entrada['categoria']}</strong> | Precio: <strong>${entrada['precio_usd']:.2f} USD</strong>
        </div>
    </div>
    <div style="background:#FFFFFF; border:1px solid #DFD3C3; border-left:5px solid #5C3A21; border-radius:12px; padding:16px 18px; margin-bottom:14px;">
        <div style="font-size:0.85rem; font-weight:700; color:#5C3A21; text-transform:uppercase; margin-bottom:6px;">Recomendación Operativa de Abastecimiento y Personal</div>
        <div style="font-size:0.98rem; color:#222222; line-height:1.5;">{rec}</div>
    </div>
    <div style="background:{alerta_bg}; border:1px solid {alerta_border}; border-radius:12px; padding:14px 18px;">
        <div style="font-size:0.83rem; font-weight:700; color:{alerta_text}; text-transform:uppercase; margin-bottom:4px;">Validación de Dominio y Supervisión Humana</div>
        <ul style="margin:4px 0 0 18px; padding:0; font-size:0.90rem; color:{alerta_text};">{lista_alertas_html}</ul>
    </div>
    """

def generar_grafica_probabilidades(res: dict):
    probas = res["distribucion_probabilidades"]
    clases = ["Baja", "Media", "Alta"]
    valores = [probas.get(c, 0.0) * 100 for c in clases]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bars = ax.barh(clases, valores, color=["#1E88E5", "#FB8C00", "#E53935"], height=0.52)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilidad estimada (%)")
    ax.set_title("Distribución de Probabilidades (150 Árboles - Random Forest)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, valores):
        ax.text(val + 1.8, bar.get_y() + bar.get_height()/2, f"{val:.2f}%", va="center", ha="left", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.close(fig)
    return fig

def ejecutar_prediccion_ui(hora, dia_nombre, categoria, precio):
    res = predecir_demanda(int(hora), int(NOMBRE_A_DIA.get(dia_nombre, 0)), str(categoria), float(precio))
    return generar_tarjeta_resultado(res), generar_grafica_probabilidades(res)

def generar_figuras_estaticas():
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASES_ORDEN).plot(cmap="Blues", ax=ax_cm, values_format="d")
    ax_cm.set_title("Matriz de Confusión - Random Forest (Test 20%)", fontsize=11, fontweight="bold")
    ax_cm.grid(False)
    plt.tight_layout()
    plt.close(fig_cm)

    df_eda_ui = df_modelo.copy()
    df_eda_ui["tipo_dia"] = np.where(df_eda_ui["dia_semana"] >= 5, "Fin de semana (Sáb-Dom)", "Entre semana (Lun-Vie)")
    demanda_horaria = df_eda_ui.groupby(["hora", "tipo_dia"], as_index=False)["unidades_vendidas"].mean()
    fig_eda, ax_eda = plt.subplots(figsize=(6.8, 4.2))
    sns.lineplot(data=demanda_horaria, x="hora", y="unidades_vendidas", hue="tipo_dia", marker="o", linewidth=2.2, ax=ax_eda)
    ax_eda.set_title("Demanda Promedio por Hora y Tipo de Día", fontsize=11, fontweight="bold")
    ax_eda.set_xlabel("Hora del día (24h)")
    ax_eda.set_ylabel("Unidades promedio por categoría")
    plt.tight_layout()
    plt.close(fig_eda)

    fig_corr, ax_corr = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(df_eda_ui[["hora", "dia_semana", "precio", "unidades_vendidas"]].corr(), annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1, square=True, ax=ax_corr)
    ax_corr.set_title("Matriz de Correlación Numérica", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.close(fig_corr)
    return fig_cm, fig_eda, fig_corr

fig_cm_real, fig_eda_real, fig_corr_real = generar_figuras_estaticas()

with gr.Blocks(theme=gr.themes.Soft(primary_hue="amber", secondary_hue="stone"), css=CUSTOM_CSS, title="Predicción de Demanda - Cafetería IA") as demo:
    gr.HTML("""
    <div class="header-banner">
        <h1>Sistema Inteligente de Predicción de Demanda y Abastecimiento</h1>
        <p>Aprendizaje Supervisado (Random Forest Classifier) aplicado a registros POS de cafeterías locales | Semilla reproducible: 42</p>
    </div>
    """)
    with gr.Tabs():
        with gr.Tab("1. Simulador de Demanda y Abastecimiento"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown("### Parámetros de Operación")
                    inp_dia = gr.Dropdown(choices=list(NOMBRE_A_DIA.keys()), value="Lunes", label="Día de la semana")
                    inp_hora = gr.Slider(minimum=0, maximum=23, step=1, value=8, label="Hora del día (24h | Histórico: 6 a 20)")
                    inp_categoria = gr.Dropdown(choices=CATEGORIAS_LISTA, value="Coffee", allow_custom_value=True, label="Categoría de producto")
                    inp_precio = gr.Number(value=3.50, minimum=0.1, maximum=500.0, step=0.10, label="Precio unitario promedio (USD)")
                    btn_predecir = gr.Button("Predecir Demanda y Generar Plan", variant="primary", size="lg")
                    gr.Markdown("#### Casos de Prueba Rápidos")
                    with gr.Row():
                        btn_caso1 = gr.Button("Caso 1: Hora Pico", size="sm")
                        btn_caso2 = gr.Button("Caso 2: Valle", size="sm")
                        btn_caso3 = gr.Button("Caso 3: Límite", size="sm")
                with gr.Column(scale=6):
                    gr.Markdown("### Diagnóstico Operativo del Modelo")
                    out_tarjeta = gr.HTML()
                    out_grafica_probas = gr.Plot(label="Probabilidades por Clase")

            btn_predecir.click(fn=ejecutar_prediccion_ui, inputs=[inp_hora, inp_dia, inp_categoria, inp_precio], outputs=[out_tarjeta, out_grafica_probas])
            btn_caso1.click(fn=lambda: (8, "Lunes", "Coffee", 3.50), outputs=[inp_hora, inp_dia, inp_categoria, inp_precio]).then(fn=ejecutar_prediccion_ui, inputs=[inp_hora, inp_dia, inp_categoria, inp_precio], outputs=[out_tarjeta, out_grafica_probas])
            btn_caso2.click(fn=lambda: (19, "Miércoles", "Branded", 12.00), outputs=[inp_hora, inp_dia, inp_categoria, inp_precio]).then(fn=ejecutar_prediccion_ui, inputs=[inp_hora, inp_dia, inp_categoria, inp_precio], outputs=[out_tarjeta, out_grafica_probas])
            btn_caso3.click(fn=lambda: (23, "Domingo", "Edicion_Especial_VIP", 99.99), outputs=[inp_hora, inp_dia, inp_categoria, inp_precio]).then(fn=ejecutar_prediccion_ui, inputs=[inp_hora, inp_dia, inp_categoria, inp_precio], outputs=[out_tarjeta, out_grafica_probas])
            demo.load(fn=ejecutar_prediccion_ui, inputs=[inp_hora, inp_dia, inp_categoria, inp_precio], outputs=[out_tarjeta, out_grafica_probas])

        with gr.Tab("2. Rendimiento: Baseline vs. Random Forest"):
            gr.HTML(f"""
            <div class="kpi-grid">
                <div class="kpi-card"><div class="kpi-title">Accuracy (Random Forest)</div><div class="kpi-value">72.57%</div><div class="kpi-sub">+10.11% sobre Baseline (62.46%)</div></div>
                <div class="kpi-card"><div class="kpi-title">F1-Score Macro (Test)</div><div class="kpi-value">0.7254</div><div class="kpi-sub">CV 5-Fold: 0.7312 ± 0.0072</div></div>
                <div class="kpi-card"><div class="kpi-title">Registros Procesados</div><div class="kpi-value">{len(df_modelo):,}</div><div class="kpi-sub">De 149,116 tickets POS (0 nulos)</div></div>
                <div class="kpi-card"><div class="kpi-title">Partición Train / Test</div><div class="kpi-value">80% / 20%</div><div class="kpi-sub">24,631 Train | 6,158 Test</div></div>
            </div>
            """)
            gr.Dataframe(value=df_metricas, interactive=False)
            gr.Plot(value=fig_cm_real, label="Matriz de Confusión (Test 20%)")

        with gr.Tab("3. Análisis Exploratorio (EDA) y Datos"):
            with gr.Row():
                gr.Plot(value=fig_eda_real, label="Distribución Horaria")
                gr.Plot(value=fig_corr_real, label="Matriz de Correlación")
            gr.Dataframe(value=diccionario_datos, interactive=False)

if __name__ == "__main__":
    demo.launch()
