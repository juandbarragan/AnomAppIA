import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px

st.set_page_config(page_title="Pronus AI | Detección de Anomalías", layout="wide", page_icon="🛡️")

# --- LOGO EN SIDEBAR ---
col_izq, col_centro, col_der = st.sidebar.columns([1, 4, 1])
with col_centro:
    st.image("static/logo_pronus.jpg", use_column_width=True)

# --- GENERACIÓN DE DATOS SINTÉTICOS ---
@st.cache_data
def generate_finance_data(n=500):
    np.random.seed(42)
    monto = np.random.normal(450000, 150000, n).clip(10000, 1500000)
    frecuencia_1h = np.random.poisson(1.2, n).clip(1, 4)
    hora = np.random.normal(14, 4, n).clip(6, 22).astype(int)
    distancia_km = np.random.exponential(5, n).clip(0, 30)
    
    df = pd.DataFrame({
        "ID_Tx": [f"FIN-{1000+i}" for i in range(n)],
        "Monto_COP": np.round(monto, -3),
        "Tx_Ultima_Hora": frecuencia_1h,
        "Hora_Dia": hora,
        "Distancia_Ubicacion_Habitual_Km": np.round(distancia_km, 1)
    })
    
    anomalies = pd.DataFrame({
        "ID_Tx": [f"FIN-{9000+i}" for i in range(15)],
        "Monto_COP": np.random.choice([9800000, 9900000, 14500000, 50000], 15),
        "Tx_Ultima_Hora": np.random.randint(8, 20, 15),
        "Hora_Dia": np.random.choice([1, 2, 3, 4], 15),
        "Distancia_Ubicacion_Habitual_Km": np.random.uniform(350, 1200, 15).round(1)
    })
    return pd.concat([df, anomalies], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

@st.cache_data
def generate_retail_data(n=500):
    np.random.seed(99)
    ticket = np.random.normal(120000, 40000, n).clip(15000, 400000)
    descuento_pct = np.random.beta(2, 15, n) * 30
    anulaciones_turno = np.random.poisson(0.5, n).clip(0, 2)
    diff_inventario = np.random.normal(0, 1, n).round(0)
    
    df = pd.DataFrame({
        "ID_Ticket": [f"RET-{1000+i}" for i in range(n)],
        "Valor_Ticket_COP": np.round(ticket, -3),
        "Descuento_Aplicado_Pct": np.round(descuento_pct, 1),
        "Anulaciones_Cajero_Turno": anulaciones_turno,
        "Descuadre_Inventario_Unidades": diff_inventario
    })
    
    anomalies = pd.DataFrame({
        "ID_Ticket": [f"RET-{9000+i}" for i in range(15)],
        "Valor_Ticket_COP": np.random.uniform(600000, 1800000, 15).round(-3),
        "Descuento_Aplicado_Pct": np.random.uniform(45, 85, 15).round(1),
        "Anulaciones_Cajero_Turno": np.random.randint(6, 15, 15),
        "Descuadre_Inventario_Unidades": np.random.randint(-25, -8, 15)
    })
    return pd.concat([df, anomalies], ignore_index=True).sample(frac=1, random_state=99).reset_index(drop=True)

# --- MOTOR DE IA Y EXPLICABILIDAD ---
def run_anomaly_detection(df, feature_cols, contamination):
    X = df[feature_cols].astype(float)
    X_vals = X.values # Evita el UserWarning de feature names en scikit-learn
    
    model = IsolationForest(contamination=contamination, random_state=42)
    df["Prediccion"] = model.fit_predict(X_vals)
    
    raw_scores = -model.decision_function(X_vals)
    df["Risk_Score"] = np.interp(raw_scores, (raw_scores.min(), raw_scores.max()), (1, 99)).round(1)
    df["Estado"] = df["Prediccion"].map({1: "Normal", -1: "Anomalía"})
    
    means = X.mean()
    stds = X.std().replace(0, 1)
    z_scores_df = ((X - means) / stds).abs()
    top_features = z_scores_df.idxmax(axis=1)
    
    explanations = []
    for idx in df.index:
        if df.loc[idx, "Estado"] == "Normal":
            explanations.append("Patrón dentro de parámetros habituales.")
        else:
            top_feat = top_features.loc[idx]
            val = df.loc[idx, top_feat]
            avg = round(means[top_feat], 1)
            explanations.append(f"⚠️ Factor crítico: {top_feat} ({val}) vs promedio ({avg}).")
            
    df["Explicacion_IA"] = explanations
    return df, model

# --- INTERFAZ STREAMLIT ---
st.sidebar.title("🛡️ Pronus AI Risk Engine")
st.sidebar.markdown("Sistema unificado de detección de anomalías.")
modulo = st.sidebar.radio(
    "Selecciona el Sector:",
    [
        "🏦 Sector Financiero (Fintech / LAFT)",
        "🛒 Sector Retail (POS / Inventario)"
    ]
)

sensibilidad = st.sidebar.slider("Sensibilidad del Modelo (% anomalías esperadas)", 1, 10, 3) / 100.0

if "Financiero" in modulo:
    st.title("🏦 Detección de Anomalías - Sector Financiero")
    st.markdown("Monitoreo transaccional preventivo para mitigación de fraude y lavado de activos (**SARLAFT / Pagos Inmediatos**).")
    
    df_raw = generate_finance_data()
    features = ["Monto_COP", "Tx_Ultima_Hora", "Hora_Dia", "Distancia_Ubicacion_Habitual_Km"]
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚡ Simular Nueva Transacción")
    s_monto = st.sidebar.number_input("Monto (COP)", value=9500000, step=100000)
    s_freq = st.sidebar.slider("Tx en última hora", 1, 25, 12)
    s_hora = st.sidebar.slider("Hora del día (0-23)", 0, 23, 3)
    s_dist = st.sidebar.number_input("Distancia ubicación habitual (Km)", value=450.0)
    
    if st.sidebar.button("Evaluar Transacción"):
        new_row = pd.DataFrame([["FIN-LIVE", s_monto, s_freq, s_hora, s_dist]], columns=["ID_Tx"] + features)
        df_raw = pd.concat([new_row, df_raw], ignore_index=True)

    df_res, _ = run_anomaly_detection(df_raw, features, sensibilidad)
    x_col, y_col, id_col = "Monto_COP", "Tx_Ultima_Hora", "ID_Tx"

else:
    st.title("🛒 Detección de Anomalías - Sector Retail")
    st.markdown("Auditoría inteligente en Punto de Venta (POS) para control de **pérdida desconocida, descuentos abusivos y merma**.")
    
    df_raw = generate_retail_data()
    features = ["Valor_Ticket_COP", "Descuento_Aplicado_Pct", "Anulaciones_Cajero_Turno", "Descuadre_Inventario_Unidades"]
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚡ Simular Ticket POS")
    s_ticket = st.sidebar.number_input("Valor Ticket (COP)", value=850000, step=50000)
    s_desc = st.sidebar.slider("Descuento aplicado (%)", 0, 90, 65)
    s_anul = st.sidebar.slider("Anulaciones en el turno", 0, 20, 8)
    s_inv = st.sidebar.number_input("Descuadre inventario (unid.)", value=-12)
    
    if st.sidebar.button("Evaluar Ticket"):
        new_row = pd.DataFrame([["RET-LIVE", s_ticket, s_desc, s_anul, s_inv]], columns=["ID_Ticket"] + features)
        df_raw = pd.concat([new_row, df_raw], ignore_index=True)

    df_res, _ = run_anomaly_detection(df_raw, features, sensibilidad)
    x_col, y_col, id_col = "Valor_Ticket_COP", "Descuento_Aplicado_Pct", "ID_Ticket"

# --- GUÍA RÁPIDA DE USO (MANUAL DE USUARIO) ---
with st.expander("📖 Guía Rápida de Uso — ¿Cómo explorar este prototipo?", expanded=True):
    st.markdown("""
    Bienvenido al **Pronus AI Risk Engine**. Este prototipo evalúa **515 operaciones sintéticas** (500 habituales + 15 anomalías inyectadas) para demostrar detección de riesgo en tiempo real:
    
    1. **Cambia de Industria (Panel Izquierdo):** Alterna entre el **Sector Financiero** (fraude/LAFT) y el **Sector Retail** (pérdida desconocida en POS) para ver cómo el mismo motor de IA se adapta a distintas variables.
    2. **Calibra la Sensibilidad:** Usa el deslizador superior en la barra lateral para ajustar qué porcentaje de anomalías esperadas busca el algoritmo *Isolation Forest*.
    3. **Simula un Caso en Vivo (`⚡ Simular...`):** Ingresa tus propios valores en el formulario lateral y haz clic en **Evaluar**. Tu operación aparecerá marcada como **`FIN-LIVE`** o **`RET-LIVE`** en el mapa de dispersión y en la tabla de alertas prioritarias.
    4. **Audita la Explicabilidad y Teoría:** Revisa la columna **`Explicacion_IA`** para ver qué variable detonó cada alerta, y desplázate hacia abajo para consultar el respaldo matemático y el roadmap de mejora continua.
    """)


# --- KPIS SUPERIORES ---
total_tx = len(df_res)
total_anom = len(df_res[df_res["Estado"] == "Anomalía"])
riesgo_prom = df_res[df_res["Estado"] == "Anomalía"]["Risk_Score"].mean()

c1, c2, c3 = st.columns(3)
c1.metric("Operaciones Analizadas", f"{total_tx:,}")
c2.metric("Anomalías Detectadas", f"{total_anom}", f"{(total_anom/total_tx)*100:.1f}% del total", delta_color="inverse")
c3.metric("Score de Riesgo Promedio (Alertas)", f"{riesgo_prom:.1f} / 100")

# --- VISUALIZACIÓN Y TABLA AUDITABLE ---
col_chart, col_table = st.columns([1.2, 1])

with col_chart:
    st.subheader("Mapa de Dispersión de Riesgo")
    fig = px.scatter(
        df_res, x=x_col, y=y_col, color="Estado",
        size="Risk_Score", hover_data=[id_col, "Risk_Score", "Explicacion_IA"],
        color_discrete_map={"Normal": "#2E86C1", "Anomalía": "#E74C3C"}
    )
    st.plotly_chart(fig, use_container_width=True)

with col_table:
    st.subheader("🚨 Cola de Alertas Priorizadas (Explicabilidad)")
    alertas = df_res[df_res["Estado"] == "Anomalía"].sort_values(by="Risk_Score", ascending=False)
    st.dataframe(alertas[[id_col, "Risk_Score", "Explicacion_IA"] + features[:2]], use_container_width=True, height=400)

# --- EXPLICACIÓN TEÓRICA Y ARQUITECTURA (PERSONALIZADA POR SECTOR) ---
st.markdown("---")
st.subheader("📐 Arquitectura Matemática y Lógica de Riesgo del Módulo")

tab1, tab2, tab3 = st.tabs([
    "1. Modelo de Detección (Isolation Forest)",
    "2. Calibración del Risk Score",
    "3. Explicabilidad Regulatoria / Operativa (XAI)"
])

if "Financiero" in modulo:
    with tab1:
        st.markdown("""
        **¿Por qué Isolation Forest en Pagos y LAFT?**  
        En el sector financiero, los patrones de fraude y lavado (*smurfing* o pitufeo) evolucionan constantemente y suelen representar menos del 2% del volumen total. Un modelo supervisado tradicional falla ante tipologías nuevas.
        * **Aislamiento Multidimensional:** El algoritmo particiona aleatoriamente el espacio de 4 dimensiones (`Monto`, `Velocidad_1h`, `Hora`, `Geolocalización`).
        * **Detección de Tipologías:** Una transferencia fraccionada justo debajo del umbral regulatorio a las 3:00 a. m. desde otra ciudad requiere muy pocos cortes ($h(x)$ bajo) para quedar aislada del comportamiento habitual del cliente.
        """)
        st.latex(r"s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}")

    with tab2:
        st.markdown("""
        **Priorización para Oficiales de Cumplimiento (SARLAFT):**  
        Para evitar la fatiga de alertas en los equipos de monitoreo transaccional, transformamos la función de decisión nativa del bosque en un **Score de Riesgo de 1 a 99**:
        """)
        st.latex(r"\text{Risk Score} = 1 + \frac{(-d(x) - \min(-d))}{\max(-d) - \min(-d)} \times 98")
        st.info("**Regla de Acción Sugerida:** Scores > **85** detonan bloqueo preventivo / reto 2FA; scores entre **65 y 85** pasan a revisión de analista LAFT.")

    with tab3:
        st.markdown("""
        **Auditabilidad ante Entes de Control:**  
        Un reporte de operación sospechosa (ROS) exige justificación objetiva. Calculamos la desviación estándar ($Z$-Score) de cada dimensión frente al perfil histórico:
        """)
        st.latex(r"Z_i = \left| \frac{x_i - \mu_i}{\sigma_i} \right|")
        st.markdown("""
        * **Ejemplo aplicado:** Si un usuario suele operar a 5 km de su residencia ($\mu=5, \sigma=4$) y aparece una transacción a 850 km ($Z = 211.2$), el motor etiqueta `Distancia_Ubicacion_Habitual_Km` como el detonante principal.
        """)

else:
    with tab1:
        st.markdown("""
        **¿Por qué Isolation Forest en Retail y Punto de Venta (POS)?**  
        En operaciones de retail con miles de tickets diarios, el fraude interno (colusión en caja, anulaciones ficticias) y la pérdida desconocida se camuflan entre ventas legítimas.
        * **Detección sin Etiquetas Previas:** No requiere histórico de robos comprobados para entrenar; identifica combinaciones atípicas entre `Valor_Ticket`, `Descuento_%`, `Anulaciones` y `Descuadre_Inventario`.
        * **Aislamiento Rápido:** Un cajero aplicando un 70% de descuento en un ticket alto con múltiples anulaciones en el turno queda aislado en las primeras ramas de los árboles ($h(x)$ corto).
        """)
        st.latex(r"s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}")

    with tab2:
        st.markdown("""
        **Priorización para Prevención de Pérdidas y Auditoría:**  
        Convertimos la métrica matemática del modelo en un **Índice de Riesgo Operativo (1 a 99)** para enfocar las auditorías físicas en tienda:
        """)
        st.latex(r"\text{Risk Score} = 1 + \frac{(-d(x) - \min(-d))}{\max(-d) - \min(-d)} \times 98")
        st.info("**Regla de Acción Sugerida:** Scores > **80** generan alerta inmediata al supervisor de piso y bloquean descuentos manuales adicionales en esa caja.")

    with tab3:
        st.markdown("""
        **Trazabilidad para Gerentes de Tienda (XAI):**  
        Para que el jefe de tienda pueda auditar un turno específico sin revisar cientos de tirillas, el motor mide la desviación ($Z$-Score) de cada indicador del ticket:
        """)
        st.latex(r"Z_i = \left| \frac{x_i - \mu_i}{\sigma_i} \right|")
        st.markdown("""
        * **Ejemplo aplicado:** Si el descuento promedio en tienda es del 4% ($\mu=4, \sigma=3$) y se registra un ticket con 75% de descuento ($Z = 23.6$), el sistema señala `Descuento_Aplicado_Pct` como la causa raíz de la alerta.
        """)

# --- ROADMAP Y MEJORAS FUTURAS (HUMAN-IN-THE-LOOP) ---
st.markdown("---")
st.subheader("🚀 Roadmap de Evolución a Producción")

with st.expander("🔄 Estrategia Human-in-the-Loop (Active Learning en Zona Gris 65 - 85)", expanded=True):
    col_r1, col_r2 = st.columns([1.5, 1])
    with col_r1:
        st.markdown("""
        **De No Supervisado a Modelo Híbrido Auto-Mejorable:**
        * **Automatización de Extremos:** Operaciones con score **< 65** se aprueban sin fricción; scores **> 85** detonan bloqueo preventivo inmediato.
        * **Curaduría en Zona Gris (65 – 85):** Las alertas en este rango de incertidumbre pasan a una interfaz de *feedback* donde el analista valida si fue un **Verdadero Positivo** o un **Falso Positivo**.
        * **Reentrenamiento Continuo:** Esas etiquetas alimentan un pipeline de aprendizaje supervisado (*Active Learning*) que recalibra los pesos del modelo y reduce la fatiga de alertas con el tiempo.
        """)
    with col_r2:
        st.info("""
        **Otras mejoras planificadas:**
        * ⚡ **Streaming en vivo:** Ingesta vía Kafka + Redis para scoring en < 50 ms.
        * 🤖 **Copiloto Generativo:** Uso de SHAP + LLM para redactar borradores automáticos de reportes regulatorios (ROS) o actas de auditoría.
        """)
