<p align="center">
  <img src="static/logo_pronus.jpg" alt="Pronus Logo" width="220"/>
</p>

# 🛡️ Pronus AI Risk Engine | Detección de Anomalías Multi-Industria

Sistema unificado de inteligencia artificial diseñado para la detección preventiva de anomalías operativas y transaccionales en los sectores **Financiero** y **Retail**, incorporando métricas de explicabilidad (XAI), respaldo matemático auditado y simulación en tiempo real.

> **🌐 Demo Interactiva en Vivo:** https://anomappia.streamlit.app/

---

## 🎯 Enfoque y Arquitectura de Solución

En entornos regulados y de alta transaccionalidad, un modelo de "caja negra" no es suficiente. Esta solución desacopla el **núcleo matemático de detección** de las **reglas de negocio y tipologías de riesgo de cada industria**, permitiendo escalar a nuevos verticales modificando únicamente el esquema de variables (*features*).

### 1. Motor de Inteligencia Artificial (`Isolation Forest`)
* **Aprendizaje No Supervisado:** Utiliza el algoritmo *Isolation Forest* (`scikit-learn`) para aislar observaciones atípicas en espacios multidimensionales mediante particionamiento recursivo (*iTrees*), sin depender de grandes históricos previamente etiquetados.
* **Calibración de Risk Score (1 - 99):** Transforma la función de decisión nativa del modelo mediante reescalado lineal Min-Max para priorizar operativamente las alertas críticas.

### 2. Capa de Explicabilidad Regulatoria y Operativa (XAI)
* Cada alerta generada incluye un diagnóstico automático basado en desviación estadística (**Z-Score**), identificando exactamente qué variable rompió el comportamiento histórico del cliente o punto de venta y comparándola contra su promedio habitual.
* Incluye dentro de la interfaz una sección dedicada a la **Arquitectura Matemática y Lógica de Riesgo**, adaptada dinámicamente al contexto de cumplimiento financiero o auditoría retail.

---

## 🏭 Módulos Implementados

| Módulo | Caso de Uso Principal | Variables Monitoreadas (*Features*) |
| :--- | :--- | :--- |
| **🏦 Sector Financiero** | Prevención de fraude y lavado de activos (**SARLAFT / Pagos Inmediatos**), detección de *smurfing* (pitufeo) y saltos geográficos imposibles. | • Monto de la transacción (COP)<br>• Frecuencia transaccional (última hora)<br>• Hora del día<br>• Distancia desde ubicación habitual (Km) |
| **🛒 Sector Retail** | Control de **pérdida desconocida**, abuso de descuentos en caja, anulaciones sospechosas y merma de inventario en Punto de Venta (POS). | • Valor del ticket POS (COP)<br>• Porcentaje de descuento aplicado<br>• Anulaciones por cajero en el turno<br>• Descuadre de inventario (unidades) |

---

## ⚡ Funcionalidades Destacadas
* **Simulador en Tiempo Real:** Permite inyectar transacciones o tickets personalizados desde el panel lateral (`FIN-LIVE` / `RET-LIVE`) para evaluar la recalibración del modelo al instante.
* **Control de Sensibilidad Dinámico:** Ajuste en vivo del umbral de contaminación para equilibrar falsos positivos frente a detección estricta.
* **Visualización y Cola Auditada:** Mapa de dispersión interactivo (Plotly) junto con una tabla de alertas priorizadas por nivel de riesgo y causa raíz.

---

## 📁 Estructura del Proyecto

```text
AnomappIA/
├── app.py              # Aplicación principal, generación sintética, motor IA e interfaz
├── requirements.txt    # Dependencias del proyecto
├── README.md           # Documentación técnica y de negocio
└── static/
    └── logo_pronus.jpg # Identidad visual
```

---

## 🚀 Instalación y Ejecución Local

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/juandbarragan/AnomAppIA
   cd AnomappIA
   ```

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ejecutar la aplicación:**
   ```bash
   streamlit run app.py
   ```

## 🚀 Roadmap y Posibles Mejoras (Evolución a Producción)

Para llevar este prototipo a un entorno productivo de alta escala, se plantean las siguientes evoluciones arquitectónicas:

* **1. Aprendizaje Activo con *Human-in-the-Loop* (Zona Gris 65 – 85):**
  * Actualmente, el motor opera de forma no supervisada. Como siguiente fase, las alertas con **Risk Score entre 65 y 85** (zona de incertidumbre) se enrutarán a una cola de revisión donde el analista de cumplimiento o auditor etiquetará el caso como *"Fraude/Anomalía Confirmada"* o *"Falso Positivo"*.
  * Este *feedback* continuo permitirá construir un dataset etiquetado de alta calidad para entrenar modelos supervisados o híbridos (ej. *XGBoost* + *Isolation Forest*), reduciendo progresivamente los falsos positivos.
* **2. Procesamiento en Tiempo Real (*Event-Driven Architecture*):**
  * Migrar la ingesta por lotes hacia un bus de eventos (Apache Kafka / AWS Kinesis) conectado a un motor de *features* en memoria (Redis) para evaluar reglas de velocidad transaccional en milisegundos.
* **3. Explicabilidad Avanzada con SHAP + LLM:**
  * Complementar el diagnóstico estadístico actual (*Z-Score*) con valores **SHAP** (*SHapley Additive exPlanations*) conectados a un LLM para redactar automáticamente el borrador del Reporte de Operación Sospechosa (ROS) o el acta de auditoría en tienda.
