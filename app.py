# ==============================================================================
# DASHBOARD: EFICIENCIA DE LA VIGILANCIA FISCAL (SAT) + RECOMENDACIONES CON GROQ
# Categoria: Economia | Fuente: datos.gob.mx (SAT - Vigilancia de obligaciones)
# ==============================================================================

import math

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="Eficiencia de Vigilancia Fiscal", page_icon="🏛️", layout="wide")

MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]
ETIQUETAS = {
    "p_correo": "Correo electrónico",
    "p_requerimientos": "Requerimientos",
    "p_buzon": "Buzón tributario",
    "p_sms": "Mensajes SMS",
    "p_req_entidades": "Requerimientos a entidades",
    "p_profunda": "Vigilancia profunda",
    "actos_millones": "Total de actos",
    "mes_num": "Mes",
}


@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo_eficiencia.pkl")


@st.cache_data
def cargar_historico():
    try:
        return pd.read_csv("datos_modelo.csv", parse_dates=["fecha"])
    except Exception:
        return None


try:
    paquete = cargar_paquete()
except FileNotFoundError:
    st.error("No se encontró 'modelo_eficiencia.pkl'. Ejecuta primero entrenar.py.")
    st.stop()

modelo, FEATURES, umbral = paquete["modelo"], paquete["features"], paquete["umbral"]
defaults = paquete["defaults"]


def piso(x):
    """Redondea hacia abajo a 0.5 para que los porcentajes por defecto nunca sumen más de 100."""
    return math.floor(x * 100 * 2) / 2


# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
st.title("🏛️ Eficiencia de la Vigilancia de Obligaciones Fiscales")
st.write(
    "Sistema híbrido con datos abiertos del **SAT** (datos.gob.mx, categoría Economía): "
    "**Machine Learning** estima si la mezcla de canales de un mes es eficiente "
    "(recauda más que la mediana por cada acto) y **Groq** redacta recomendaciones estratégicas y de impacto social."
)

# ----------------------------------------------------------------------------
# Controles
# ----------------------------------------------------------------------------
st.sidebar.header("Escenario mensual")
st.sidebar.caption("Valores iniciales: promedio de los últimos 12 meses del dataset.")
mes_nombre = st.sidebar.selectbox("Mes", MESES, index=8, key="mes")
actos_m = st.sidebar.slider("Total de actos (millones)", 0.3, 16.0,
                            round(defaults["actos_millones"], 1), 0.1, key="actos")
st.sidebar.markdown("**Mezcla de canales (% de los actos)**")
p_correo = st.sidebar.slider("Correo electrónico", 0.0, 100.0, piso(defaults["p_correo"]), 0.5, key="correo")
p_buzon = st.sidebar.slider("Buzón tributario", 0.0, 60.0, piso(defaults["p_buzon"]), 0.5, key="buzon")
p_prof = st.sidebar.slider("Vigilancia profunda", 0.0, 80.0, piso(defaults["p_profunda"]), 0.5, key="profunda")
p_sms = st.sidebar.slider("Mensajes SMS", 0.0, 30.0, piso(defaults["p_sms"]), 0.5, key="sms")
p_req = st.sidebar.slider("Requerimientos", 0.0, 20.0, piso(defaults["p_requerimientos"]), 0.5, key="req")
p_ent = st.sidebar.slider("Requerimientos a entidades", 0.0, 10.0, piso(defaults["p_req_entidades"]), 0.5, key="ent")

suma = p_correo + p_buzon + p_prof + p_sms + p_req + p_ent
otros = 100 - suma

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total de actos", f"{actos_m:.1f} M")
col2.metric("Canales digitales", f"{p_correo + p_buzon + p_sms:.1f} %", help="Correo + buzón tributario + SMS")
col3.metric("Vigilancia profunda", f"{p_prof:.1f} %")
col4.metric("Otros canales", f"{max(otros, 0):.1f} %", help="Cartas, telemensajes, bloqueo de CSD, etc.")

# ----------------------------------------------------------------------------
# Predicción
# ----------------------------------------------------------------------------
if st.button("Evaluar escenario", type="primary"):
    st.session_state["evaluado"] = True

if st.session_state.get("evaluado"):
    if suma > 100:
        st.error(f"Los porcentajes suman {suma:.1f}%. Reduce algún canal para que no superen 100%.")
        st.stop()

    entrada = pd.DataFrame([{
        "p_correo": p_correo / 100, "p_requerimientos": p_req / 100, "p_buzon": p_buzon / 100,
        "p_sms": p_sms / 100, "p_req_entidades": p_ent / 100, "p_profunda": p_prof / 100,
        "actos_millones": actos_m, "mes_num": MESES.index(mes_nombre) + 1,
    }])[FEATURES]

    clase = int(modelo.predict(entrada)[0])
    proba = modelo.predict_proba(entrada)[0]
    p_clase = proba[list(modelo.classes_).index(clase)] * 100
    p_alta = proba[list(modelo.classes_).index(1)] * 100

    st.subheader("📊 Diagnóstico del modelo")
    if clase == 1:
        st.success(f"**Eficiencia ALTA** — probabilidad: {p_clase:.1f}%")
        diagnostico = "EFICIENCIA ALTA (recauda más que la mediana histórica por cada acto)"
    else:
        st.warning(f"**Eficiencia BAJA** — probabilidad: {p_clase:.1f}%")
        diagnostico = "EFICIENCIA BAJA (recauda menos que la mediana histórica por cada acto)"
    st.progress(int(round(p_alta)), text=f"Probabilidad de eficiencia alta: {p_alta:.1f}%")

    # ---------------- Gráficas ----------------
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Mezcla del escenario vs. meses eficientes e ineficientes**")
        llaves = ["p_correo", "p_buzon", "p_profunda", "p_sms", "p_requerimientos", "p_req_entidades"]
        comparativo = pd.DataFrame({
            "Tu escenario": [entrada.iloc[0][k] * 100 for k in llaves],
            "Promedio meses eficientes": [paquete["perfil_alta"][k] * 100 for k in llaves],
            "Promedio meses ineficientes": [paquete["perfil_baja"][k] * 100 for k in llaves],
        }, index=[ETIQUETAS[k] for k in llaves])
        st.bar_chart(comparativo)
    with g2:
        st.markdown("**Qué variables pesan más en el modelo**")
        imp = pd.Series({ETIQUETAS[k]: v for k, v in paquete["importancias"].items()}).sort_values(ascending=False)
        st.bar_chart(imp)

    historico = cargar_historico()
    if historico is not None:
        st.markdown("**Eficiencia mensual histórica** (recaudación por cada mil actos)")
        serie = historico.set_index("fecha")[["eficiencia"]].rename(columns={"eficiencia": "Eficiencia"})
        serie["Umbral (mediana)"] = umbral
        st.line_chart(serie)

    # ---------------- Groq ----------------
    st.subheader("🤖 Recomendaciones estratégicas y de impacto social (Groq)")

    perfil_a, perfil_b = paquete["perfil_alta"], paquete["perfil_baja"]
    prompt_usuario = f"""Un modelo de Machine Learning analizó un escenario mensual de vigilancia de obligaciones fiscales del SAT (México).

ESCENARIO ({mes_nombre}):
- Total de actos: {actos_m:.1f} millones
- Correo electrónico: {p_correo:.1f}% | Buzón tributario: {p_buzon:.1f}% | Vigilancia profunda: {p_prof:.1f}%
- SMS: {p_sms:.1f}% | Requerimientos: {p_req:.1f}% | Requerimientos a entidades: {p_ent:.1f}% | Otros: {max(otros, 0):.1f}%

DIAGNÓSTICO: {diagnostico}. Probabilidad de eficiencia alta: {p_alta:.1f}%.

REFERENCIA HISTÓRICA (promedios 2012-2026):
- Meses eficientes: correo {perfil_a['p_correo']*100:.0f}%, buzón {perfil_a['p_buzon']*100:.0f}%, vigilancia profunda {perfil_a['p_profunda']*100:.0f}%
- Meses ineficientes: correo {perfil_b['p_correo']*100:.0f}%, buzón {perfil_b['p_buzon']*100:.0f}%, vigilancia profunda {perfil_b['p_profunda']*100:.0f}%

Redacta en español y en Markdown, de forma breve:
1. **Diagnóstico**: interpreta el resultado con los datos de arriba.
2. **Estrategia recomendada (3 acciones)**: ajustes concretos a la mezcla de canales para la autoridad fiscal.
3. **Impacto social**: efectos en personas contribuyentes, micro y pequeñas empresas y en la equidad (carga para quien ya cumple, claridad de la comunicación, acceso digital).
4. **Límites**: recuerda que es una relación estadística sobre datos mensuales agregados, no una relación causal.
No inventes cifras que no aparezcan arriba."""

    try:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = "gsk_TU_API_KEY_LOCAL_AQUI"
        client = Groq(api_key=api_key)

        with st.spinner("Generando recomendaciones con Groq..."):
            excluir = ["whisper", "guard", "tts", "playai", "embed", "orpheus"]
            activos = [m.id for m in client.models.list().data
                       if not any(x in m.id.lower() for x in excluir)]
            modelo_groq = next(
                (m for pref in ("llama", "gpt-oss") for m in activos if pref in m.lower()),
                activos[0],
            )
            respuesta = client.chat.completions.create(
                model=modelo_groq,
                messages=[
                    {"role": "system", "content": "Eres un analista de política fiscal y economía pública en México, "
                                                  "con enfoque en equidad y claridad para el contribuyente."},
                    {"role": "user", "content": prompt_usuario},
                ],
                temperature=0.4,
                max_tokens=2048,
            )
        st.caption(f"Modelo utilizado: {modelo_groq}")
        st.markdown(respuesta.choices[0].message.content)
    except Exception as e:
        st.warning("No se pudieron generar las recomendaciones con Groq. "
                   f"El diagnóstico del modelo sigue siendo válido. Detalle: {e}")

# ----------------------------------------------------------------------------
# Transparencia
# ----------------------------------------------------------------------------
with st.expander("ℹ️ Datos, validación y límites del modelo"):
    st.markdown(
        f"""
- **Fuente:** datos.gob.mx, categoría Economía, SAT, conjunto *Vigilancia de obligaciones* (actos por canal y recaudación por canal, mensual).
- **Datos:** {paquete['n_meses']} meses ({paquete['periodo']}).
- **Variable objetivo:** eficiencia = recaudación por cada mil actos; es *alta* si supera la mediana histórica ({umbral:.2f}).
- **Precisión (80/20 aleatorio):** {paquete['precision']*100:.1f}% · **Validación cruzada:** {paquete['cv']*100:.1f}%.
- **Límite importante:** al entrenar con 2012-2023 y probar con 2024-2026 el modelo acierta {paquete['acc_temporal']*100:.1f}%,
  igual que responder siempre lo mismo ({paquete['base_temporal']*100:.1f}%). Por eso describe la **relación entre canales y eficiencia**,
  pero **no debe usarse para pronosticar** meses futuros. Es una asociación, no una prueba de causalidad.
"""
    )
