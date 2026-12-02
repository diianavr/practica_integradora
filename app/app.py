import sqlite3
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Analítica de RR.HH. | GAB-2402",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def cargar_datos():
    conn = sqlite3.connect('sql/empresa_analitica.db')
    query = """
    SELECT 
        e.id_empleado, e.edad, c.nombre_ciudad AS ciudad, 
        d.nombre_departamento AS departamento, e.puesto, 
        e.nivel_educativo, e.anios_experiencia, e.modalidad_trabajo,
        e.salario_mensual, e.satisfaccion_laboral, e.evaluacion_desempeno,
        e.horas_capacitacion, e.rotacion
    FROM empleados e
    JOIN ciudades c ON e.id_ciudad = c.id_ciudad
    JOIN departamentos d ON e.id_departamento = d.id_departamento;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

@st.cache_resource
def cargar_modelo():
    return joblib.load('models/modelo_salario.joblib')

df = cargar_datos()
modelo = cargar_modelo()

st.sidebar.header("Filtros Globales")
deptos_sel = st.sidebar.multiselect(
    "Departamento:",
    options=sorted(df['departamento'].unique()),
    default=sorted(df['departamento'].unique())
)
ciudades_sel = st.sidebar.multiselect(
    "Ciudad:",
    options=sorted(df['ciudad'].unique()),
    default=sorted(df['ciudad'].unique())
)

df_filtrado = df[(df['departamento'].isin(deptos_sel)) & (df['ciudad'].isin(ciudades_sel))]

st.title("📊 Sistema de Analítica de Recursos Humanos")
st.markdown("Tablero ejecutivo y simulador salarial — **Práctica Integradora GAB-2402**")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Empleados", f"{len(df_filtrado)}")
col2.metric("Salario Promedio", f"${df_filtrado['salario_mensual'].mean():,.2f}")
col3.metric("Satisfacción Media", f"{df_filtrado['satisfaccion_laboral'].mean():.2f} / 5.0")
tasa_rotacion = (df_filtrado['rotacion'] == 'Sí').mean() * 100
col4.metric("Tasa de Rotación", f"{tasa_rotacion:.1f}%")

st.divider()

tab1, tab2, tab3 = st.tabs(["📈 Exploración Visual", "🤖 Simulador Salarial (ML)", "🗄️ Datos y SQL"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig_box = px.box(
            df_filtrado, x='departamento', y='salario_mensual', color='departamento',
            title="Distribución Salarial por Departamento"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            df_filtrado, x='anios_experiencia', y='salario_mensual',
            color='nivel_educativo', hover_data=['puesto', 'ciudad'],
            title="Experiencia vs. Salario Mensual"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    fig_bar = px.histogram(
        df_filtrado, x='modalidad_trabajo', color='rotacion', barmode='group',
        title="Conteo de Rotación por Modalidad de Trabajo"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("Estimador Inteligente de Salario Mensual")
    st.write("Ingresa el perfil del colaborador para estimar su compensación mensual con el modelo entrenado:")

    with st.form("form_prediccion"):
        f1, f2, f3 = st.columns(3)
        with f1:
            in_depto = st.selectbox("Departamento", sorted(df['departamento'].unique()))
            in_puesto = st.selectbox("Puesto", sorted(df[df['departamento'] == in_depto]['puesto'].unique()) if len(df[df['departamento'] == in_depto]) > 0 else sorted(df['puesto'].unique()))
            in_ciudad = st.selectbox("Ciudad", sorted(df['ciudad'].unique()))
        with f2:
            in_edu = st.selectbox("Nivel Educativo", ['Preparatoria', 'Técnico Superior', 'Licenciatura', 'Maestría', 'Doctorado'])
            in_mod = st.selectbox("Modalidad de Trabajo", sorted(df['modalidad_trabajo'].unique()))
            in_edad = st.slider("Edad", 18, 65, 30)
        with f3:
            in_exp = st.slider("Años de Experiencia", 0, 40, 5)
            in_desemp = st.slider("Evaluación de Desempeño", 50.0, 100.0, 85.0)
            in_cap = st.number_input("Horas de Capacitación", min_value=0, max_value=200, value=20)

        submit = st.form_submit_button("Calcular Salario Estimado")

    if submit:
        entrada = pd.DataFrame([{
            'edad': in_edad,
            'ciudad': in_ciudad,
            'departamento': in_depto,
            'puesto': in_puesto,
            'nivel_educativo': in_edu,
            'anios_experiencia': in_exp,
            'modalidad_trabajo': in_mod,
            'evaluacion_desempeno': in_desemp,
            'horas_capacitacion': in_cap
        }])
        prediccion = modelo.predict(entrada)[0]
        st.success(f"💰 **Salario Mensual Estimado:** ${prediccion:,.2f} MXN")

with tab3:
    st.subheader("Vista Previa de la Base de Datos Limpia (SQLite)")
    st.dataframe(df_filtrado, use_container_width=True)
