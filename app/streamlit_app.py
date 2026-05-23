import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configuración de la página
st.set_page_config(
    page_title="Simulador de Ventas Noviembre 2025",
    layout="wide",
    page_icon="📈"
)

# Paleta de colores
PRIMARY_COLOR = "#667eea"
SECONDARY_COLOR = "#764ba2"
ACCENT_COLOR = "#f093fb"

# Función para cargar datos y modelo
@st.cache_data
def load_data_and_model():
    try:
        df = pd.read_csv(r'../data/processed/inferencia_df_transformado.csv')
        df['fecha'] = pd.to_datetime(df['fecha'])
        df_hist = pd.read_csv(r'../data/raw/entrenamiento/ventas.csv')
        df_hist['fecha'] = pd.to_datetime(df_hist['fecha'])
        model = joblib.load(r'../models/modelo_final.joblib')
        return df, df_hist, model
    except Exception as e:
        st.error(f"Error al cargar datos o modelo: {e}")
        return None, None, None

# Función para calcular lags iniciales desde datos históricos
def get_initial_lags(df_hist, producto, fecha_inicio='2025-11-01'):
    df_prod_hist = df_hist[df_hist['nombre'] == producto].copy()
    df_prod_hist = df_prod_hist[df_prod_hist['fecha'] < fecha_inicio].sort_values('fecha').tail(7)
    lags = df_prod_hist['unidades_vendidas'].tolist()
    while len(lags) < 7:
        lags.insert(0, 0)  # Rellenar con 0 si no hay suficientes datos
    return lags[::-1]  # lag1 es el más reciente

# Función para calcular lags recursivamente
def calculate_recursive_predictions(df_product, df_hist, model, descuento_pct, competencia_scenario):
    # Copiar el dataframe
    df = df_product.copy().sort_values('fecha').reset_index(drop=True)
    
    # Recalcular precios según controles
    df['precio_venta'] = df['precio_base'] * (1 - descuento_pct / 100)
    if competencia_scenario == "Competencia -5%":
        df['Amazon'] *= 0.95
        df['Decathlon'] *= 0.95
        df['Deporvillage'] *= 0.95
    elif competencia_scenario == "Competencia +5%":
        df['Amazon'] *= 1.05
        df['Decathlon'] *= 1.05
        df['Deporvillage'] *= 1.05
    
    # Recalcular precio_competencia como promedio
    df['precio_competencia'] = df[['Amazon', 'Decathlon', 'Deporvillage']].mean(axis=1)
    df['descuento_porcentaje'] = ((df['precio_base'] - df['precio_venta']) / df['precio_base']) * 100
    df['ratio_precio'] = df['precio_venta'] / df['precio_competencia']
    
    # Obtener lags iniciales
    producto = df['nombre'].iloc[0]
    initial_lags = get_initial_lags(df_hist, producto)
    
    predictions = []
    
    for i in range(len(df)):
        if i == 0:
            # Día 1: usar lags iniciales
            df.loc[i, 'lag1_unidades_vendidas'] = initial_lags[0]
            df.loc[i, 'lag2_unidades_vendidas'] = initial_lags[1]
            df.loc[i, 'lag3_unidades_vendidas'] = initial_lags[2]
            df.loc[i, 'lag4_unidades_vendidas'] = initial_lags[3]
            df.loc[i, 'lag5_unidades_vendidas'] = initial_lags[4]
            df.loc[i, 'lag6_unidades_vendidas'] = initial_lags[5]
            df.loc[i, 'lag7_unidades_vendidas'] = initial_lags[6]
            df.loc[i, 'media_movil_7_unidades_vendidas'] = np.mean(initial_lags)
        else:
            # Actualizar lags con predicciones previas
            predictions_list = predictions[-7:] if len(predictions) >= 7 else predictions + [0] * (7 - len(predictions))
            df.loc[i, 'lag1_unidades_vendidas'] = predictions[-1] if predictions else 0
            df.loc[i, 'lag2_unidades_vendidas'] = predictions_list[-2] if len(predictions_list) >= 2 else 0
            df.loc[i, 'lag3_unidades_vendidas'] = predictions_list[-3] if len(predictions_list) >= 3 else 0
            df.loc[i, 'lag4_unidades_vendidas'] = predictions_list[-4] if len(predictions_list) >= 4 else 0
            df.loc[i, 'lag5_unidades_vendidas'] = predictions_list[-5] if len(predictions_list) >= 5 else 0
            df.loc[i, 'lag6_unidades_vendidas'] = predictions_list[-6] if len(predictions_list) >= 6 else 0
            df.loc[i, 'lag7_unidades_vendidas'] = predictions_list[-7] if len(predictions_list) >= 7 else 0
            df.loc[i, 'media_movil_7_unidades_vendidas'] = np.mean(predictions_list)
        
        # Preparar features para predicción
        features = df.loc[[i], model.feature_names_in_]
        
        # Predecir
        pred = model.predict(features)[0]
        predictions.append(pred)
        df.loc[i, 'unidades_vendidas'] = pred
        df.loc[i, 'ingresos'] = pred * df.loc[i, 'precio_venta']
    
    return df

# Función para comparar escenarios
def compare_scenarios(df_product, df_hist, model, descuento_pct):
    scenarios = ["Actual (0%)", "Competencia -5%", "Competencia +5%"]
    results = {}
    
    for scenario in scenarios:
        df_scenario = calculate_recursive_predictions(df_product, df_hist, model, descuento_pct, scenario)
        total_unidades = df_scenario['unidades_vendidas'].sum()
        total_ingresos = df_scenario['ingresos'].sum()
        results[scenario] = {'unidades': total_unidades, 'ingresos': total_ingresos}
    
    return results

# Cargar datos
df, df_hist, model = load_data_and_model()
if df is None or df_hist is None or model is None:
    st.stop()

# Sidebar
st.sidebar.title("🎛️ Controles de Simulación")
st.sidebar.markdown("---")

# Selector de producto
productos = df['nombre'].unique()
producto_seleccionado = st.sidebar.selectbox(
    "Selecciona un producto:",
    productos,
    help="Elige el producto para simular sus ventas en noviembre 2025"
)

# Slider de descuento
descuento = st.sidebar.slider(
    "Ajuste de descuento (%):",
    min_value=-50,
    max_value=50,
    value=0,
    step=5,
    help="Ajusta el porcentaje de descuento sobre el precio base"
)

# Selector de escenario competencia
escenario_competencia = st.sidebar.radio(
    "Escenario de competencia:",
    ["Actual (0%)", "Competencia -5%", "Competencia +5%"],
    help="Simula cambios en los precios de la competencia"
)

# Botón de simulación
if st.sidebar.button("🚀 Simular Ventas", type="primary", use_container_width=True):
    with st.spinner("Calculando predicciones recursivas..."):
        # Filtrar por producto
        df_product = df[df['nombre'] == producto_seleccionado].copy()
        
        # Calcular predicciones
        df_pred = calculate_recursive_predictions(df_product, df_hist, model, descuento, escenario_competencia)
        
        # Comparar escenarios
        comparativa = compare_scenarios(df_product, df_hist, model, descuento)
        
        # Guardar en session_state
        st.session_state['df_pred'] = df_pred
        st.session_state['comparativa'] = comparativa
        st.session_state['producto'] = producto_seleccionado
        st.session_state['descuento'] = descuento
        st.session_state['escenario'] = escenario_competencia

# Zona principal
st.title("📊 Dashboard de Simulación de Ventas - Noviembre 2025")
st.markdown("---")

if 'df_pred' in st.session_state:
    df_pred = st.session_state['df_pred']
    comparativa = st.session_state['comparativa']
    producto = st.session_state['producto']
    descuento_pct = st.session_state['descuento']
    escenario = st.session_state['escenario']
    
    # Header
    st.header(f"🎯 Simulación para: {producto}")
    st.markdown(f"**Descuento aplicado:** {descuento_pct}% | **Escenario competencia:** {escenario}")
    st.markdown("---")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    total_unidades = df_pred['unidades_vendidas'].sum()
    total_ingresos = df_pred['ingresos'].sum()
    precio_promedio = df_pred['precio_venta'].mean()
    descuento_promedio = df_pred['descuento_porcentaje'].mean()
    
    with col1:
        st.metric("📦 Unidades Totales Proyectadas", f"{total_unidades:,.0f}")
    
    with col2:
        st.metric("💰 Ingresos Proyectados", f"€{total_ingresos:,.2f}")
    
    with col3:
        st.metric("🏷️ Precio Promedio de Venta", f"€{precio_promedio:.2f}")
    
    with col4:
        st.metric("🔥 Descuento Promedio", f"{descuento_promedio:.1f}%")
    
    st.markdown("---")
    
    # Gráfico de predicción diaria
    st.subheader("📈 Predicción Diaria de Ventas")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=df_pred, x='dia_mes', y='unidades_vendidas', ax=ax, color=PRIMARY_COLOR, linewidth=2)
    
    # Marcar Black Friday
    bf_day = 28
    bf_pred = df_pred[df_pred['dia_mes'] == bf_day]['unidades_vendidas'].values[0]
    ax.axvline(x=bf_day, color=ACCENT_COLOR, linestyle='--', linewidth=2, alpha=0.7)
    ax.scatter(bf_day, bf_pred, color='red', s=100, zorder=5)
    ax.annotate('Black Friday', xy=(bf_day, bf_pred), xytext=(bf_day-2, bf_pred + df_pred['unidades_vendidas'].max() * 0.1),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=12, color='red')
    
    ax.set_ylim(bottom=0, top=df_pred['unidades_vendidas'].max() * 1.2)
    ax.set_title("Unidades Vendidas Predichas - Noviembre 2025", fontsize=14, fontweight='bold')
    ax.set_xlabel("Día del Mes", fontsize=10)
    ax.set_ylabel("Unidades Vendidas", fontsize=10)
    ax.grid(True, alpha=0.3)
    sns.despine()
    
    st.pyplot(fig)
    st.markdown("---")
    
    # Tabla detallada
    with st.expander("📋 Detalles Diarios (haz clic para expandir)", expanded=False):
        df_table = df_pred[['fecha', 'dia_semana_es', 'precio_venta', 'precio_competencia', 'descuento_porcentaje', 'unidades_vendidas', 'ingresos']].copy()
        df_table['fecha'] = df_table['fecha'].dt.strftime('%d/%m/%Y')
        df_table['precio_venta'] = df_table['precio_venta'].map('€{:.2f}'.format)
        df_table['precio_competencia'] = df_table['precio_competencia'].map('€{:.2f}'.format)
        df_table['descuento_porcentaje'] = df_table['descuento_porcentaje'].map('{:.1f}%'.format)
        df_table['unidades_vendidas'] = df_table['unidades_vendidas'].map('{:.0f}'.format)
        df_table['ingresos'] = df_table['ingresos'].map('€{:.2f}'.format)
        
        # Destacar Black Friday
        def highlight_bf(row):
            return ['background-color: #ffeaa7' if row['fecha'] == '28/11/2025' else '' for _ in row]
        
        st.dataframe(df_table.style.apply(highlight_bf, axis=1), use_container_width=True)
    st.markdown("---")
    
    # Comparativa de escenarios
    with st.expander("🔄 Comparativa de Escenarios de Competencia (haz clic para expandir)", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        for i, (scenario, data) in enumerate(comparativa.items()):
            with [col1, col2, col3][i]:
                st.metric(f"{scenario}", f"{data['unidades']:,.0f} unidades", f"€{data['ingresos']:,.2f}")
    
else:
    st.info("👈 Selecciona un producto y ajusta los controles en la barra lateral, luego presiona 'Simular Ventas' para ver los resultados.")

# Footer
st.markdown("---")
st.markdown("💡 **Nota:** Las predicciones son simulaciones basadas en el modelo ML entrenado. Los lags se calculan recursivamente día por día, inicializados con datos históricos de octubre.")
