import joblib

# Cargar modelo
modelo_cargado = joblib.load(r'C:\Users\ezelo\Dropbox\Facu\Experiencia data science\models\modelo_final.joblib')

# Cargar características
feature_cols_cargadas = joblib.load(r'C:\Users\ezelo\Dropbox\Facu\Experiencia data science\models\feature_cols.joblib')

# Usar para predicciones
X_nuevo = datos_nuevo[feature_cols_cargadas]
predicciones = modelo_cargado.predict(X_nuevo)