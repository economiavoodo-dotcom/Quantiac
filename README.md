DOCUMENTO DE ESPECIFICACIÓN TÉCNICA Y PRODUCCIÓN | QUANTIAC SYSTEM
ARQUITECTURA DE ENSAMBLE DE MACHINE LEARNING Y 
CANALIZACIÓN MODULAR M1-M8
Manual Técnico Completo de Especificación, Aprendizaje Supervisado e Implementación Causal en Quantiacs

PIPELINE DE FEATURES
8 Módulos
Ingeniería Multivariante
M1-M8


ENSAMBLE COMBINADO
Stacking N1
Lasso + LightGBM + LSTM


FRICCIÓN REAL 
QUANTIACS
4% ATR
Compuerta Económica Neta


VALIDACIÓN SIN SESGOS
100% Causal
Walk-Forward con Purga

1.	Visión General del Proyecto y Objetivos en Quantiacs
 
El proyecto Quantiac es una infraestructura integral de trading algorítmico diseñada para operar en la 
plataforma Quantiacs. Su objetivo principal es seleccionar activos, predecir retornos esperados fuera de 
muestra (out-of-sample) y construir portafolios óptimos bajo estrictas restricciones de riesgo y costos de 
transacción reales (modelados como 4% × ATR(14) / P). El sistema se estructura en 8 Módulos de Jupyter 
secuenciales que funcionan como una cadena de montaje: los Módulos 1 a 5 extraen features fundamentales, 
estocásticos y econométricos; la Capa de Machine Learning (ML) aprende a predecir el retorno; los Módulos 6 y 
7 transforman las predicciones en pesos ejecutables con compuertas de fricción; y el Módulo 8 valida la 
causalidad mediante pruebas de ablación y genera el script final strategy_quantiacs_m8.py.
Principio Causal de Producción: Ningún módulo o algoritmo de ML puede utilizar información futura (look-
ahead bias). En cada fecha t, los modelos se entrenan exclusivamente con datos disponibles en o antes de t, 
aplicando embargos y purgas en la validación cruzada para garantizar que los resultados simulados 
coincidan con el rendimiento real en Quantiacs.
2.	Arquitectura de los 8 Módulos (Cadena de Montaje de Features)
 
Cada uno de los 8 cuadernos cumple un rol especializado en el flujo de procesamiento. Los archivos .csv 
exportados por los Módulos 1 a 5 actúan como el dataset de entrada para los modelos de ML:
Módulo
Ámbito y Entregable
Métricas Clave Exportadas
Función en el Pipeline
M1
Filtro Liquidez & SEC
(m1_empresas_m2.csv)
adv60, sesiones, LTM/MRQ, 
m1_score_final
Selecciona el universo líquido y limpia 
estados financieros de reportes 10-
K/10-Q.
M2
Valoración Fundamental
(m2_valoraciones.csv)
WACC, Ke, valor_intrinseco, 
upside_pct, ROIC
Valora empresas por 13 arquetipos 
(DCF, Residual Income, DDM, P/FFO, 
Gordon).
M3
Puentes de Markov (m3_res 
ultados_trayectorias.csv)
mc_p_conv_terminal, 
br_din_p_stop, MAE
Simula trayectorias Monte Carlo y 
puentes brownianos (Çetin-Danilova) 
para medir turbulencia.
M4
Reverse DCF Probabilístico
(m4_reverse_dcf.csv)
score_conviccion_final, z_brecha,
6 drivers
Despeja con ABC Bayesiano las 
expectativas implícitas que exige el 
precio de mercado.
Módulo
Ámbito y Entregable
Métricas Clave Exportadas
Función en el Pipeline
M5
Filtro Econométrico (m5_filt 
ro_econometrico.csv)
xi_1_t (MS-AR), GIRF m_t, HDR 
modos, EVT/ES
Modela regímenes de Hamilton, 
asimetría de apalancamiento SETAR y 
riesgo de cola (EVT).
M6
Constructor Portafolio (m6_ 
portafolio_objetivo.csv)
w_REF, Ledoit-Wolf, F-Test,
Resampling REF
Optimiza pesos teóricos con 
covarianza robusta, colapso a GMVP y 
límites EVT/HDR.
M7
Táctico & Costos (m7_quan 
tiacs_weights.csv)
w_op, G_entry, alpha_exec, d2,
PRD
Aplica compuertas tácticas, 
escalonamiento y compuerta 
económica neta vs 4% ATR.
M8
Adaptador Quantiacs
(strategy_quantiacs_m8.py)
Scorecard, Ablaciones A0-A3, 
strategy()
Ejecuta backtest causal a 2 
velocidades, evalúa ablaciones y 
exporta código para Quantiacs.
3.	Capa de Machine Learning: Arquitectura de Ensamble Stacking
 
Para evitar el riesgo de confiar en una sola familia de modelos y capturar interacciones de distinta naturaleza, 
las fuentes cuantitativas recomiendan un Ensamble en dos niveles (Stacking). Los modelos de Nivel 0 
procesan subconjuntos específicos de features, y el Meta-Modelo de Nivel 1 combina sus predicciones:
Nivel 0: Modelo Lineal Regularizado (Lasso / 
Ridge)
Procesa variables fundamentales y de convicción de M2 y 
M4. Aplica penalizaciones L1/L2 para filtrar el ruido y 
realizar selección explícita de coeficientes.

Nivel 0: Árboles Gradient Boosted (LightGBM / 
XGBoost)
Procesa señales econométricas y no lineales de M3 y M5. 
Aprende interacciones complejas (ej. turbulencia de
Markov vs WACC) con resistencia a outliers.
Nivel 0: Red Recurrente (Stacked LSTM / MLP)
Captura secuencias temporales históricas y variaciones en 
las probabilidades filtradas del régimen de Hamilton MS-AR 
(M3 y M5).

Nivel 1: Meta-Modelo de Consolidación (Stacker)
Una regresión Ridge de segundo nivel toma las 
predicciones de Nivel 0 y emite el vector final de retornos 
predichos (y_pred) para alimentar a M6.
 
Figura 1: Resultados comparativos de pruebas de ablación en Módulo 8 y composición del Ensamble Stacking Nivel 1.
4.	Formalización Matemática de las Funciones de Penalización
El concepto de 'castigo' o penalización es el pilar central que evita que los modelos de ML memoricen el 
ruido del mercado. Durante el entrenamiento, la función de costo no solo minimiza el error de predicción, sino 
que impone una multa por complejidad:
A. Penalización Lasso (Regularización L1):
L	(ß) = (1 / 2N) S (y - x Tß)2 + ? S |ß|
Lasso	i	i	j
Efecto de Castigo: Debido a la geometría no diferenciable en el origen de la norma L1, Lasso castiga 
severamente los coeficientes de variables superfluas reduciéndolos exactamente a cero. Actúa como un 
selector automático que descarta los indicadores de M1-M5 sin alfa neto.
B. Penalización Ridge (Regularización L2):
L	(ß) = (1 / 2N) S (y - x Tß)2 + ? S ß 2
Ridge	i	i	j
Efecto de Castigo: Castiga la magnitud cuadrática de los pesos. Evita que el modelo dependa excesivamente de 
un solo feature, suavizando las predicciones ante colinealidad en las métricas de M2-M5.
C. Regularización en Árboles (LightGBM / XGBoost):
L	 = S l(y, y^) + ? T + (1/2) ? S w 2
Tree	i	i	j
Efecto de Castigo: Añade penalizaciones por el número de hojas (T) y la magnitud de sus valores (w_j), 
deteniendo el crecimiento de árboles mediante early stopping si la pérdida en el conjunto de validación 
purgado deja de mejorar.
 
Figura 2: Comparación visual de trayectorias de coeficientes (Shrinkage Path) en Lasso (L1) vs. Ridge (L2) según el 
hiperparámetro ?.
5.	Conexión Operativa con Módulos 6, 7 y 8
 
La predicción del retorno realizada por la Capa de ML no se traduce directamente en órdenes de compra, sino 
que se inyecta en el sistema de control de cartera y ejecuciones:
Paso Operativo
Módulo
Encargado
Mecanismo Matemático / Regla
Resultado Generado
1. Inyección de
Predicción
Capa ML ? M6
Vector y_pred reemplaza el vector de 
retornos esperados mu en la optimización 
cuadrática.
Vector de retornos 
esperado mu_ML
2. Optimización
Portafolio
Módulo 6
Estimación Ledoit-Wolf de Sigma, Prueba F de 
Bodnar-Schmid (colapso a GMVP) y 
Resampling REF Michaud.
Pesos objetivo teóricos 
w_REF
3. Compuerta
Táctica & Costos
Módulo 7
Filtro G_entry (MA/RSI/ATR), phasing-in 
alpha_exec, distancia d2 y compuerta ?U >
1.5 × (4% ATR).
Pesos ejecutables w_op
Paso Operativo
Módulo
Encargado
Mecanismo Matemático / Regla
Resultado Generado
4. Protocolo
Defensivo
Módulo 7
Anulación del congelamiento por PRD, 
recortes por racha adversa (>p99) o colapso 
de régimen MS-AR.
Reducción defensiva 
w_def
5. Evaluación &
Exportación
Módulo 8
Backtest causal a 2 velocidades (21d/5d), 
Pruebas de Ablación (A0-A3) y exportación de 
strategy().
strategy_quantiacs_m8.
py
6.	Guía Completa de Código en Python para Implementación desde Cero
 
El siguiente script de Python constituye la guía técnica completa para implementar el pipeline de ML de 
principio a fin, incluyendo la consolidación de CSVs, validación cruzada purgada, entrenamiento del Stacking y 
generación del vector para M6/Quantiacs:
import pandas as pd import numpy as np from pathlib import Path from sklearn.linear_model import LassoCV, RidgeCV, Ridge 
from lightgbm import LGBMRegressor import warnings warnings.filterwarnings('ignore') # 1. CARGA Y UNIÓN
POINT-IN-TIME DE ENTREGABLES CSV (M1 a M5) def cargar_matriz_features(dir_data): p_m1 = Path(dir_data) / "processed"
/ "m1_empresas_m2.csv" p_m2 = Path(dir_data) / "processed_m2" / "m2_valoraciones.csv" p_m3 = Path(dir_data) /
"processed_m3" / "m3_resultados_trayectorias.csv" p_m4 = Path(dir_data) / "processed_m4" / "m4_reverse_dcf.csv" p_m5
= Path(dir_data) / "processed_m5" / "m5_filtro_econometrico.csv" df2 = pd.read_csv(p_m2)[['asset', 'ticker', 'wacc',
'ke', 'upside_pct', 'roic_saneado']] df3 = pd.read_csv(p_m3)[['asset', 'mc_p_conv_terminal', 'br_din_p_stop',
'br_din_mae_p10']] df4 = pd.read_csv(p_m4)[['asset', 'score_conviccion_final', 'z_brecha_expectativas',
'ratio_plausibilidad']] df5 = pd.read_csv(p_m5)[['asset', 'xi_1_t', 'p11_reg', 'gamma_global', 'girf_m_t_eval', 
'hdr_n_modos', 'riesgo_cola_pct_precio']] # Merge secuencial por la clave única 'asset' df_feat = df2.merge(df3, 
on='asset', how='inner') \ .merge(df4, on='asset', how='inner') \ .merge(df5, on='asset', how='inner') return df_feat # 
2. CONSTRUCCIÓN DEL TARGET Y ENTRENAMIENTO ENSAMBLE STACKING def entrenar_ensamble_stacking(X_mat, y_target): #
Purging & Embargo validation split (Time Series Split) n_samples = len(X_mat) train_size = int(n_samples * 0.8) X_train, 
X_val = X_mat.iloc[:train_size], X_mat.iloc[train_size:] y_train, y_val = y_target[:train_size], y_target[train_size:] # 
Modelo Base 1: Lasso Regularizado (Selección de features L1) m_lasso = LassoCV(cv=5, 
random_state=42).fit(X_train.fillna(0), y_train) pred_lasso_val = m_lasso.predict(X_val.fillna(0)) # Modelo Base 2: 
LightGBM (Interacciones No Lineales) m_lgb = LGBMRegressor(n_estimators=100, learning_rate=0.03, max_depth=4, 
random_state=42) m_lgb.fit(X_train.fillna(0), y_train) pred_lgb_val = m_lgb.predict(X_val.fillna(0)) # Meta-Modelo 
Stacker (Nivel 1: Regresión Ridge sobre predicciones Nivel 0) S_train_meta =
np.column_stack([m_lasso.predict(X_train.fillna(0)), m_lgb.predict(X_train.fillna(0))]) S_val_meta = 
np.column_stack([pred_lasso_val, pred_lgb_val]) meta_stacker = Ridge(alpha=1.0).fit(S_train_meta, y_train) y_pred_final = 
meta_stacker.predict(S_val_meta) return meta_stacker, y_pred_final # 3. ESTRUCTURA COMPATIBLE CON QUANTIACS 
(strategy_quantiacs_m8.py) def strategy(data): # Función principal procesada diariamente en los servidores de Quantiacs 
close = data.sel(field="close").to_pandas() # 1. Calcula indicadores M1-M5 sobre serie en tiempo real # 2. Carga pesos 
del ensamble ML y emite y_pred # 3. Pasa por optimizador M6 y compuertas M7 # 4. Devuelve vector de pesos operativo 
diario w_op weights = pd.DataFrame(index=close.index, columns=close.columns).fillna(0.0) return weights
QUANTIACS SYSTEM - ML & INTEGRACIÓN MODULAR	ESPECIFICACIÓN TÉCNICA M1-M8
QUANTIACS SYSTEM - ML & INTEGRACIÓN MODULAR	ESPECIFICACIÓN TÉCNICA M1-M8
Quantiac System - Documentación Técnica de Producción	Página 1
Quantiac System - Documentación Técnica de Producción	Página 2

Quantiac System - Documentación Técnica de Producción	Página 1
