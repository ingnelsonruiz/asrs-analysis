# Modelo analítico de patrones de error humano en operaciones aeronáuticas (ASRS)

Repositorio del trabajo de grado de la Maestría en Ciencia de Datos y Analítica (UNAD) de **Cristhian Alexander Rodríguez Santanilla**: «Modelo analítico de patrones de error humano en operaciones aeronáuticas a partir de reportes voluntarios del ASRS y estrategias de mitigación para el contexto colombiano».

- Plataforma analítica (versión 2.1): https://asrs-analysis.vercel.app/ (archivo `index.html`). Replica las decisiones del flujo reproducible: separador `;` y conteo por reporte, corpus solo con narrativas, fusión de variables estructuradas y texto con k-means++ (50 reinicios, semilla 42), Índice de Complejidad del Reporte sin factores humanos (Tabla 19) y las 16 estrategias del Capítulo 7.
- Datos: `ASRS_DBOnline.csv` (1.003 reportes públicos y desidentificados por el ASRS).

## Estructura

```
ASRS_DBOnline.csv            datos de entrada
src/asrs_config.py           parámetros del Apéndice B (semilla global 42)
src/asrs_lib.py              biblioteca de funciones
src/asrs_verif.py            registro de la verificación contra la tesis
notebooks/01 … 07            flujo analítico (ver tabla)
tests/test_asrs.py           7 pruebas unitarias (pytest)
analisis_panel_expertos.py   análisis del panel (V de Aiken, W de Kendall, priorización)
reconstruccion_flujo.py      verificación de K y estabilidad por perfil en la fusión (Apéndice G)
data/panel_expertos_respuestas.csv   valoraciones anónimas del panel (formato largo)
results/  figures/           salidas
index.html                   plataforma analítica
```

## Notebooks y tablas que reproducen (Tabla D1)

| Notebook | Contenido | Tablas | Figuras |
|---|---|---|---|
| 01_preparacion_y_muestra | Integración, depuración, muestra | 2, 3, 4 | 1 |
| 02_eda_campos_multivaluados | Anomalías, detector, resultado, factores, fases | 5, 6, 7, 8 | 2 |
| 03_tfidf_lsa_k | TF-IDF, bigramas, LSA, número de grupos | 9, 10, 12, 13 | 3 |
| 04_bertopic | Embeddings por fragmentos, BERTopic, coherencia | 11 | — |
| 05_ablacion_y_perfiles | Ablación, perfiles, comparación, riesgo por perfil, K en la fusión | 14–18, G1 | 4, 5 |
| 06_indice_y_asociaciones | Índice, AUC, negación, asociaciones, Firth, potencia | 19–23, E1 | 6–8 |
| 07_panel_expertos | V de Aiken, W de Kendall | 28 y 29–33 | — |

## Ejecución

```bash
pip install -r requirements.txt
pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

## Reconstrucción y verificación

Los notebooks, la biblioteca y las pruebas de este repositorio son una **reconstrucción** del flujo a partir de los parámetros documentados en el Apéndice B de la tesis, porque los archivos de trabajo originales no se conservaron en el repositorio. Para que cualquier lector pueda comprobar la correspondencia, cada notebook compara sus cifras con las publicadas y las registra en `results/verificacion_contra_tesis.csv` como *exacta* (igual al valor publicado con su redondeo) o *aproximada*.

De **300 cifras verificadas, 200 se reproducen exactamente** (67 %):

| Notebook | Cifras | Exactas | Aproximadas |
|---|---|---|---|
| 01_preparacion_y_muestra | 24 | 23 | 1 |
| 02_eda_campos_multivaluados | 53 | 53 | 0 |
| 03_tfidf_lsa_k | 48 | 26 | 22 |
| 04_bertopic | 11 | 1 | 10 |
| 05_ablacion_y_perfiles | 51 | 9 | 42 |
| 06_indice_y_asociaciones | 104 | 79 | 25 |
| 07_panel_expertos | 9 | 9 | 0 |

Se reproducen exactamente, entre otras: la estructura y depuración del conjunto, todas las frecuencias de los Capítulos 2 y 3 (Tablas 5 a 8), la matriz TF-IDF (1.003 × 3.240) y los bigramas (Tabla 10), la varianza del LSA (20,7 %) y del bloque estructurado (155 categorías; 88,4 %), los cortes del índice (Tabla 19), el desenlace severo (119 y 240 reportes), los modelos de Fisher y Firth de la Tabla 23 y los umbrales de la V de Aiken (Tabla 28).

Las diferencias se concentran en tres puntos y no cambian ninguna conclusión de la tesis:

1. **Estabilidad por remuestreo (Tablas 12 y 14).** El protocolo exacto de las réplicas no está documentado; con 30 remuestreos con reposición y 50 reinicios, los ARI son entre 0,03 y 0,09 mayores que los publicados, pero se conserva el orden: la fusión 50/50 es la representación más estable de todas las evaluadas.
2. **Particiones de k-means (Tablas 13 y 15–18).** Los tamaños de los perfiles difieren en cinco reportes o menos; en la Tabla 13, la silueta difiere en menos de 0,001 y el índice de Davies-Bouldin en menos de 0,08; las proporciones por perfil cambian en menos de un punto porcentual.
3. **BERTopic (Tabla 11).** La fragmentación produce 2.506 fragmentos frente a 2.699 y HDBSCAN deja sin asignar el 35 % de los documentos (22 % en la tesis); la coherencia queda en el mismo rango que la línea base (C_v de 0,646 frente a 0,636 con K = 12), de modo que la conclusión se mantiene: los embeddings generales no aportan una ventaja clara y dejan una fracción importante de documentos sin tópico.

Además, unos pocos reportes con puntaje igual a un corte del índice cambian de nivel por redondeo de punto flotante, lo que mueve algunas razones de momios del ICR sin factores humanos (Tablas 22 y 23); la mayor diferencia es la de la fatiga (hasta 0,21), que tiene solo 44 reportes. La conclusión se mantiene: la carga de trabajo es el único factor significativo tras la corrección de Holm.

## Panel de expertos

`data/panel_expertos_respuestas.csv` contiene solo las valoraciones (escala 1 a 5) de los jueces codificados J1…Jn. Conforme al consentimiento informado, no se publican nombres, organizaciones ni la caracterización individual; la caracterización se reporta de forma agregada en la Tabla 29 de la tesis.
