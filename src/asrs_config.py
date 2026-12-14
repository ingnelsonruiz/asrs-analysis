"""Configuración del flujo analítico (Apéndice B de la tesis). Todas las semillas en un solo lugar."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RUTA_DATOS = RAIZ / "ASRS_DBOnline.csv"
RUTA_RESULTADOS = RAIZ / "results"
RUTA_FIGURAS = RAIZ / "figures"

SEMILLA = 42
SEPARADOR_MULTIVALOR = ";"          # la barra «/» forma parte del nombre de la categoría

# Corpus: narrativas de los reportantes 1 y 2 (sin sinopsis ni callback)
CAMPOS_TEXTO = ["Report 1.Narrative", "Report 2.Narrative"]
# Campos reservados como criterio externo: nunca son insumo de agrupamiento
CRITERIOS_EXTERNOS = ["Primary Problem", "Result"]

# Tokenización: longitud mínima y tres estratos de palabras vacías
LONGITUD_MINIMA = 3
DOMINIO_SIN_DISCRIMINACION = {"aircraft", "flight", "pilot", "captain", "crew", "officer", "plane",
                              "airplane", "captains", "crews", "flights"}
PATRON_MARCADORES = r"z{2,}\w*|x{2,}\w*"     # marcadores de desidentificación del ASRS (ZZZ, XXX…)

# TF-IDF y LSA
TFIDF_MIN_DF = 5
TFIDF_MAX_DF = 0.60
LSA_COMPONENTES = 50

# Bloque estructurado de la fusión
CAMPOS_ESTRUCTURADOS = ["flight phase", "anomaly", "detector", "human factors", "function",
                        "aircraft operator", "operating under far part", "reporter organization"]
SVD_ESTRUCTURADO = 50
PESO_ESTRUCTURADO = 0.5

# k-means y estabilidad
K = 6
REINICIOS = 50
REPLICAS_ESTABILIDAD = 30

# Factores humanos analizados (diez)
FACTORES_HUMANOS = {
    "Situational Awareness": "Conciencia situacional",
    "Communication Breakdown": "Ruptura de la comunicación",
    "Confusion": "Confusión",
    "Workload": "Carga de trabajo",
    "Troubleshooting": "Diagnóstico de fallas",
    "Distraction": "Distracción",
    "Time Pressure": "Presión temporal",
    "Human-Machine Interface": "Interfaz humano-máquina",
    "Training / Qualification": "Formación y calificación",
    "Fatigue": "Fatiga",
}

# Fases
FASES_CRITICAS = ["Takeoff / Launch", "Initial Climb", "Climb", "Initial Approach", "Final Approach",
                  "Landing", "Descent", "Go Around"]
FASES_TIERRA = ["Parked", "Taxi"]
FASES_VUELO = ["Cruise", "Takeoff / Launch", "Initial Climb", "Climb", "Initial Approach",
               "Final Approach", "Landing", "Descent"]

# Severidad léxica (Tabla 21) y negación tipo NegEx (ventana de tres palabras)
FAMILIAS_SEVERIDAD = {
    "Colisión": r"collision|collid",
    "Impacto": r"\bimpact",
    "Emergencia": r"\bemergenc",
    "Incursión": r"\bincursion",
    "Pérdida de control": r"\bloss of control",
    "Incendio (fire)": r"\bfire\b",
    "Humo": r"\bsmoke",
    "Entrada en pérdida (stall)": r"\bstall",
    "Sistema anticolisión (TCAS)": r"\btcas|resolution advisory",
}
NEGADORES = {"no", "not", "without", "never", "negative", "none", "nor", "neither", "nothing", "denied"}
VENTANA_NEGACION = 3

# Índice de Complejidad del Reporte (Tabla 19)
PESOS_ICR = {"anomalias": 0.35, "factores": 0.30, "fase": 0.15, "severidad": 0.20}
# Variante sin factores humanos: pesos re-normalizados exactos (0,50; 0,21; 0,29 redondeados)
PESOS_ICR_SIN_FH = {k: v / (1 - PESOS_ICR["factores"]) for k, v in PESOS_ICR.items() if k != "factores"}
CORTES_PERCENTILES = (50, 80, 95)
REPLICAS_AUC = 2000
REPLICAS_AUC_COMPONENTES = 500

# Desenlace severo (Apéndice E)
RESULT_ESTRICTO = ["Aircraft Aircraft Damaged", "General Evacuated", "General Physical Injury / Incapacitation",
                   "Flight Crew Landed in Emergency Condition", "Flight Crew Inflight Shutdown",
                   "Flight Crew Rejected Takeoff"]
RESULT_AMPLIO_ADICIONAL = ["Flight Crew Took Evasive Action"]

# Contrastes
ALFA = 0.05
SIMULACIONES_POTENCIA = 1500

# BERTopic
BERTOPIC_MODELO = "all-mpnet-base-v2"
BERTOPIC_PIEZAS_FRAGMENTO = 250
BERTOPIC_UMAP_COMPONENTES = 5
BERTOPIC_MIN_CLUSTER = 15
BERTOPIC_SEMILLAS = [42, 7, 123, 2024, 31415]
