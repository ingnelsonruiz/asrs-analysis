#!/usr/bin/env python3
"""
Análisis del panel de expertos — apartado 7.4 / Apéndice F (notebook 07 del repositorio).

Calcula, con las respuestas reales del panel:
  * Caracterización agregada de los jueces (sin datos individuales).
  * V de Aiken por ítem y criterio, con intervalo de confianza del 95 % por el método
    de puntuación de Penfield y Giacobbi (2004). Criterio a priori: V >= 0,70 y límite
    inferior > 0,50.
  * W de Kendall por criterio con corrección por empates y prueba chi-cuadrado.
  * Priorización final de las estrategias por la mediana del criterio de prioridad.
  * Compilación anónima de los comentarios abiertos.
Y genera:
  * resultados_panel.xlsx                 — todas las tablas y la matriz de valoraciones.
  * panel_expertos_respuestas.csv         — formato largo del README del repositorio.
  * Seccion_7_5_Resultados_Panel.docx     — texto y tablas APA para reemplazar el 7.5.

Uso:
  python analisis_panel_expertos.py respuestas_formulario.csv            # datos reales
  python analisis_panel_expertos.py --simular 7                          # SOLO prueba técnica

Entradas aceptadas:
  1) CSV descargado de la hoja de respuestas de Google Forms (formulario del Apéndice F).
  2) CSV largo con columnas experto_id,item_id,tipo,criterio,puntaje (README del repo).

El modo --simular genera respuestas aleatorias para probar que el código corre. Sus
salidas llevan la marca «DATOS SIMULADOS» y NO deben usarse en el documento de grado.

Dependencias: pandas, numpy, scipy, openpyxl, python-docx
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────── Parámetros declarados a priori ───────────────────────────
ESCALA_MIN, ESCALA_MAX = 1, 5
K_CATEG = ESCALA_MAX - ESCALA_MIN          # c - 1 = 4
Z = 1.959963984540054                      # IC 95 %
V_MIN = 0.70
LI_MIN = 0.50
MIN_JUECES = 5
EXP_MIN_ANIOS = 10
SEMILLA = 42

PERFILES = {
    "P1": "Rodaje y conflictos en tierra",
    "P2": "Mercancías peligrosas y documentación de carga",
    "P3": "Control de tránsito aéreo con reportantes de control y taxi aéreo",
    "P4": "Fallas críticas de equipo y diagnóstico",
    "P5": "Aproximación, altitud y autorizaciones",
    "P6": "Mantenimiento, despacho y elementos diferidos",
}
ESTRATEGIAS = {
    "E1": "Carga de trabajo", "E2": "Confusión", "E3": "Conciencia situacional",
    "E4": "Diagnóstico de fallas", "E5": "Interfaz humano-máquina",
    "E6": "Formación y calificación", "E7": "Fatiga", "E8": "Presión temporal",
    "E9": "Distracción", "E10": "Ruptura de la comunicación",
    "E11": "P1. Rodaje y conflictos en tierra",
    "E12": "P2. Mercancías peligrosas y documentación de carga",
    "E13": "P3. Control de tránsito aéreo",
    "E14": "P4. Fallas críticas de equipo y diagnóstico",
    "E15": "P5. Aproximación, altitud y autorizaciones",
    "E16": "P6. Mantenimiento, despacho y elementos diferidos",
}
CRIT_EST = ["Pertinencia", "Viabilidad", "Prioridad"]
NOMBRES = {**PERFILES, **ESTRATEGIAS}

COL_CONSENT = "Declaro que he leído"
COL_EXP = "Años de experiencia"
CARACT = {
    "Ámbito principal": "Ámbito principal",
    "Tipo de organización": "Tipo de organización",
    "Cargo": "Cargo",
    "Formación en factores humanos": "factores humanos",
}


# ─────────────────────────────────── Estadísticos ───────────────────────────────────
def aiken_v(puntajes: np.ndarray) -> float:
    """V = Σ(x - l) / (n·(c - 1))  (Aiken, 1985)."""
    x = np.asarray(puntajes, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.sum(x - ESCALA_MIN) / (len(x) * K_CATEG)) if len(x) else math.nan


def aiken_ic(v: float, n: int, z: float = Z) -> tuple[float, float]:
    """IC por el método de puntuación (Penfield y Giacobbi, 2004)."""
    nk = n * K_CATEG
    centro = 2 * nk * v + z ** 2
    radio = z * math.sqrt(4 * nk * v * (1 - v) + z ** 2)
    den = 2 * (nk + z ** 2)
    return (centro - radio) / den, (centro + radio) / den


def v_minima(n: int) -> float:
    """
    V mínima que cumple AMBAS condiciones del criterio (V >= V_MIN y límite inferior > LI_MIN)
    con n jueces. Primero se resuelve el umbral continuo del límite inferior por bisección;
    el umbral efectivo es el mayor de los dos.
    """
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if aiken_ic(mid, n)[0] > LI_MIN:
            hi = mid
        else:
            lo = mid
    return max(V_MIN, hi)


def v_minima_discreta(n: int) -> float:
    """Menor valor que V puede tomar realmente (múltiplos de 1/(n·(c−1))) y que cumple el criterio."""
    for s in range(n * K_CATEG + 1):
        v = s / (n * K_CATEG)
        if v >= V_MIN and aiken_ic(v, n)[0] > LI_MIN:
            return v
    return math.nan


def kendall_w(matriz: np.ndarray) -> dict:
    """
    W de Kendall con corrección por empates.
    matriz: jueces (m) × ítems (n) con puntajes. Cada juez ordena los ítems (rangos promedio).
    W = 12 S / (m²(n³ − n) − m ΣT),  T_j = Σ(t³ − t);  χ² = m(n − 1)W, gl = n − 1.
    """
    m_full = np.asarray(matriz, dtype=float)
    m_full = m_full[~np.isnan(m_full).any(axis=1)]          # solo jueces completos
    m, n = m_full.shape
    if m < 2 or n < 2:
        return dict(m=m, n=n, W=math.nan, chi2=math.nan, gl=n - 1, p=math.nan, T=math.nan)
    rangos = np.vstack([stats.rankdata(fila) for fila in m_full])
    R = rangos.sum(axis=0)
    S = float(np.sum((R - R.mean()) ** 2))
    T = 0.0
    for fila in m_full:
        _, cuentas = np.unique(fila, return_counts=True)
        T += float(np.sum(cuentas ** 3 - cuentas))
    den = m ** 2 * (n ** 3 - n) - m * T
    if den <= 0:
        return dict(m=m, n=n, W=math.nan, chi2=math.nan, gl=n - 1, p=math.nan, T=T)
    W = 12 * S / den
    chi2 = m * (n - 1) * W
    p = float(stats.chi2.sf(chi2, n - 1))
    return dict(m=m, n=n, W=W, chi2=chi2, gl=n - 1, p=p, T=T)


def lectura_w(w: float) -> str:
    """Escala de Schmidt (1997)."""
    if math.isnan(w):
        return "no calculable"
    for lim, txt in [(0.1, "muy débil"), (0.3, "débil"), (0.5, "moderada"), (0.7, "fuerte")]:
        if w < lim:
            return txt
    return "muy fuerte"


# ───────────────────────────────────── Lectura ─────────────────────────────────────
@dataclass
class Panel:
    largo: pd.DataFrame          # experto_id, item_id, tipo, criterio, puntaje
    caract: pd.DataFrame         # experto_id + caracterización
    comentarios: pd.DataFrame    # experto_id, item_id, comentario
    excluidos: list[str]
    simulado: bool = False


def _buscar_col(cols, fragmento):
    for c in cols:
        if fragmento.lower() in str(c).lower():
            return c
    return None


def leer_google_forms(ruta: Path) -> Panel:
    df = pd.read_csv(ruta, dtype=str, encoding="utf-8-sig")
    cols = list(df.columns)
    col_ts = _buscar_col(cols, "marca temporal") or _buscar_col(cols, "timestamp")
    if col_ts:
        df["_ts"] = pd.to_datetime(df[col_ts], errors="coerce", dayfirst=True)
        df = df.sort_values("_ts", kind="stable")
    df = df.reset_index(drop=True)

    excluidos = []
    c_cons = _buscar_col(cols, COL_CONSENT)
    if c_cons:
        no = ~df[c_cons].fillna("").str.strip().str.lower().str.startswith("sí")
        excluidos += [f"Respuesta {i + 1}: sin consentimiento" for i in df.index[no]]
        df = df[~no]
    c_exp = _buscar_col(cols, COL_EXP)
    if c_exp:
        exp = pd.to_numeric(df[c_exp].str.extract(r"(\d+)")[0], errors="coerce")
        bajo = exp < EXP_MIN_ANIOS
        excluidos += [f"Respuesta {i + 1}: experiencia < {EXP_MIN_ANIOS} años" for i in df.index[bajo]]
        df = df[~bajo]
    df = df.reset_index(drop=True)
    df["experto_id"] = [f"J{i + 1}" for i in range(len(df))]

    filas, coms = [], []
    # Google Forms puede recortar títulos largos (p. ej. P3 sin «— Correspondencia»): basta el código
    pat_perfil = re.compile(r"^(P[1-6])\.\s(?!\s*Comentario).*$")
    pat_grid = re.compile(r"^(E\d{1,2})\.\s.*\[(Pertinencia|Viabilidad|Prioridad)\]\s*$")
    pat_com = re.compile(r"^((?:P|E)\d{1,2})\.\s*Comentario")
    for c in cols:
        s = str(c).strip()
        if (m := pat_perfil.match(s)):
            for _, r in df.iterrows():
                filas.append((r["experto_id"], m.group(1), "perfil", "Correspondencia", r[c]))
        elif (m := pat_grid.match(s)):
            for _, r in df.iterrows():
                filas.append((r["experto_id"], m.group(1), "estrategia", m.group(2), r[c]))
        elif (m := pat_com.match(s)):
            for _, r in df.iterrows():
                if isinstance(r[c], str) and r[c].strip() and not re.fullmatch(r"(?i)n\W*/*\W*a|no|ninguno|-+|\.", r[c].strip()):
                    coms.append((r["experto_id"], m.group(1), r[c].strip()))
        elif s.lower().startswith("observaciones generales"):
            for _, r in df.iterrows():
                if isinstance(r[c], str) and r[c].strip():
                    coms.append((r["experto_id"], "General", r[c].strip()))

    largo = pd.DataFrame(filas, columns=["experto_id", "item_id", "tipo", "criterio", "puntaje"])
    largo["puntaje"] = pd.to_numeric(largo["puntaje"], errors="coerce")

    caract = pd.DataFrame({"experto_id": df["experto_id"]})
    if c_exp:
        caract["Años de experiencia"] = pd.to_numeric(df[c_exp].str.extract(r"(\d+)")[0], errors="coerce")
    for etiqueta, frag in CARACT.items():
        col = _buscar_col(cols, frag)
        if col and col != c_exp:
            caract[etiqueta] = df[col].values
    return Panel(largo, caract, pd.DataFrame(coms, columns=["experto_id", "item_id", "comentario"]), excluidos)


def leer_largo(ruta: Path) -> Panel:
    largo = pd.read_csv(ruta)
    req = {"experto_id", "item_id", "tipo", "criterio", "puntaje"}
    if not req.issubset(largo.columns):
        raise ValueError(f"Faltan columnas: {req - set(largo.columns)}")
    largo["puntaje"] = pd.to_numeric(largo["puntaje"], errors="coerce")
    caract = pd.DataFrame({"experto_id": sorted(largo["experto_id"].unique())})
    return Panel(largo, caract, pd.DataFrame(columns=["experto_id", "item_id", "comentario"]), [])


def simular(n: int) -> Panel:
    """Respuestas ALEATORIAS para prueba técnica. Nunca usar como resultado."""
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for j in range(1, n + 1):
        sesgo = rng.normal(0, 0.4)
        for p in PERFILES:
            filas.append((f"J{j}", p, "perfil", "Correspondencia",
                          int(np.clip(round(rng.normal(4.0, 0.8) + sesgo), 1, 5))))
        for e in ESTRATEGIAS:
            base = rng.normal(3.9, 0.5)
            for c in CRIT_EST:
                filas.append((f"J{j}", e, "estrategia", c,
                              int(np.clip(round(base + rng.normal(0, 0.7) + sesgo), 1, 5))))
    largo = pd.DataFrame(filas, columns=["experto_id", "item_id", "tipo", "criterio", "puntaje"])
    caract = pd.DataFrame({
        "experto_id": [f"J{j}" for j in range(1, n + 1)],
        "Años de experiencia": rng.integers(10, 30, n),
        "Ámbito principal": rng.choice(["Mantenimiento aeronáutico", "Seguridad operacional (SMS)", "Ambos"], n),
        "Tipo de organización": rng.choice(["Aerolínea o explotador", "Organización de mantenimiento aprobada (RAC 145)",
                                            "Autoridad aeronáutica"], n),
        "Cargo": rng.choice(["Técnico o inspector", "Jefe o coordinador", "Gerente o director"], n),
        "Formación en factores humanos": rng.choice(["Sí", "No"], n, p=[.7, .3]),
    })
    coms = pd.DataFrame([("J1", "E7", "Comentario simulado de prueba.")],
                        columns=["experto_id", "item_id", "comentario"])
    return Panel(largo, caract, coms, [], simulado=True)


# ───────────────────────────────────── Cálculos ─────────────────────────────────────
def validar(panel: Panel) -> None:
    d = panel.largo
    fuera = d["puntaje"].notna() & ~d["puntaje"].between(ESCALA_MIN, ESCALA_MAX)
    if fuera.any():
        raise ValueError(f"{fuera.sum()} puntajes fuera de la escala {ESCALA_MIN}–{ESCALA_MAX}.")
    esperado = len(PERFILES) + 3 * len(ESTRATEGIAS)
    por_juez = d.groupby("experto_id")["puntaje"].count()
    incompletos = por_juez[por_juez < esperado]
    if len(incompletos):
        print(f"AVISO: jueces con valoraciones incompletas: {dict(incompletos)}", file=sys.stderr)


def tabla_aiken(panel: Panel) -> pd.DataFrame:
    filas = []
    for (item, tipo, crit), g in panel.largo.groupby(["item_id", "tipo", "criterio"]):
        x = g["puntaje"].dropna().to_numpy()
        n = len(x)
        v = aiken_v(x)
        li, ls = aiken_ic(v, n) if n else (math.nan, math.nan)
        filas.append(dict(
            item_id=item, item=NOMBRES.get(item, item), tipo=tipo, criterio=crit, n=n,
            media=x.mean(), de=x.std(ddof=1) if n > 1 else math.nan,
            mediana=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
            V=v, IC_inf=li, IC_sup=ls,
            cumple=bool(v >= V_MIN and li > LI_MIN)))
    t = pd.DataFrame(filas)
    t["_o"] = t["item_id"].str.extract(r"(\d+)")[0].astype(int) + np.where(t["tipo"] == "perfil", 0, 100)
    t["_c"] = t["criterio"].map({"Correspondencia": 0, "Pertinencia": 1, "Viabilidad": 2, "Prioridad": 3})
    return t.sort_values(["_o", "_c"]).drop(columns=["_o", "_c"]).reset_index(drop=True)


def decision_items(ta: pd.DataFrame) -> pd.DataFrame:
    """
    Regla del protocolo (7.4): un perfil se valida si la correspondencia cumple el criterio;
    una estrategia se valida si pertinencia y viabilidad lo cumplen. La prioridad no valida:
    su mediana ordena la propuesta final (se reporta su V para transparencia).
    """
    filas = []
    for item, g in ta.groupby("item_id", sort=False):
        tipo = g["tipo"].iloc[0]
        if tipo == "perfil":
            ok = bool(g.loc[g.criterio == "Correspondencia", "cumple"].all())
            fallan = [] if ok else ["Correspondencia"]
        else:
            sub = g[g.criterio.isin(["Pertinencia", "Viabilidad"])]
            ok = bool(sub["cumple"].all())
            fallan = sub.loc[~sub["cumple"], "criterio"].tolist()
        filas.append(dict(item_id=item, item=NOMBRES.get(item, item), tipo=tipo,
                          decision="Validado" if ok else "Revisar (segunda ronda)",
                          criterios_no_cumplidos=", ".join(fallan)))
    return pd.DataFrame(filas)


def tabla_kendall(panel: Panel) -> pd.DataFrame:
    filas = []
    for (tipo, crit), g in panel.largo.groupby(["tipo", "criterio"]):
        mat = g.pivot_table(index="experto_id", columns="item_id", values="puntaje", aggfunc="first")
        r = kendall_w(mat.to_numpy())
        filas.append(dict(conjunto="Perfiles" if tipo == "perfil" else "Estrategias", criterio=crit, **r,
                          lectura=lectura_w(r["W"])))
    t = pd.DataFrame(filas)
    t["_c"] = t["criterio"].map({"Correspondencia": 0, "Pertinencia": 1, "Viabilidad": 2, "Prioridad": 3})
    return t.sort_values("_c").drop(columns="_c").reset_index(drop=True)


def tabla_prioridad(ta: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    p = ta[(ta.tipo == "estrategia") & (ta.criterio == "Prioridad")].copy()
    p = p.merge(dec[["item_id", "decision"]], on="item_id")
    p["RIC"] = p["q3"] - p["q1"]
    p = p.sort_values(["mediana", "V", "media"], ascending=[False, False, False]).reset_index(drop=True)
    p.insert(0, "orden", range(1, len(p) + 1))
    return p[["orden", "item_id", "item", "mediana", "RIC", "media", "V", "IC_inf", "decision"]]


def tabla_caracterizacion(panel: Panel) -> pd.DataFrame:
    c = panel.caract
    filas = [("Jueces que cumplen la inclusión", "n", f"{len(c)}")]
    if "Años de experiencia" in c and c["Años de experiencia"].notna().any():
        e = c["Años de experiencia"].astype(float)
        filas.append(("Años de experiencia", "Media (DE); rango",
                      f"{f(e.mean(), 1)} ({f(e.std(ddof=1), 1)}); {e.min():.0f}–{e.max():.0f}"))
    for col in ["Ámbito principal", "Tipo de organización", "Cargo", "Formación en factores humanos"]:
        if col in c:
            vc = c[col].value_counts()
            for cat, k in vc.items():
                filas.append((col, cat, f"{k} ({100 * k / len(c):.0f} %)"))
    return pd.DataFrame(filas, columns=["Dato", "Categoría", "Valor"])


def matriz_valoraciones(panel: Panel) -> pd.DataFrame:
    d = panel.largo.copy()
    d["col"] = d["item_id"] + " · " + d["criterio"]
    orden = [f"{p} · Correspondencia" for p in PERFILES] + [f"{e} · {c}" for e in ESTRATEGIAS for c in CRIT_EST]
    m = d.pivot_table(index="experto_id", columns="col", values="puntaje", aggfunc="first")
    m = m.reindex(columns=[o for o in orden if o in m.columns])
    return m.reindex(sorted(m.index, key=lambda s: int(re.sub(r"\D", "", s) or 0)))


# ─────────────────────────────────── Formato es-CO ───────────────────────────────────
NUM_PAL = ["ninguno", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
           "once", "doce", "trece", "catorce", "quince", "dieciséis"]


def pal(k: int, mayus=False) -> str:
    t = NUM_PAL[k] if 0 <= k < len(NUM_PAL) else str(k)
    return t[0].upper() + t[1:] if mayus else t


def enumerar(xs, conj="y"):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {conj} " + xs[-1]


ITEMS_TRIPULACION = {"P3", "P5", "E1", "E2", "E3", "E4", "E5"}


def f(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{d}f}".replace(".", ",")


def fp(p):
    if p is None or math.isnan(p):
        return "—"
    return "< 0,001" if p < 0.001 else f(p, 3)


# ─────────────────────────────────────── DOCX ───────────────────────────────────────
def generar_docx(ruta: Path, panel: Panel, ta, dec, tk, tp, tc, n_jueces: int, num_tabla: int,
                 n_antes_aclaracion: int = 0):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.line_spacing = 2.0
    st.paragraph_format.space_after = Pt(0)

    def par(texto, negrita=False, cursiva=False, sangria=True, centro=False, color=None):
        p = doc.add_paragraph()
        if sangria:
            p.paragraph_format.first_line_indent = Pt(36)
        if centro:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(texto)
        r.bold, r.italic = negrita, cursiva
        if color:
            r.font.color.rgb = RGBColor(*color)
        return p

    def titulo(texto, nivel):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        if nivel == 1:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(texto)
        r.bold = True

    def bordes(tabla):
        """APA: línea superior, bajo encabezado e inferior; sin verticales."""
        tbl = tabla._tbl
        tblPr = tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for lado in ("top", "bottom"):
            e = OxmlElement(f"w:{lado}")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
            b.append(e)
        for lado in ("left", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{lado}"); e.set(qn("w:val"), "nil"); b.append(e)
        tblPr.append(b)
        for celda in tabla.rows[0].cells:
            tcPr = celda._tc.get_or_add_tcPr()
            tb = OxmlElement("w:tcBorders")
            e = OxmlElement("w:bottom")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
            tb.append(e); tcPr.append(tb)

    contador = {"n": num_tabla}

    def tabla_apa(titulo_tabla, encabezados, filas, nota):
        k = contador["n"]; contador["n"] += 1
        p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
        p.add_run(f"Tabla {k}").bold = True
        p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
        p.add_run(titulo_tabla).italic = True
        t = doc.add_table(rows=1, cols=len(encabezados))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(encabezados):
            c = t.rows[0].cells[i]; c.text = ""
            r = c.paragraphs[0].add_run(h); r.font.size = Pt(10); r.bold = False
        for fila in filas:
            cells = t.add_row().cells
            for i, v in enumerate(fila):
                cells[i].text = ""
                r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(10)
        from docx.shared import Inches
        largos = [max(len(str(encabezados[i])), *(len(str(fl[i])) for fl in filas)) if filas else 8
                  for i in range(len(encabezados))]
        pesos = [min(max(l + 2, len(str(encabezados[i])) + 3, 12), 30) for i, l in enumerate(largos)]
        total = sum(pesos)
        t.autofit = False
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(6.3 * 1440 * pesos[i] / total)))
        for row in t.rows:
            for i, c in enumerate(row.cells):
                c.width = Inches(6.3 * pesos[i] / total)
                for pp in c.paragraphs:
                    pp.paragraph_format.line_spacing = 1.0
        bordes(t)
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run("Nota. "); r.italic = True; r.font.size = Pt(10)
        r = p.add_run(nota); r.font.size = Pt(10)
        doc.add_paragraph()
        return k

    if panel.simulado:
        par("DATOS SIMULADOS — PRUEBA TÉCNICA DEL CÓDIGO. NO USAR EN EL DOCUMENTO DE GRADO.",
            negrita=True, sangria=False, centro=True, color=(200, 0, 0))

    titulo("7.5 Resultados de la Validación con Expertos", 2)

    vmin = v_minima(n_jueces)
    if n_jueces < MIN_JUECES:
        par(f"A la fecha de corte respondieron {n_jueces} jueces que cumplen el criterio de inclusión, por debajo "
            f"del mínimo de {MIN_JUECES} declarado a priori en el protocolo. Para no modificar el criterio después de "
            f"conocer las respuestas, no se reportan valores de la V de Aiken ni de la W de Kendall.")
        doc.save(ruta); return

    perf = dec[dec.tipo == "perfil"]; estr = dec[dec.tipo == "estrategia"]
    n_pv, n_ev = (perf.decision == "Validado").sum(), (estr.decision == "Validado").sum()
    e = panel.caract.get("Años de experiencia")
    txt_exp = (f", con una experiencia media de {f(float(e.mean()), 1)} años (rango de {int(e.min())} a {int(e.max())})"
               if e is not None and e.notna().any() else "")

    # Procedimiento y panel
    par(f"El protocolo del apartado 7.4 se aplicó mediante un formulario electrónico que reproduce el instrumento "
        f"del Apéndice F. Se invitó a expertos colombianos en mantenimiento aeronáutico o seguridad operacional "
        f"seleccionados por conveniencia según el criterio de inclusión (experiencia no inferior a diez años en el "
        f"país). Participaron {pal(n_jueces)} jueces{txt_exp}; su caracterización agregada se presenta en la Tabla "
        f"{contador['n']}. Con {pal(n_jueces)} jueces y una escala de 1 a 5, la V solo puede tomar múltiplos de "
        f"1/{n_jueces * K_CATEG}, y el menor de esos valores que cumple las dos condiciones del criterio declarado "
        f"a priori (V ≥ 0,70 y límite inferior del intervalo mayor que 0,50) es {f(v_minima_discreta(n_jueces))}.")

    filas_c = [(r.Dato, r.Categoría, r.Valor) for r in tc.itertuples()]
    tabla_apa("Caracterización Agregada del Panel de Expertos", ["Dato", "Categoría", "Valor"], filas_c,
              "Elaboración propia. Los datos se reportan solo de forma agregada; ningún dato permite identificar a un juez. DE: desviación estándar.")

    # Perfiles
    tp_ = ta[ta.tipo == "perfil"]
    k_perf = contador["n"]
    par(f"La Tabla {k_perf} presenta la V de Aiken de la correspondencia de los seis perfiles con la operación "
        f"colombiana. {pal(int(n_pv), True) if n_pv != 6 else 'Los seis'} {'de los seis perfiles ' if n_pv != 6 else 'perfiles '}cumple{'n' if n_pv != 1 else ''} el criterio"
        + (f"; no lo cumple{'n' if len(perf) - n_pv > 1 else ''} "
           + enumerar(perf.loc[perf.decision != 'Validado', 'item_id']) + "." if n_pv < len(perf) else ".")
        + f" Los valores de V se ubican entre {f(tp_.V.min())} y {f(tp_.V.max())}.")
    tabla_apa("V de Aiken de la Correspondencia de los Perfiles Operacionales con la Operación Colombiana",
              ["Perfil", "Mdn", "M (DE)", "V", "IC 95 %", "Decisión"],
              [(f"{r.item_id}. {r.item}", f(r.mediana, 1), f"{f(r.media, 2)} ({f(r.de, 2)})", f(r.V),
                f"{f(r.IC_inf)}–{f(r.IC_sup)}", "Cumple" if r.cumple else "No cumple") for r in tp_.itertuples()],
              f"Elaboración propia. n = {n_jueces} jueces. IC por el método de puntuación de Penfield y Giacobbi (2004). "
              f"Criterio: V ≥ 0,70 y límite inferior > 0,50.")

    # Estrategias
    te = ta[ta.tipo == "estrategia"]
    k_est = contador["n"]
    no_val = estr.loc[estr.decision != "Validado"]
    par(f"La Tabla {k_est} reporta la V de Aiken de las dieciséis estrategias en los tres criterios. Según la regla "
        f"del protocolo, una estrategia se considera validada cuando la pertinencia y la viabilidad cumplen el "
        f"criterio; la prioridad no decide la validez, sino el orden de la propuesta final. "
        f"{pal(int(n_ev), True) if n_ev != 16 else 'Las dieciséis'} {'de las dieciséis ' if n_ev != 16 else ''}"
        f"estrategias queda{'n' if n_ev != 1 else ''} validada{'s' if n_ev != 1 else ''}"
        + (". " + "; ".join(
            f"{enumerar(list(g.item_id))} no alcanza{'n' if len(g) > 1 else ''} el criterio en "
            f"{enumerar([c.lower() for c in crit.split(', ')], 'ni en')}"
            for crit, g in no_val.groupby("criterios_no_cumplidos", sort=False))
           + (". Conforme al protocolo, estas estrategias se ajustarán y se someterán a una segunda ronda."
              if len(no_val) > 1 else ". Conforme al protocolo, esta estrategia se ajustará y se someterá a una segunda ronda.")
           if len(no_val) else ".")
        + f" La pertinencia varía entre {f(te[te.criterio == 'Pertinencia'].V.min())} y "
          f"{f(te[te.criterio == 'Pertinencia'].V.max())}, y la viabilidad entre "
          f"{f(te[te.criterio == 'Viabilidad'].V.min())} y {f(te[te.criterio == 'Viabilidad'].V.max())}.")
    filas_e = []
    for item, g in te.groupby("item_id", sort=False):
        fila = [f"{item}. {NOMBRES[item]}"]
        for c in CRIT_EST:
            r = g[g.criterio == c].iloc[0]
            fila.append(f"{f(r.V)} ({f(r.IC_inf)}–{f(r.IC_sup)}){'' if r.cumple else ' †'}")
        fila.append("Validada" if dec.set_index("item_id").loc[item, "decision"] == "Validado" else "Revisar")
        filas_e.append(fila)
    tabla_apa("V de Aiken e Intervalo de Confianza del 95 % de las Estrategias de Mitigación por Criterio",
              ["Estrategia", "Pertinencia", "Viabilidad", "Prioridad", "Decisión"], filas_e,
              f"Elaboración propia. n = {n_jueces} jueces. Entre paréntesis, IC del 95 % (Penfield y Giacobbi, 2004). "
              f"† No cumple el criterio (V ≥ 0,70 y límite inferior > 0,50). La decisión considera pertinencia y viabilidad.")

    # Kendall
    k_w = contador["n"]
    sig = tk[tk.p < 0.05]
    par(f"La concordancia entre jueces sobre el orden relativo de los ítems se resume en la Tabla {k_w}. "
        + " ".join(f"En {r.criterio.lower()} de {'los perfiles' if r.conjunto == 'Perfiles' else 'las estrategias'}, W = {f(r.W)} "
                   f"(χ²({r.gl}) = {f(r.chi2, 2)}, p {'= ' if r.p >= 0.001 else ''}{fp(r.p)}), concordancia {r.lectura}."
                   for r in tk.itertuples())
        + (" La concordancia es estadísticamente significativa en "
           + enumerar([f"{r.criterio.lower()}" for r in sig.itertuples()]) + "." if len(sig) else
           " Ningún criterio alcanza concordancia significativa.")
        + " Una V de Aiken alta con una W baja indica que los jueces coinciden en valorar bien los ítems, pero no "
          "en cuáles valoran mejor que otros; ambas lecturas son complementarias y no contradictorias, porque la W "
          "mide acuerdo en el ordenamiento y la V acuerdo en el nivel.")
    tabla_apa("Concordancia entre Jueces por Criterio: W de Kendall con Corrección por Empates",
              ["Conjunto", "Criterio", "m", "n", "W", "χ² (gl)", "p", "Concordancia"],
              [(r.conjunto, r.criterio, r.m, r.n, f(r.W), f"{f(r.chi2, 2)} ({r.gl})", fp(r.p), r.lectura)
               for r in tk.itertuples()],
              "Elaboración propia. m: jueces; n: ítems ordenados. χ² = m(n − 1)W. Interpretación según Schmidt (1997): "
              "< 0,10 muy débil; 0,10–0,29 débil; 0,30–0,49 moderada; 0,50–0,69 fuerte; ≥ 0,70 muy fuerte.")

    # Prioridad
    k_p = contador["n"]
    top = tp.head(3)
    par(f"La Tabla {k_p} ordena las estrategias por la mediana del criterio de prioridad, con la V de Aiken y la media "
        f"como criterios de desempate. Las tres de mayor prioridad para el panel son "
        + enumerar([f"{r.item_id} ({r.item.lower()})" for r in top.itertuples()])
        + ". Este orden reemplaza la presentación sin jerarquía de las Tablas 26 y 27 y constituye la propuesta final "
          "del quinto objetivo específico para las estrategias validadas"
        + ("; las que quedan en revisión conservan su posición de forma provisional hasta la segunda ronda."
           if len(no_val) else "."))
    tabla_apa("Priorización Final de las Estrategias según el Panel de Expertos",
              ["Orden", "Estrategia", "Mdn", "RIC", "M", "V", "Decisión"],
              [(r.orden, f"{r.item_id}. {r.item}", f(r.mediana, 1), f(r.RIC, 1), f(r.media, 2), f(r.V),
                "Validada" if r.decision == "Validado" else "Revisar") for r in tp.itertuples()],
              "Elaboración propia. Mdn: mediana; RIC: rango intercuartílico; M: media; V: V de Aiken del criterio de prioridad.")

    # Comentarios
    ambitos = panel.caract.get("Ámbito principal")
    fallan = set(dec.loc[dec.decision != "Validado", "item_id"])
    if ambitos is not None and ambitos.nunique() == 1 and "Mantenimiento" in str(ambitos.iloc[0]) \
            and fallan and fallan <= ITEMS_TRIPULACION:
        orden_f = sorted(fallan, key=lambda x: (x[0] != "P", int(x[1:])))
        par(f"La composición del panel ayuda a leer este resultado. Todos los jueces declararon el mantenimiento "
            f"aeronáutico como ámbito principal, y los ítems que no alcanzan el criterio ({enumerar(orden_f)}) se "
            f"refieren sobre todo a la actuación de la tripulación de vuelo y a su coordinación con el control de "
            f"tránsito aéreo, situaciones que un panel de mantenimiento conoce de forma menos directa. En cambio, "
            f"se validaron {enumerar(sorted(set(dec.loc[(dec.decision == 'Validado') & (dec.tipo == 'perfil'), 'item_id'])))}, "
            f"así como las estrategias de carácter organizacional y las estrategias específicas por perfil. Por esa "
            f"razón, la segunda ronda debe incorporar jueces de operaciones de vuelo o de seguridad operacional.")
    if len(panel.comentarios) == 0:
        par("Los jueces no registraron comentarios abiertos con contenido sustantivo. Por ello, el ajuste de los "
            "ítems que no alcanzaron el criterio se apoyará en una consulta breve a los mismos jueces sobre las "
            "razones de su valoración, antes de la segunda ronda prevista en el protocolo.")
    else:
        par("Los comentarios abiertos del panel se analizaron por ítem y se resumen a continuación; se transcriben "
            "de forma anónima en el archivo de resultados del repositorio. [COMPLETAR: síntesis de dos a cuatro "
            "frases de los comentarios más recurrentes y de los ajustes que motivaron.]", color=(180, 90, 0))
    if n_antes_aclaracion:
        par(f"Tras las {pal(n_antes_aclaracion)} primeras respuestas se aclaró la redacción de los enunciados del "
            f"formulario, que se reescribieron en lenguaje operativo (problema, propuesta y ejemplo) sin modificar el "
            f"contenido de los perfiles ni de las estrategias; las {pal(n_jueces - n_antes_aclaracion)} respuestas "
            f"restantes se recibieron con la redacción aclarada.")

    par(f"En síntesis, el panel validó {pal(int(n_pv))} de los seis perfiles y {pal(int(n_ev))} de las dieciséis estrategias con un "
        f"criterio declarado antes de recolectar las respuestas y ajustado al número de jueces. Con un panel de "
        f"{pal(n_jueces)} jueces, estos valores se interpretan como indicadores de acuerdo y no como estimaciones "
        f"poblacionales, lo que se retoma en las limitaciones (apartado 8.2.2).")
    doc.save(ruta)


# ─────────────────────────────────────── Main ───────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", nargs="?", help="CSV de Google Forms o CSV largo")
    ap.add_argument("--simular", type=int, metavar="N", help="prueba técnica con N jueces aleatorios")
    ap.add_argument("--salida", default="resultados_panel", help="carpeta de salida")
    ap.add_argument("--tabla-inicial", type=int, default=29, help="número de la primera tabla nueva (por defecto 29)")
    ap.add_argument("--antes-aclaracion", type=int, default=0,
                    help="número de respuestas recibidas antes de aclarar la redacción del formulario")
    a = ap.parse_args()

    if a.simular:
        panel = simular(a.simular)
        salida = Path(a.salida + "_SIMULADO")
    elif a.entrada:
        ruta = Path(a.entrada)
        cab = pd.read_csv(ruta, nrows=0).columns
        panel = leer_largo(ruta) if {"experto_id", "item_id", "puntaje"}.issubset(cab) else leer_google_forms(ruta)
        salida = Path(a.salida)
    else:
        ap.error("indique el CSV de respuestas o --simular N")

    salida.mkdir(parents=True, exist_ok=True)
    validar(panel)
    n = panel.largo["experto_id"].nunique()
    ta = tabla_aiken(panel); dec = decision_items(ta); tk = tabla_kendall(panel)
    tp = tabla_prioridad(ta, dec); tc = tabla_caracterizacion(panel); mv = matriz_valoraciones(panel)

    panel.largo.to_csv(salida / "panel_expertos_respuestas.csv", index=False)
    with pd.ExcelWriter(salida / "resultados_panel.xlsx", engine="openpyxl") as xw:
        if panel.simulado:
            pd.DataFrame({"AVISO": ["DATOS SIMULADOS — PRUEBA TÉCNICA. NO USAR EN EL DOCUMENTO."]}).to_excel(
                xw, "LEER_PRIMERO", index=False)
        pd.DataFrame({
            "Parámetro": ["Jueces analizados", "Escala", "Criterio V", "Criterio límite inferior", "V mínima con este n", "V mínima alcanzable (discreta)",
                          "Excluidos"],
            "Valor": [n, f"{ESCALA_MIN}–{ESCALA_MAX}", V_MIN, LI_MIN, round(v_minima(n), 3), round(v_minima_discreta(n), 4),
                      "; ".join(panel.excluidos) or "Ninguno"]}).to_excel(xw, "Resumen", index=False)
        tc.to_excel(xw, "Caracterizacion", index=False)
        mv.to_excel(xw, "Matriz_valoraciones")
        ta.to_excel(xw, "V_Aiken", index=False)
        dec.to_excel(xw, "Decision_items", index=False)
        tk.to_excel(xw, "W_Kendall", index=False)
        tp.to_excel(xw, "Priorizacion", index=False)
        panel.comentarios.to_excel(xw, "Comentarios", index=False)
    generar_docx(salida / "Seccion_7_5_Resultados_Panel.docx", panel, ta, dec, tk, tp, tc, n, a.tabla_inicial,
                 a.antes_aclaracion)

    print(f"{'[SIMULADO] ' if panel.simulado else ''}Jueces analizados: {n}  ·  V mínima: {v_minima(n):.3f} (alcanzable: {v_minima_discreta(n):.3f})")
    if panel.excluidos:
        print("Excluidos:", "; ".join(panel.excluidos))
    print(dec.to_string(index=False))
    print(tk[["conjunto", "criterio", "m", "n", "W", "chi2", "gl", "p", "lectura"]].round(4).to_string(index=False))
    print(f"Salidas en: {salida.resolve()}")


if __name__ == "__main__":
    main()
