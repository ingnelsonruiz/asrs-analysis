"""
Biblioteca de funciones del flujo analítico de la tesis «Modelo analítico de patrones de error humano
en operaciones aeronáuticas a partir de reportes voluntarios del ASRS».

Reconstrucción verificada a partir de los parámetros del Apéndice B (ver README, sección
«Reconstrucción y verificación»).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.preprocessing import normalize

from asrs_config import *  # noqa: F401,F403
import asrs_config as C

# ═════════════════════════════════════════ Carga ═════════════════════════════════════════

def cargar(ruta=None) -> pd.DataFrame:
    """Lee la exportación del ASRS (encabezado de dos filas) y nombra cada columna «Grupo.Campo»."""
    raw = pd.read_csv(ruta or C.RUTA_DATOS, header=[0, 1], dtype=str, encoding="utf-8-sig")
    nombres = []
    for a, b in raw.columns:
        a = "" if str(a).startswith("Unnamed") else str(a).strip()
        b = "" if str(b).startswith("Unnamed") else str(b).strip()
        nombres.append(f"{a}.{b}" if a and b else (b or a or "Vacía"))
    raw.columns = nombres
    raw = raw[raw.iloc[:, 0].fillna("").str.match(r"^\d+$")].reset_index(drop=True)
    return raw


def columnas(df, nombre_campo):
    """Columnas cuyo último nivel es el campo indicado (p. ej. todas las «Human Factors»)."""
    return [c for c in df.columns if c.split(".")[-1].strip().lower() == nombre_campo.lower()]


def valores(celda):
    if not isinstance(celda, str):
        return []
    return [x.strip() for x in celda.split(C.SEPARADOR_MULTIVALOR) if x.strip()]


def categorias_por_reporte(df, nombre_campo):
    """Conjunto de categorías por reporte, uniendo personas o aeronaves (unidad: reporte)."""
    cs = columnas(df, nombre_campo)
    return df[cs].apply(lambda fila: set(v for celda in fila for v in valores(celda)), axis=1)


def frecuencias(df, nombre_campo):
    conj = categorias_por_reporte(df, nombre_campo)
    cont = Counter(x for s in conj for x in s)
    t = pd.DataFrame(cont.most_common(), columns=["categoria", "reportes"])
    t["pct"] = 100 * t["reportes"] / len(df)
    return t


def menciones(df, nombre_campo):
    """Conteo por persona o aeronave (solo como control)."""
    cont = Counter()
    for c in columnas(df, nombre_campo):
        for celda in df[c]:
            for v in set(valores(celda)):
                cont[v] += 1
    return cont

# ═════════════════════════════════════════ Texto ═════════════════════════════════════════

def corpus(df) -> pd.Series:
    return (df[C.CAMPOS_TEXTO[0]].fillna("") + " " + df[C.CAMPOS_TEXTO[1]].fillna("")).str.strip()


_MARCA = re.compile(C.PATRON_MARCADORES)
_VACIAS = set(ENGLISH_STOP_WORDS) | C.DOMINIO_SIN_DISCRIMINACION


def analizador(texto):
    t = re.sub(r"[^a-z]+", " ", texto.lower())
    return [w for w in t.split() if len(w) >= C.LONGITUD_MINIMA and w not in _VACIAS and not _MARCA.fullmatch(w)]


def tfidf(textos):
    v = TfidfVectorizer(analyzer=analizador, min_df=C.TFIDF_MIN_DF, max_df=C.TFIDF_MAX_DF, sublinear_tf=True)
    return v.fit_transform(textos), v


def lsa(X, n=C.LSA_COMPONENTES):
    svd = TruncatedSVD(n, random_state=C.SEMILLA)
    return normalize(svd.fit_transform(X)), svd.explained_variance_ratio_.sum()


def bigramas(textos, n=10):
    cont = Counter()
    for t in textos:
        toks = analizador(t)
        cont.update(zip(toks[:-1], toks[1:]))
    return [(" ".join(b), c) for b, c in cont.most_common(n)]

# ═════════════════════════════════ Bloque estructurado y fusión ═════════════════════════

def matriz_estructurada(df, excluir=()):
    campos = [c for c in C.CAMPOS_ESTRUCTURADOS if c not in excluir]
    filas = []
    for i in range(len(df)):
        s = set()
        for campo in campos:
            for col in columnas(df, campo):
                for v in valores(df.at[i, col]):
                    s.add(f"{col.split('.')[-1].strip()}: {v}")
        filas.append(s)
    cats = sorted(set().union(*filas))
    ix = {k: j for j, k in enumerate(cats)}
    B = np.zeros((len(filas), len(cats)))
    for i, s in enumerate(filas):
        for k in s:
            B[i, ix[k]] = 1
    return B, cats


def reducir_estructurado(B, n=C.SVD_ESTRUCTURADO):
    svd = TruncatedSVD(min(n, B.shape[1] - 1), random_state=C.SEMILLA)
    return normalize(svd.fit_transform(B)), svd.explained_variance_ratio_.sum()


def fusion(Zs, Zt, peso_estructurado=C.PESO_ESTRUCTURADO):
    return np.hstack([Zs * np.sqrt(peso_estructurado), Zt * np.sqrt(1 - peso_estructurado)])


def kmeans(X, k=C.K, semilla=C.SEMILLA, reinicios=C.REINICIOS):
    return KMeans(n_clusters=k, init="k-means++", n_init=reinicios, random_state=semilla).fit(X)


def estabilidad(X, k=C.K, replicas=C.REPLICAS_ESTABILIDAD, reinicios=C.REINICIOS):
    """ARI medio entre la partición completa y la de remuestreos con reposición."""
    ref = kmeans(X, k).labels_
    rng = np.random.RandomState(C.SEMILLA)
    aris = []
    for b in range(replicas):
        idx = rng.choice(len(X), len(X), replace=True)
        aris.append(adjusted_rand_score(ref[idx], kmeans(X[idx], k, C.SEMILLA + b, reinicios).labels_))
    return float(np.mean(aris)), float(np.std(aris, ddof=1))


def escala_steinley(ari):
    return "Pobre" if ari < 0.65 else "Moderada" if ari < 0.80 else "Buena" if ari < 0.90 else "Excelente"

# ═════════════════════════════════════ Tabla analítica ═════════════════════════════════

def familias_presentes(texto, excluir_negadas=False):
    """Familias de severidad léxica presentes; con excluir_negadas, solo cuentan coincidencias no negadas."""
    t = texto.lower()
    pres = {}
    for fam, pat in C.FAMILIAS_SEVERIDAD.items():
        ok = False
        for m in re.finditer(pat, t):
            if not excluir_negadas or not esta_negada(t, m.start()):
                ok = True
                break
        pres[fam] = ok
    return pres


def esta_negada(texto, pos):
    previas = re.findall(r"[a-z']+", texto[max(0, pos - 80):pos])[-C.VENTANA_NEGACION:]
    return any(w in C.NEGADORES or w.endswith("n't") for w in previas)


def tabla_analitica(df) -> pd.DataFrame:
    t = pd.DataFrame(index=df.index)
    anom = categorias_por_reporte(df, "anomaly")
    hf = categorias_por_reporte(df, "human factors")
    fases = categorias_por_reporte(df, "flight phase")
    result = categorias_por_reporte(df, "result")
    texto = corpus(df)
    t["n_anomalias"] = anom.apply(len)
    t["n_factores"] = hf.apply(len)
    for k in C.FACTORES_HUMANOS:
        t["fh_" + k] = hf.apply(lambda s, k=k: int(k in s))
    t["fase_critica"] = fases.apply(lambda s: int(any(f in s for f in C.FASES_CRITICAS) or
                                                  any(re.search(r"go around|missed approach", f, re.I) for f in s)))
    t["fase_tierra"] = fases.apply(lambda s: int(any(f in s for f in C.FASES_TIERRA)))
    t["fase_vuelo"] = fases.apply(lambda s: int(any(f in s for f in C.FASES_VUELO)))
    t["fase_grupo"] = np.where(t.fase_critica == 1, "vuelo crítico", np.where(t.fase_tierra == 1, "tierra", "otra"))
    pres = texto.apply(familias_presentes)
    pres_n = texto.apply(lambda x: familias_presentes(x, True))
    t["severidad_lexica"] = pres.apply(lambda d: sum(d.values()))
    t["severidad_lexica_neg"] = pres_n.apply(lambda d: sum(d.values()))
    t["palabras"] = texto.str.split().apply(len)
    t["log_palabras"] = np.log(t["palabras"])
    funcs = columnas(df, "function")
    t["personas"] = df[funcs].apply(lambda r: sum(isinstance(v, str) and v.strip() != "" for v in r), axis=1).clip(lower=1)
    t["severo_estricto"] = result.apply(lambda s: int(bool(s & set(C.RESULT_ESTRICTO))))
    t["severo_amplio"] = result.apply(lambda s: int(bool(s & set(C.RESULT_ESTRICTO + C.RESULT_AMPLIO_ADICIONAL))))
    org = categorias_por_reporte(df, "reporter organization")
    fun = categorias_por_reporte(df, "function")
    t["mantenimiento"] = [int(any(re.search(r"technician|inspector|maintenance", x, re.I) for x in f) or
                              any("maintenance" in x.lower() for x in o)) for f, o in zip(fun, org)]
    t["problema_principal"] = df[columnas(df, "primary problem")[0]].fillna("Sin dato")
    return t

# ═════════════════════════════════ Índice de complejidad ═══════════════════════════════

def icr(t, con_factores=True, columna_severidad="severidad_lexica"):
    comps = {"anomalias": t.n_anomalias, "fase": t.fase_critica, "severidad": t[columna_severidad]}
    if con_factores:
        comps["factores"] = t.n_factores
    pesos = C.PESOS_ICR if con_factores else C.PESOS_ICR_SIN_FH
    s = 0
    for k, v in comps.items():
        v = v.astype(float)
        rango = v.max() - v.min()
        s = s + pesos[k] * ((v - v.min()) / rango if rango else 0)
    return 100 * s


def niveles(score):
    cortes = np.percentile(score, C.CORTES_PERCENTILES)
    nivel = np.digitize(score, cortes, right=True)     # un valor igual al corte queda en el nivel inferior
    return cortes, pd.Series(nivel, index=score.index).map({0: "Baja", 1: "Media", 2: "Alta", 3: "Muy alta"})


def auc_bootstrap(y, s, replicas=C.REPLICAS_AUC, semilla=C.SEMILLA):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(semilla)
    a = []
    for _ in range(replicas):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(a, 2.5), np.percentile(a, 97.5)

# ═════════════════════════════════════ Contrastes ══════════════════════════════════════

def holm(p):
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    acum = 0
    for r, i in enumerate(orden):
        acum = max(acum, min(1, (m - r) * p[i]))
        adj[i] = acum
    return adj


def chi2_or_woolf(x, y):
    """Chi-cuadrado con corrección de continuidad y OR con intervalo de Woolf."""
    tab = pd.crosstab(pd.Series(x).astype(int), pd.Series(y).astype(int)).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    a, b, c, d = tab.loc[1, 1], tab.loc[1, 0], tab.loc[0, 1], tab.loc[0, 0]
    chi2, p, _, _ = stats.chi2_contingency(tab.values, correction=True)
    orr = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, math.exp(math.log(orr) - 1.96 * se), math.exp(math.log(orr) + 1.96 * se), p


def fisher_condicional(x, y):
    tab = pd.crosstab(pd.Series(x).astype(int), pd.Series(y).astype(int)).reindex(index=[1, 0], columns=[1, 0], fill_value=0)
    res = stats.contingency.odds_ratio(tab.values, kind="conditional")
    ci = res.confidence_interval(0.95)
    p = stats.fisher_exact(tab.values)[1]
    return res.statistic, ci.low, ci.high, p


def residuos_ajustados(tab):
    """Residuos estandarizados ajustados de Haberman (1973) para una tabla de contingencia."""
    obs = np.asarray(tab, float)
    n = obs.sum()
    fr = obs.sum(1, keepdims=True)
    fc = obs.sum(0, keepdims=True)
    esp = fr @ fc / n
    return (obs - esp) / np.sqrt(esp * (1 - fr / n) * (1 - fc / n))

# ─── Regresión logística con penalización de Firth (verosimilitud perfilada penalizada) ───

def _firth_ajuste(y, X, offset=None, iteraciones=100, tol=1e-8):
    n, k = X.shape
    off = np.zeros(n) if offset is None else offset
    b = np.zeros(k)
    for _ in range(iteraciones):
        p = 1 / (1 + np.exp(-(X @ b + off)))
        W = p * (1 - p)
        inv = np.linalg.pinv(X.T @ (X * W[:, None]))
        Xw = X * np.sqrt(W)[:, None]
        h = np.einsum("ij,jk,ik->i", Xw, inv, Xw)
        paso = inv @ (X.T @ (y - p + h * (0.5 - p)))
        mx = np.max(np.abs(paso))
        if mx > 5:
            paso *= 5 / mx
        b = b + paso
        if np.max(np.abs(paso)) < tol:
            break
    return b


def _lpp(y, X, b, off=None):
    off = np.zeros(len(y)) if off is None else off
    p = np.clip(1 / (1 + np.exp(-(X @ b + off))), 1e-12, 1 - 1e-12)
    W = p * (1 - p)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(X.T @ (X * W[:, None]))[1])


def _lpp_restringida(y, X, j, valor):
    otros = np.delete(X, j, axis=1)
    b = np.insert(_firth_ajuste(y, otros, offset=X[:, j] * valor), j, valor)
    return _lpp(y, X, b)


def firth(df, y, xs):
    d = df[[y] + xs].dropna()
    Y = d[y].astype(float).to_numpy()
    X = np.column_stack([np.ones(len(d))] + [d[c].astype(float).to_numpy() for c in xs])
    b = _firth_ajuste(Y, X)
    l = _lpp(Y, X, b)
    q = stats.chi2.ppf(0.95, 1)
    filas = []
    for j, nombre in enumerate(["Intercepto"] + xs):
        p = stats.chi2.sf(max(2 * (l - _lpp_restringida(Y, X, j, 0.0)), 0), 1)
        f = lambda v: 2 * (l - _lpp_restringida(Y, X, j, v)) - q
        try:
            li = optimize.brentq(f, b[j] - 15, b[j]); ls = optimize.brentq(f, b[j], b[j] + 15)
        except ValueError:
            li = ls = np.nan
        filas.append(dict(termino=nombre, B=b[j], OR=np.exp(b[j]), IC_inf=np.exp(li), IC_sup=np.exp(ls), p=p))
    return pd.DataFrame(filas)


def logit_ml(df, y, xs):
    import statsmodels.api as sm
    d = df[[y] + xs].dropna()
    X = sm.add_constant(d[xs].astype(float))
    m = sm.Logit(d[y].astype(float), X).fit(disp=0)
    ci = m.conf_int()
    return pd.DataFrame({"termino": ["Intercepto"] + xs, "B": m.params.values, "OR": np.exp(m.params.values),
                         "IC_inf": np.exp(ci[0].values), "IC_sup": np.exp(ci[1].values), "p": m.pvalues.values})


def potencia_fisher(n1, n0, p0, p1, simulaciones=C.SIMULACIONES_POTENCIA, semilla=C.SEMILLA):
    rng = np.random.default_rng(semilla)
    r = 0
    for _ in range(simulaciones):
        a = rng.binomial(n1, p1); c = rng.binomial(n0, p0)
        r += stats.fisher_exact([[a, n1 - a], [c, n0 - c]])[1] < C.ALFA
    return r / simulaciones

# ═════════════════════════════════════ Panel de expertos ═══════════════════════════════

def aiken_v(x, c=5):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.sum(x - 1) / (len(x) * (c - 1)))


def aiken_ic(v, n, c=5, z=1.959963984540054):
    nk = n * (c - 1)
    centro = 2 * nk * v + z ** 2
    radio = z * math.sqrt(4 * nk * v * (1 - v) + z ** 2)
    den = 2 * (nk + z ** 2)
    return (centro - radio) / den, (centro + radio) / den


def kendall_w(m):
    m = np.asarray(m, float)
    m = m[~np.isnan(m).any(1)]
    j, n = m.shape
    R = np.vstack([stats.rankdata(f) for f in m]).sum(0)
    S = float(np.sum((R - R.mean()) ** 2))
    T = sum(float(np.sum(cnt ** 3 - cnt)) for cnt in (np.unique(f, return_counts=True)[1] for f in m))
    W = 12 * S / (j ** 2 * (n ** 3 - n) - j * T)
    chi2 = j * (n - 1) * W
    return W, chi2, n - 1, float(stats.chi2.sf(chi2, n - 1))
