"""
Reconstrucción del flujo analítico de la tesis (Apéndice B) y verificación del número de
conglomerados y de la estabilidad de los perfiles en el espacio fusionado (Apéndice G).

Uso:  python reconstruccion_flujo.py ASRS_DBOnline.csv
Salidas: tabla_G1_k_fusion.csv, tabla_G2_jaccard.csv, verificacion.txt
"""
import sys
RUTA_CSV = sys.argv[1] if len(sys.argv) > 1 else "ASRS_DBOnline.csv"
import re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
raw = pd.read_csv(RUTA_CSV, header=[0,1], dtype=str)
raw = raw[raw.iloc[:,0].str.match(r"^\d+$", na=False)].reset_index(drop=True)
cols = {f"{a}.{b}": raw[(a,b)] for a,b in raw.columns}
def col(n): return cols[n].fillna("")
txt = (col("Report 1.Narrative")+" "+col("Report 2.Narrative")).str.strip()

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_mutual_info_score
SK=set(ENGLISH_STOP_WORDS)
DOMINIO={'aircraft','flight','pilot','captain','crew','officer','plane','airplane','captains','crews','flights'}
MARK=re.compile(r'z{2,}\w*|x{2,}\w*')
def analizador(t):
    t=re.sub(r'[^a-z]+',' ',t.lower())
    return [w for w in t.split() if len(w)>=3 and w not in SK|DOMINIO and not MARK.fullmatch(w)]
SEED=42
def bloque_texto(n_comp=50):
    v=TfidfVectorizer(analyzer=analizador,min_df=5,max_df=0.6,sublinear_tf=True); X=v.fit_transform(txt)
    svd=TruncatedSVD(n_comp,random_state=SEED); Z=svd.fit_transform(X)
    return normalize(Z), svd.explained_variance_ratio_.sum(), X.shape
CAMPOS=['flight phase','anomaly','detector','human factors','function','aircraft operator','operating under far part','reporter organization']
def campos_estructurados(excluir=()):
    out=[]
    for c in cols:
        last=c.split('.')[-1].strip().lower()
        if last in CAMPOS and last not in excluir: out.append(c)
    return out
def bloque_estructurado(excluir=(), n_comp=50):
    cs=campos_estructurados(excluir); filas=[]
    for i in range(len(raw)):
        s=set()
        for c in cs:
            v=cols[c].iloc[i]
            if isinstance(v,str):
                for x in v.split(';'):
                    x=x.strip()
                    if x: s.add(c.split('.')[-1].strip()+': '+x)
        filas.append(s)
    cats=sorted(set().union(*filas)); ix={k:j for j,k in enumerate(cats)}
    B=np.zeros((len(filas),len(cats)))
    for i,s in enumerate(filas):
        for k in s: B[i,ix[k]]=1
    svd=TruncatedSVD(min(n_comp,B.shape[1]-1),random_state=SEED); Z=svd.fit_transform(B)
    return normalize(Z), svd.explained_variance_ratio_.sum(), len(cats), B, cats
def fusion(Zs,Zt,ws=0.5):
    return np.hstack([Zs*np.sqrt(ws), Zt*np.sqrt(1-ws)])
def kmeans(X,k=6,seed=SEED,n_init=50):
    return KMeans(n_clusters=k,init='k-means++',n_init=n_init,random_state=seed).fit(X)
def estabilidad(X,k=6,B=30,n_init=50,seed=SEED):
    ref=kmeans(X,k,seed,n_init).labels_; rng=np.random.default_rng(seed); a=[]
    for b in range(B):
        idx=rng.choice(len(X),len(X),replace=True)
        lab=kmeans(X[idx],k,int(rng.integers(1e9)),n_init).labels_
        a.append(adjusted_rand_score(ref[idx],lab))
    return np.mean(a),np.std(a,ddof=1)


def gap(Z, k, inercia, rng, Bref=20):
    Zc = Z - Z.mean(0); _, _, Vt = np.linalg.svd(Zc, full_matrices=False); P_ = Zc @ Vt.T
    lo, hi = P_.min(0), P_.max(0); logs = []
    for _ in range(Bref):
        ref = rng.uniform(lo, hi, size=P_.shape) @ Vt + Z.mean(0)
        logs.append(np.log(kmeans(ref, k, int(rng.integers(1e9)), 5).inertia_))
    logs = np.array(logs); return logs.mean() - np.log(inercia), logs.std(ddof=1) * np.sqrt(1 + 1 / Bref)

def estab(Z, k, B=30, n_init=50):
    ref = kmeans(Z, k).labels_; rng = np.random.RandomState(SEED); a = []
    for b in range(B):
        idx = rng.choice(len(Z), len(Z), replace=True)
        a.append(adjusted_rand_score(ref[idx], kmeans(Z[idx], k, SEED + b, n_init).labels_))
    return np.mean(a), np.std(a, ddof=1)

if __name__ == "__main__":
    out = []
    Zt, vt, sh = bloque_texto(); Zs, vs, nc, B, cats = bloque_estructurado(); X = fusion(Zs, Zt)
    out.append(f"TF-IDF {sh}  (tesis: 1.003 x 3.240) | LSA varianza {vt:.3f} (tesis 0,207)")
    out.append(f"Bloque estructurado: {nc} categorías (tesis 155), varianza SVD {vs:.3f} (tesis 0,884)")
    pp = cols['Assessments.Primary Problem'].fillna('NA')
    out.append(f"AMI texto {adjusted_mutual_info_score(pp, kmeans(Zt).labels_):.3f} (tesis 0,095)")
    for k in range(3, 9):
        l = kmeans(Zt, k).labels_
        out.append(f"Tabla 13 K={k}: silueta {silhouette_score(Zt, l):.4f} CH {calinski_harabasz_score(Zt, l):.1f} DB {davies_bouldin_score(Zt, l):.3f}")
    rng0 = np.random.default_rng(SEED); filas = []
    for k in range(3, 11):
        m = kmeans(X, k); l = m.labels_; g, gs = gap(X, k, m.inertia_, rng0); e, es = estab(X, k)
        filas.append(dict(K=k, silueta=silhouette_score(X, l), CH=calinski_harabasz_score(X, l),
                          DB=davies_bouldin_score(X, l), gap=g, gap_s=gs, ARI=e, ARI_de=es,
                          tam_min=int(np.bincount(l).min())))
    pd.DataFrame(filas).to_csv("tabla_G1_k_fusion.csv", index=False)
    l6 = kmeans(X, 6).labels_
    rng = np.random.RandomState(SEED); Bn = 100; J = np.zeros((Bn, 6))
    for b in range(Bn):
        idx = rng.choice(len(X), len(X), replace=True); u = np.unique(idx)
        lb = kmeans(X[idx], 6, SEED + b, 10).predict(X[u])
        for c in range(6):
            A = set(u[l6[u] == c])
            J[b, c] = max(len(A & set(u[lb == d])) / len(A | set(u[lb == d])) for d in range(6))
    pd.DataFrame({"conglomerado": range(6), "n": np.bincount(l6), "jaccard": J.mean(0),
                  "de": J.std(0, ddof=1), "prop_disuelto": (J < 0.5).mean(0)}).to_csv("tabla_G2_jaccard.csv", index=False)
    obs = silhouette_score(X, l6); rng = np.random.default_rng(SEED); nul = []
    for r in range(100):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        nul.append(silhouette_score(Xp, kmeans(Xp, 6, int(rng.integers(1e9)), 5).labels_))
    nul = np.array(nul)
    out.append(f"Prueba nula: silueta {obs:.4f}; nula media {nul.mean():.4f}; P95 {np.percentile(nul, 95):.4f}; p {(1 + (nul >= obs).sum()) / 101:.4f}")
    open("verificacion.txt", "w").write("\n".join(out)); print("\n".join(out))
