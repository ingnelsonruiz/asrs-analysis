"""Registro de la verificación de cada cifra reconstruida frente al valor publicado en la tesis."""
import csv
from pathlib import Path

import asrs_config as C

ARCHIVO = C.RUTA_RESULTADOS / "verificacion_contra_tesis.csv"


def verificar(notebook, tabla, cifra, obtenido, tesis, tolerancia=0.0):
    """Compara una cifra con su valor en la tesis y la registra. Devuelve el estado."""
    try:
        dif = abs(float(obtenido) - float(tesis))
        estado = "exacta" if dif <= tolerancia + 1e-12 else "aproximada"
    except (TypeError, ValueError):
        dif, estado = "", ("exacta" if str(obtenido) == str(tesis) else "aproximada")
    C.RUTA_RESULTADOS.mkdir(exist_ok=True)
    filas = []
    if ARCHIVO.exists():
        with open(ARCHIVO, encoding="utf-8") as f:
            filas = [r for r in csv.DictReader(f) if not (r["tabla"] == tabla and r["cifra"] == cifra)]
    filas.append(dict(notebook=notebook, tabla=tabla, cifra=cifra, obtenido=obtenido, tesis=tesis,
                      diferencia=dif, estado=estado))
    with open(ARCHIVO, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["notebook", "tabla", "cifra", "obtenido", "tesis", "diferencia", "estado"])
        w.writeheader(); w.writerows(filas)
    print(f"[{estado:10s}] {tabla} · {cifra}: obtenido {obtenido} | tesis {tesis}")
    return estado
