import csv
import os
import re
import sys

raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def limpiar(texto):
    texto = re.sub(r"https?://\S+", " ", texto)
    texto = re.sub(r"@\w+", " ", texto)
    texto = re.sub(r"&#?\w+;", " ", texto)
    texto = re.sub(r"\brt\b\s*:?", " ", texto, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", texto).strip()


def convertir(entrada, salida):
    vistos = set()
    filas = []
    with open(entrada, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            texto = limpiar(fila["tweet"])
            if texto == "" or texto in vistos:
                continue
            vistos.add(texto)
            filas.append([texto, 0 if fila["class"] == "2" else 1])
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["texto", "etiqueta"])
        w.writerows(filas)
    return len(filas)


if __name__ == "__main__":
    entrada = sys.argv[1] if len(sys.argv) > 1 else os.path.join(raiz, "datos", "labeled_data.csv")
    salida = os.path.join(raiz, "datos", "comentarios.csv")
    print("comentarios guardados en datos/comentarios.csv:", convertir(entrada, salida))
