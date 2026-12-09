import csv
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from detectores import (cargar_lista, construir_lexicon, lexicon_normalizado, detectar_con_lista,
                        crear_clasificador, metricas)
from limpieza import tokens_basicos, tokens_normalizados

raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
semilla = 42


def ruta(relativa):
    return os.path.join(raiz, relativa)


def leer_datos(archivo):
    textos = []
    etiquetas = []
    vistos = set()
    descartados = 0
    with open(archivo, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            texto = (fila.get("texto") or "").strip()
            etiqueta = (fila.get("etiqueta") or "").strip()
            if texto == "" or etiqueta not in ["0", "1"] or texto in vistos:
                descartados += 1
                continue
            vistos.add(texto)
            textos.append(texto)
            etiquetas.append(int(etiqueta))
    if len(textos) < 40:
        raise ValueError("hacen falta al menos 40 comentarios validos, hay " + str(len(textos)))
    if len(set(etiquetas)) < 2:
        raise ValueError("el archivo debe tener comentarios ofensivos (1) y no ofensivos (0)")
    return textos, etiquetas, descartados


def dividir(textos, etiquetas):
    x_train, x_resto, y_train, y_resto = train_test_split(textos, etiquetas, test_size=0.4, random_state=semilla, stratify=etiquetas)
    x_val, x_test, y_val, y_test = train_test_split(x_resto, y_resto, test_size=0.5, random_state=semilla, stratify=y_resto)
    return x_train, x_val, x_test, y_train, y_val, y_test


def grafica_metricas(filas):
    nombres = [f["detector"] for f in filas]
    figura, eje = plt.subplots(figsize=(8, 4))
    for k, metrica in enumerate(["precision", "recall", "f1"]):
        posiciones = [i + (k - 1) * 0.25 for i in range(len(nombres))]
        eje.bar(posiciones, [f[metrica] for f in filas], 0.25, label=metrica)
    eje.set_xticks(range(len(nombres)))
    eje.set_xticklabels(nombres, fontsize=8)
    eje.set_ylim(0, 1.05)
    eje.set_title("detectores en el conjunto de prueba")
    eje.legend()
    figura.tight_layout()
    figura.savefig(ruta("resultados/grafica_metricas.png"), dpi=120)
    plt.close(figura)


def grafica_matriz(m):
    figura, eje = plt.subplots(figsize=(4, 4))
    valores = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    eje.imshow(valores, cmap="Blues")
    for i in range(2):
        for j in range(2):
            eje.text(j, i, valores[i][j], ha="center", va="center", fontsize=14)
    eje.set_xticks([0, 1])
    eje.set_xticklabels(["no ofensivo", "ofensivo"])
    eje.set_yticks([0, 1])
    eje.set_yticklabels(["no ofensivo", "ofensivo"])
    eje.set_xlabel("prediccion")
    eje.set_ylabel("real")
    eje.set_title("matriz de confusion del clasificador (prueba)")
    figura.tight_layout()
    figura.savefig(ruta("resultados/grafica_matriz_confusion.png"), dpi=120)
    plt.close(figura)


def grafica_palabras(textos, predicciones, lexicon_norm):
    cuenta = Counter()
    for texto, p in zip(textos, predicciones):
        if p == 1:
            for t in tokens_normalizados(texto):
                if t in lexicon_norm:
                    cuenta[t] += 1
    if not cuenta:
        print("no se encontraron palabras del lexicon en los comentarios marcados")
        return []
    top = cuenta.most_common(10)
    figura, eje = plt.subplots(figsize=(7, 4))
    eje.barh([p for p, n in reversed(top)], [n for p, n in reversed(top)])
    eje.set_xlabel("veces que aparece en comentarios marcados como ofensivos")
    eje.set_title("palabras ofensivas mas usadas")
    figura.tight_layout()
    figura.savefig(ruta("resultados/grafica_palabras_ofensivas.png"), dpi=120)
    plt.close(figura)
    return top


def main():
    archivo = sys.argv[1] if len(sys.argv) > 1 else ruta("datos/comentarios.csv")
    if not os.path.exists(archivo):
        archivo = ruta("datos/ejemplo_sintetico.csv")
        print("aviso: no existe datos/comentarios.csv, se usan datos sinteticos de ejemplo.")
        print("estos datos son solo para probar el codigo; no sirven para los resultados del informe.\n")
    nombre_datos = os.path.basename(archivo)
    os.makedirs(ruta("resultados"), exist_ok=True)

    textos, etiquetas, descartados = leer_datos(archivo)
    x_train, x_val, x_test, y_train, y_val, y_test = dividir(textos, etiquetas)
    print("datos:", nombre_datos, "| comentarios validos:", len(textos), "| descartados:", descartados, "| ofensivos:", sum(etiquetas))
    print("entrenamiento", len(x_train), "validacion", len(x_val), "prueba", len(x_test), "\n")

    lista = cargar_lista(ruta("datos/lista_palabras.txt"))
    if lista is not None:
        lexicon_base = lista
        lexicon_norm = lexicon_normalizado(lista)
    else:
        minimo = max(3, len(x_train) // 500)
        lexicon_base = construir_lexicon(x_train, y_train, tokens_basicos, minimo=minimo)
        lexicon_norm = construir_lexicon(x_train, y_train, tokens_normalizados, minimo=minimo)

    mejor_c = None
    mejor_f1 = -1
    for c in [0.1, 1, 10, 100]:
        modelo = crear_clasificador(c)
        modelo.fit(x_train, y_train)
        f1 = metricas(y_val, modelo.predict(x_val))["f1"]
        print("c =", c, "f1 en validacion =", round(f1, 4))
        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_c = c
    clasificador = crear_clasificador(mejor_c)
    clasificador.fit(x_train, y_train)
    print("c elegido con validacion:", mejor_c, "\n")

    detectores = [
        ("1 lista de palabras (linea base)", lambda t: detectar_con_lista(t, lexicon_base, tokens_basicos)),
        ("2 lista + limpieza del texto", lambda t: detectar_con_lista(t, lexicon_norm, tokens_normalizados)),
        ("3 clasificador (regresion logistica)", lambda t: list(clasificador.predict(t))),
    ]
    filas = []
    resultados_prueba = []
    print("detector".ljust(40) + "conjunto".ljust(12) + "precision".rjust(10) + "recall".rjust(8) + "f1".rjust(8) + "accuracy".rjust(10))
    for nombre, funcion in detectores:
        for conjunto, x, y in [("validacion", x_val, y_val), ("prueba", x_test, y_test)]:
            m = metricas(y, funcion(x))
            fila = {"datos": nombre_datos, "detector": nombre, "conjunto": conjunto}
            fila.update(m)
            filas.append(fila)
            if conjunto == "prueba":
                resultados_prueba.append(fila)
            print(nombre.ljust(40) + conjunto.ljust(12) + str(round(m["precision"], 3)).rjust(10) + str(round(m["recall"], 3)).rjust(8) + str(round(m["f1"], 3)).rjust(8) + str(round(m["accuracy"], 3)).rjust(10))

    campos = ["datos", "detector", "conjunto", "precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn"]
    with open(ruta("resultados/metricas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for fila in filas:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})

    predicciones_test = list(clasificador.predict(x_test))
    errores = [[t, r, p] for t, r, p in zip(x_test, y_test, predicciones_test) if r != p]
    with open(ruta("resultados/errores_prueba.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["texto", "etiqueta_real", "prediccion"])
        w.writerows(errores)

    grafica_metricas(resultados_prueba)
    grafica_matriz(resultados_prueba[2])
    todas = list(clasificador.predict(textos))
    grafica_palabras(textos, todas, lexicon_norm)

    with open(ruta("resultados/modelo.pkl"), "wb") as f:
        pickle.dump({"clasificador": clasificador, "lexicon": lexicon_norm}, f)
    print("\nguardado: metricas.csv, errores_prueba.csv, modelo.pkl y 3 graficas en resultados/")


if __name__ == "__main__":
    main()