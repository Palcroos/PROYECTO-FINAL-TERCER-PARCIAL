import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline

from limpieza import normalizar_texto, tokens_basicos, tokens_normalizados


def cargar_lista(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        palabras = [linea.strip().lower() for linea in f if linea.strip()]
    return set(palabras)


def construir_lexicon(textos, etiquetas, tokenizador, minimo=3, proporcion=0.95):
    en_ofensivos = Counter()
    en_total = Counter()
    for texto, etiqueta in zip(textos, etiquetas):
        for palabra in set(tokenizador(texto)):
            en_total[palabra] += 1
            if etiqueta == 1:
                en_ofensivos[palabra] += 1
    lexicon = set()
    for palabra, n in en_ofensivos.items():
        if n >= minimo and n / en_total[palabra] >= proporcion and len(palabra) > 2:
            lexicon.add(palabra)
    return lexicon


def lexicon_normalizado(lexicon):
    resultado = set()
    for palabra in lexicon:
        resultado.update(tokens_normalizados(palabra))
    return resultado


def detectar_con_lista(textos, lexicon, tokenizador):
    resultado = []
    for texto in textos:
        encontrada = any(t in lexicon for t in tokenizador(texto))
        resultado.append(1 if encontrada else 0)
    return resultado


def crear_clasificador(c):
    vectorizador = TfidfVectorizer(preprocessor=normalizar_texto, analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    modelo = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
    return make_pipeline(vectorizador, modelo)


def metricas(reales, predichos):
    tn, fp, fn, tp = confusion_matrix(reales, predichos, labels=[0, 1]).ravel()
    return {"precision": precision_score(reales, predichos, zero_division=0),
            "recall": recall_score(reales, predichos, zero_division=0),
            "f1": f1_score(reales, predichos, zero_division=0),
            "accuracy": accuracy_score(reales, predichos),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def censurar_texto(texto, lexicon_norm):
    def reemplazo(coincidencia):
        palabra = coincidencia.group(0)
        if any(t in lexicon_norm for t in tokens_normalizados(palabra)):
            return "*" * len(palabra)
        return palabra
    return re.sub(r"[^\W_]+", reemplazo, texto)
