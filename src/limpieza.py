import re
import unicodedata

equivalencias = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}


def quitar_acentos(texto):
    descompuesto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")


def tokens_basicos(texto):
    return re.findall(r"[^\W\d_]+", texto.lower())


def normalizar_token(token):
    if any(c.isalpha() for c in token):
        token = "".join(equivalencias.get(c, c) for c in token)
    return re.sub(r"(.)\1{2,}", r"\1", token)


def tokens_normalizados(texto):
    texto = quitar_acentos(texto.lower())
    tokens = re.findall(r"[a-z0-9@$]+", texto)
    return [normalizar_token(t) for t in tokens]


def normalizar_texto(texto):
    return " ".join(tokens_normalizados(texto))
