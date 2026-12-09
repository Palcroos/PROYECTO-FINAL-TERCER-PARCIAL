import csv
import os
import sys
import tempfile

raiz = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(raiz, "src"))

from convertir_davidson import convertir, limpiar
from detectores import censurar_texto, construir_lexicon, crear_clasificador, detectar_con_lista, metricas
from ejecutar import dividir, leer_datos
from limpieza import normalizar_texto, tokens_basicos, tokens_normalizados

ejemplo = os.path.join(raiz, "datos", "ejemplo_sintetico.csv")


def prueba_normalizar_numeros_por_letras():
    assert normalizar_texto("1d10t4") == "idiota"


def prueba_normalizar_letras_repetidas():
    assert normalizar_texto("idiiiota") == "idiota"


def prueba_normalizar_acentos_y_mayusculas():
    assert normalizar_texto("ESTÚPIDO") == "estupido"


def prueba_numeros_solos_no_se_cambian():
    assert normalizar_texto("en 2024") == "en 2024"


def prueba_texto_vacio_y_simbolos():
    assert normalizar_texto("") == ""
    assert normalizar_texto("!!! ??? ...") == ""
    assert detectar_con_lista([""], {"idiota"}, tokens_basicos) == [0]


def prueba_deteccion_por_palabra_completa():
    lexicon = {"ass"}
    assert detectar_con_lista(["the class is great"], lexicon, tokens_basicos) == [0]
    assert detectar_con_lista(["what an ass"], lexicon, tokens_basicos) == [1]


def prueba_la_limpieza_encuentra_palabras_disfrazadas():
    lexicon = {"idiota"}
    assert detectar_con_lista(["eres un 1d10t4"], lexicon, tokens_basicos) == [0]
    assert detectar_con_lista(["eres un 1d10t4"], lexicon, tokens_normalizados) == [1]


def prueba_censura():
    assert censurar_texto("eres un idiota", {"idiota"}) == "eres un ******"
    assert censurar_texto("eres un 1d10t4", {"idiota"}) == "eres un ******"
    assert censurar_texto("hola amigo", {"idiota"}) == "hola amigo"


def prueba_lexicon_usa_solo_lo_que_se_le_da():
    textos = ["eres idiota"] * 4 + ["hola amigo"] * 4
    etiquetas = [1] * 4 + [0] * 4
    lexicon = construir_lexicon(textos, etiquetas, tokens_basicos, minimo=3)
    assert "idiota" in lexicon
    assert "hola" not in lexicon


def prueba_metricas_caso_conocido():
    m = metricas([1, 1, 0, 0], [1, 0, 0, 1])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def prueba_division_sin_mezclar_conjuntos():
    textos, etiquetas, descartados = leer_datos(ejemplo)
    x_train, x_val, x_test, y_train, y_val, y_test = dividir(textos, etiquetas)
    assert len(x_train) + len(x_val) + len(x_test) == len(textos)
    assert not (set(x_train) & set(x_test))
    assert not (set(x_train) & set(x_val))
    assert not (set(x_val) & set(x_test))


def prueba_clasificador_entrena_y_predice():
    textos, etiquetas, descartados = leer_datos(ejemplo)
    x_train, x_val, x_test, y_train, y_val, y_test = dividir(textos, etiquetas)
    modelo = crear_clasificador(1)
    modelo.fit(x_train, y_train)
    predicciones = modelo.predict(x_test)
    assert len(predicciones) == len(x_test)
    assert set(predicciones) <= {0, 1}


def prueba_resultados_reproducibles():
    textos, etiquetas, descartados = leer_datos(ejemplo)
    a = dividir(textos, etiquetas)
    b = dividir(textos, etiquetas)
    assert a[0] == b[0] and a[2] == b[2]


def prueba_datos_invalidos():
    with tempfile.TemporaryDirectory() as carpeta:
        archivo = os.path.join(carpeta, "malo.csv")
        with open(archivo, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["texto", "etiqueta"])
            for i in range(10):
                w.writerow(["comentario " + str(i), 0])
        try:
            leer_datos(archivo)
        except ValueError:
            return
    raise AssertionError("debia fallar con pocos datos")


def prueba_filas_malas_se_descartan():
    with tempfile.TemporaryDirectory() as carpeta:
        archivo = os.path.join(carpeta, "mezcla.csv")
        with open(archivo, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["texto", "etiqueta"])
            for i in range(30):
                w.writerow(["bueno " + str(i), 0])
                w.writerow(["malo " + str(i), 1])
            w.writerow(["", 1])
            w.writerow(["bueno 1", 0])
            w.writerow(["algo", "x"])
        textos, etiquetas, descartados = leer_datos(archivo)
        assert len(textos) == 60 and descartados == 3


def prueba_conversion_quita_usuarios_y_enlaces():
    assert limpiar("RT @alguien: hola http://x.co/abc &amp; adios") == "hola adios"
    with tempfile.TemporaryDirectory() as carpeta:
        entrada = os.path.join(carpeta, "entrada.csv")
        salida = os.path.join(carpeta, "salida.csv")
        with open(entrada, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["", "count", "class", "tweet"])
            w.writerow([0, 3, 2, "@usuario1 buen dia"])
            w.writerow([1, 3, 1, "mensaje ofensivo de prueba"])
            w.writerow([2, 3, 0, "otro mensaje de prueba"])
        assert convertir(entrada, salida) == 3
        with open(salida, encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        assert [fila["etiqueta"] for fila in filas] == ["0", "1", "1"]
        assert "usuario1" not in filas[0]["texto"]


pruebas = [v for k, v in sorted(globals().items()) if k.startswith("prueba_")]
fallos = 0
for prueba in pruebas:
    try:
        prueba()
        print("ok    ", prueba.__name__)
    except Exception as error:
        fallos += 1
        print("fallo ", prueba.__name__, repr(error))
print("\n" + str(len(pruebas) - fallos) + " de " + str(len(pruebas)) + " pruebas correctas")
sys.exit(1 if fallos else 0)
