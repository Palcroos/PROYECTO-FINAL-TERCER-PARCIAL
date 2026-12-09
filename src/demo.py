import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detectores import censurar_texto

raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
archivo = os.path.join(raiz, "resultados", "modelo.pkl")

if not os.path.exists(archivo):
    sys.exit("primero ejecuta: python src/ejecutar.py")

with open(archivo, "rb") as f:
    datos = pickle.load(f)

comentarios = sys.argv[1:]
if not comentarios:
    comentarios = ["me encanto la pelicula, el final estuvo genial", "pesimo servicio, no vuelvo"]

for comentario in comentarios:
    probabilidad = datos["clasificador"].predict_proba([comentario])[0][1]
    ofensivo = probabilidad >= 0.5
    salida = censurar_texto(comentario, datos["lexicon"]) if ofensivo else comentario
    print("entrada:      ", comentario)
    print("ofensivo:     ", "si" if ofensivo else "no", "(probabilidad " + str(round(probabilidad, 3)) + ")")
    print("salida:       ", salida)
    print()
