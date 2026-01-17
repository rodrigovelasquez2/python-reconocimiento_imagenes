import cv2
import numpy as np
# Modelo
modelo= cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
print(modelo)

# Imagen
image = cv2.imread('ROSTROS.png')
grises= cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

#Parametros
scaleFactor =1.1
mineNeighbors=5
minSize=(30,30)
maxSize=(200,200)

rostros = modelo.detectMultiScale(grises,scaleFactor=1.1,)

for (x,y,w,h) in rostros:
    cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)

# Resultados:
cv2.imshow('Imagen de prueba',image)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Explicacion de los parametros:
# grises : Sera la imagen en escala de grises que el algoritmo analizara
# scaleFactor : que tanto se reducira la imagen para su analis, el 1.1 es el 10%, valor mas alto se pierde la deteccion, valor muy pequeño dara falsos positivos (Tema Piramide de imagen)
# mineNeighbors : Neighbors son vecinos, quiere decir que todos los recuadros delimitarores vecinos hace que todo esto sea uno solo para que lo detecte, un valor mas alto dara falsos positivos y uno menor no reconocera
# minSize : Es una condicion de que tamaño como minimo tiene que tener para ser analizado
# maxSize : Es la condicion de que tamaño como maximo tiene que tener para ser analizado
