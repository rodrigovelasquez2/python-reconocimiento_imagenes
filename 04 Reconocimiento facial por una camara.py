import cv2

capturaCamara = cv2.VideoCapture(0)
clasificadorImagenes=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

while True:
    rectangulo,frame = capturaCamara.read()
    grises = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    deteccionRostros = clasificadorImagenes.detectMultiScale(grises,1.3,5)

    for(x,y,w,h) in deteccionRostros:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
    cv2.imshow("Reconociendo rostros",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
capturaCamara.release()
cv2.destroyAllWindows()

# Comentarios:
# Linea de codigos :
# 1: Importacion de la libreria OPEN CV2
# 3: Se captura la camara y se guarda lo capturado a travez del metodo VideoCapture, el 0 es detectar la camara y saber que es un video
# 4: Se declara el nombre de clasificador de imagenes entrenado del haarscade con todo su extension.xml
# 6: while
# 7: se crea dos variables (rectangulo,frame) donde leera lo capturado de la camara a travez del metodo read()
# 8: convierte la imagen LEIDA a escala de grises, solicita como parametro el frame
# 9: Detectara el rostro a travez del clasificador de imagenes haarscade que se guardo en una variable, solicita como parametro, la imagen en grises, el % es gradual, el 5 es la deteccion de otros rectangulos, puede variar
# 11: for: recorrera las coordenas de x y y cada esquina de la imagen
# 12: Dibujara un rectangulo encima del frame, para luego colorearlo a verde el rectangulo
# 15: If: Condicional de cierre del video cuando se accione la letra q
# 17 y 18 : destruira las todas las ventanas una vez se accione la condicion de cerrar la ventana con la letra q
