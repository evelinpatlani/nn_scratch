# neural_network_numpy.py
# Reto maps: red neuronal en numpy desde cero (Mexico = 0, Rusia = 1)
# Basado en el codigo de la sesion 3 (excel demo)

from scipy import stats
import numpy as np
import math
import matplotlib.pyplot as plt
import random

# ------------------------------------------------------------------
# MODO = "validacion"    -> 20 puntos GPS (10 Mexico + 10 Rusia), pesos constantes
#                           (0.75 / 0.25) y 2 epochs, para comparar contra el Excel.
# MODO = "entrenamiento" -> 600 puntos GPS (300 Mexico + 300 Rusia), pesos aleatorios.
# ------------------------------------------------------------------
MODO = "validacion"

# 20 puntos GPS (lat, lon) de validacion: 10 de Mexico y 10 de Rusia (los mismos del Excel)
X_VALIDACION = np.array([
 [   25.815,  -101.821],
 [   17.368,  -106.979],
 [   27.792,  -106.274],
 [   16.312,  -103.045],
 [   30.931,   -97.525],
 [   19.212,   -98.172],
 [   29.457,  -103.952],
 [   25.738,  -101.799],
 [   20.991,   -99.120],
 [   26.586,   -97.351],
 [   71.973,    95.471],
 [   69.968,   109.978],
 [   61.479,   106.360],
 [   46.539,   105.748],
 [   64.465,   106.062],
 [   67.820,    99.255],
 [   55.815,    96.649],
 [   69.303,    93.813],
 [   53.455,    94.861],
 [   51.905,    99.779]])

sigmoid = (
  lambda x:1 / (1 + np.exp(-x)),
  lambda x:x * (1 - x)
  )

def derivada_relu(x):
  x[x<=0] = 0
  x[x>0] = 1
  return x

relu = (
  lambda x: x * (x > 0),
  lambda x:derivada_relu(x)
  )

# Genera puntos GPS (lat, lon) en forma de circulo alrededor de un centro.
# R controla el radio (en grados): el radio maximo es R * 10.
def circulo(num_datos = 100,R = 1, minimo = 0,maximo= 1, centro_lat = 0, centro_lon = 0):
  pi = math.pi
  r = R * np.sqrt(stats.truncnorm.rvs(minimo, maximo, size= num_datos)) * 10
  theta = stats.truncnorm.rvs(minimo, maximo, size= num_datos) * 2 * pi *10
  x = np.cos(theta) * r
  y = np.sin(theta) * r

  y = y.reshape((num_datos,1))
  x = x.reshape((num_datos,1))

  # latitud = centro + y ; longitud = centro + x
  # Redondeamos a 3 decimales para que no cause un Overflow
  lat = np.round(centro_lat + y,3)
  lon = np.round(centro_lon + x,3)

  df = np.column_stack([lat,lon])
  return(df)


def mse(Ypredich, Yreal):

  # Calculamos el error
  x = (np.array(Ypredich) - np.array(Yreal)) ** 2
  x = np.mean(x)
  # Calculamos la derivada de la funcion
  y = np.array(Ypredich) - np.array(Yreal)
  return (x,y)


def entrenamiento(epoch, X,Y, red_neuronal, lr = 0.01):

  # Output guardara el resultado de cada capa
  # En la capa 1, el resultado es el valor de entrada
  output = [X]
  for num_capa in range(len(red_neuronal)):
    z = output[-1] @ red_neuronal[num_capa].W + red_neuronal[num_capa].b
    a = red_neuronal[num_capa].funcion_act[0](z)
    # Incluimos el resultado de la capa a output
    output.append(a)

  # Backpropagation

  back = list(range(len(output)-1))
  back.reverse()

  # Guardaremos el error de la capa en delta
  delta = []

  for capa in back:
    # Backprop #delta

    a = output[capa+1]

    if capa == back[0]:
      x = mse(a,Y)[1] * red_neuronal[capa].funcion_act[1](a)
      delta.append(x)

    else:
      x = delta[-1] @ W_temp * red_neuronal[capa].funcion_act[1](a)
      delta.append(x)

    W_temp = red_neuronal[capa].W.transpose()
    # Gradient Descent #
    red_neuronal[capa].b = red_neuronal[capa].b - np.mean(delta[-1], axis = 0, keepdims = True) * lr
    red_neuronal[capa].W = red_neuronal[capa].W - output[capa].transpose() @ delta[-1] * lr

  return output[-1]

class capa():
  def __init__(self, n_neuronas_capa_anterior, n_neuronas, funcion_act, constante = True):
    self.funcion_act = funcion_act
    if constante:
      # Pesos constantes (para validar contra el Excel)
      self.b  = np.full((1,n_neuronas), 0.25).reshape(1,n_neuronas)
      self.W  = np.full((1,n_neuronas * n_neuronas_capa_anterior), 0.75).reshape(n_neuronas_capa_anterior,n_neuronas)
    else:
      # Pesos aleatorios
      self.b  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas).reshape(1,n_neuronas),3)
      self.W  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas * n_neuronas_capa_anterior).reshape(n_neuronas_capa_anterior,n_neuronas),3)


if MODO == "validacion":
  # ---- 20 puntos GPS: 10 de Mexico (Y=0) y 10 de Rusia (Y=1) ----
  N = 10
  X = X_VALIDACION
  epochs = 2
  constante = True
  lr = 0.001
else:
  # ---- 600 puntos GPS: 300 de Mexico (Y=0) y 300 de Rusia (Y=1) ----
  N = 300
  np.random.seed(7)
  datos_1 = circulo(num_datos = N, R = 0.9, centro_lat = 23.634, centro_lon = -102.553)  # Mexico
  datos_2 = circulo(num_datos = N, R = 1.5, centro_lat = 61.524, centro_lon = 105.319)   # Rusia
  X = np.concatenate([datos_1,datos_2])
  X = np.round(X,3)
  epochs = 1000
  constante = False
  lr = 0.00001

Y = [0] * N + [1] * N
Y = np.array(Y).reshape(len(Y),1)

neuronas = [2,4,8,1]
funciones_activacion = [relu,relu, sigmoid]
red_neuronal = []

for paso in list(range(len(neuronas)-1)):
  x = capa(neuronas[paso],neuronas[paso+1],funciones_activacion[paso], constante)
  red_neuronal.append(x)

error = []
predicciones = []

for epoch in range(0,epochs):
  ronda = entrenamiento(epoch, X = X ,Y = Y ,red_neuronal = red_neuronal, lr = lr)
  predicciones.append(ronda)
  temp = mse(np.round(predicciones[-1]),Y)[0]
  error.append(temp)
  if MODO == "validacion":
    print('===epoch', epoch, 'Y1 (Mexico) =====')
    print(predicciones[-1][0:N])
    print('===epoch', epoch, 'Y2 (Rusia) =====')
    print(predicciones[-1][N:N*2])

if MODO != "validacion":
  print('===final Y1 (Mexico) =====')
  print(predicciones[-1][0:N])
  print('===final Y2 (Rusia) =====')
  print(predicciones[-1][N:N*2])
  print('error final (mse con prediccion redondeada):', error[-1])
  exactitud = np.mean(np.round(predicciones[-1]) == Y)
  print('exactitud:', exactitud)

  epoch = list(range(0,epochs))
  plt.cla()
  plt.plot(epoch, error)
  plt.xlabel('epoch')
  plt.ylabel('error')
  plt.savefig('error.png')

  # ---- Pesos entrenados y prediccion de los 20 puntos de validacion ----
  # (se usan en la hoja "numpy validation N=20" del Excel)
  np.set_printoptions(precision=10, suppress=True, linewidth=200)
  for i in range(len(red_neuronal)):
    print('=== W capa', i, red_neuronal[i].W.shape)
    print(red_neuronal[i].W)
    print('=== b capa', i, red_neuronal[i].b.shape)
    print(red_neuronal[i].b)

  a = X_VALIDACION
  for i in range(len(red_neuronal)):
    a = red_neuronal[i].funcion_act[0](a @ red_neuronal[i].W + red_neuronal[i].b)
  print('=== prediccion de los 20 puntos de validacion ===')
  print(a)
