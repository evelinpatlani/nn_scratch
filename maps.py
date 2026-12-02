# maps.py  ->  $ streamlit run maps.py
import pandas as pd
import numpy as np
import streamlit as st
from scipy import stats
import math

def circulo(num_datos = 100,R = 1, minimo = 0,maximo= 1, centro_lat = 0, centro_lon = 0):
  pi = math.pi
  r = R * np.sqrt(stats.truncnorm.rvs(minimo, maximo, size= num_datos)) * 10
  theta = stats.truncnorm.rvs(minimo, maximo, size= num_datos) * 2 * pi *10
  x = np.cos(theta) * r
  y = np.sin(theta) * r

  y = y.reshape((num_datos,1))
  x = x.reshape((num_datos,1))

  lat = np.round(centro_lat + y,3)
  lon = np.round(centro_lon + x,3)

  df = np.column_stack([lat,lon])
  return(df)

# Mismos 600 puntos (300 por pais) que usa neural_network_numpy.py (MODO = "entrenamiento")
N = 300
np.random.seed(7)
datos_1 = circulo(num_datos = N, R = 0.9, centro_lat = 23.634, centro_lon = -102.553)  # Mexico
datos_2 = circulo(num_datos = N, R = 1.5, centro_lat = 61.524, centro_lon = 105.319)   # Rusia

map_data = pd.DataFrame(np.concatenate([datos_1,datos_2]), columns=['lat', 'lon'])

# Create the title for the web app
st.title("Mexico - Rusia Map")
st.header("Using Streamlit and Mapbox")

st.map(map_data)
