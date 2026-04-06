import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml

#Bağımlı / bağımsız veri
mnist = fetch_openml('mnist_784')
X = mnist.data
y = mnist.target

X = X.iloc[ :1000 , : ]
y = y.iloc[ :1000]

#Veri Ayrıştırma
X_train , X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2, random_state=42)

#Normalize
X_train = X_train / 255
X_test = X_test / 255

#Flatten
X_train = X_train.values
X_test = X_test.values

#Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

index = np.random.randint(0, len(X_test))
image = X_test[index].reshape(1,-1)
predictions = model.predict(image)
#SONUC

plt.imshow(X_test[index].reshape(28,28),cmap='gray')
plt.title(f'Sonuc : {predictions[0]}')
plt.show()