import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('C:\\Users\\Hp\\Desktop\\data science project\\Iris.csv')
x=df['SepalLengthCm']
y=df['PetalLengthCm']
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train.values.reshape(-1,1),y_train)
y_pred=model.predict(x_test.values.reshape(-1,1))
r2_score(y_test,y_pred)
from sklearn.metrics import mean_squared_error
mse=mean_squared_error(y_test,y_pred)
print("mean squared error:",mse)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np

x = df[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = df["Species"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Create and train Logistic Regression model
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)

# Make predictions
y_pred = model.predict(x_test)


# Example: predict for a new flower
sample = [[5.1, 3.5, 1.4, 0.2]]  # sepal length, sepal width, petal length, petal width
prediction = model.predict(sample)
print("Prediction:", prediction[0])

plt.show()
import pickle
with open('Logistic_regression.pkl','wb') as file:
  pickle.dump(model,file)
  print("model saved successfully as 'Logistic_regression.pkl'")