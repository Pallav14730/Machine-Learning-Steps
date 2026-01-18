# Importing Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression


# Load Data
dataset = pd.read_excel("DSA_Pattern_Wise_Problems.xlsx",engine="openpyxl")
X = dataset.iloc[:,[0,1]].values
y = dataset.iloc[:,-1].values


# Encoding the independent Variable that is "X"
ct = ColumnTransformer(transformers=[('encoder',OneHotEncoder(sparse_output=False),[0,1])], remainder="passthrough")
X = np.array(ct.fit_transform(X))



# Encoding the Dependent variable that is "y"
le = LabelEncoder()
y = le.fit_transform(y)


# Split Data into Train & Test
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)



# Scale the Features
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# Train the Model
model = LogisticRegression()
model.fit(X_train,y_train)


# Predicting the Results
y_pred = model.predict(X_test)
predict = np.round(y_pred).astype(int)
result = le.inverse_transform(predict)
print(result)