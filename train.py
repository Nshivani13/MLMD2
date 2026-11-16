#STEP 1:Import libraries

import pandas as pd
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import(
f1_score,
accuracy_score,
classification_report,
confusion_matrix
)
#STEP 2:Load datasets
data=load_breast_cancer()
X = pd.DataFrame(
  data.data,
  columns=data.feature_names
)
y=pd.Series(data.target,name="target")
print("Dataset shape:",X.shape)
print("\nFirst 5 rows:")
print(X.head())

print("\nTarget values:")
print(y.value_counts())

#STEP 3:Split dataset

X_train,X_test,y_train,y_test=train_test_split(
  X,
  y,
  test_size=0.20,
  random-state=42,
stratify=y
)

print("\nTraining samples:",X_train.shape[0])
print("Testing samples:",X_test.shape[0])

#STEP 4:Define classification algorithms

models = {
  "Logistic Regression":LogisticRegression(
    max_iter=5000
  ),
  "KNN":KNeighborsClassifier(),

  "Decision Tree":DecisionTreeClassifier(
    random_state=42
  ),
  "Random Forest":RandomForestClassifier(
    random_state=42
  ),

  "SVM":SVC()
}

#STEP 5:Define hyperparameter grids

param_grids={

"Logistic Regression":{
  "model__C":[0.1,1,10],
  "model__solver":["liblinear"]
},
  "KNN":{
    "model__n_neighbors":[3,5,7,9],
    "model__weights":["uniform","distance"]
  },
  "Decision Tree":{
    "model__n_estimators":[100,200],
    "model__max_depth":[None,5,10],
    "model__min_samples_split":[2,5]
  },
  "SVM":{
    "model__C":[0.1,1,10],
    "model__kernel":["linear","rbf"],
    "model__gamma":["scale","auto"]
  }
}
#STEP 6:Run GridSearchCV for every algorithm

results=[]
best_models={}

for mode_name,model in models.items():

  print("\n" "+"*60)
  print("Running:",model_name)
  print("="*60)

pipeline=Pipeline([
  ("scaler",StandardScaler()),
  ("model",model)
])

grid_search=GridSearchCV(
  estimator=pipeline,
  param_grid=param_grids[model_name],
  scoring="f1",
  cv=5,
  n_jobs=-1
)

grid_search.fit(X_train,y_train)

best_models[model_name]=grid_search.best_estimator_

results.append({
  "Model":model_name,
  "Best F1 Score":grid_search.best_score_,
  "Best Parameters":grid_search.best_params_
})
print("Best F1 Score:",
     round(grid_search.best_score_,4))

print("Best Parameters:",
     grid_search.best_params_)
#STEP 7:Compare all models

results_
  
