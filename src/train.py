import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

df = pd.read_csv('Data/raw/Telco_Dataset.csv')

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

x = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']




x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2, random_state = 42)

numerical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy = "median")),
     ('scaler', StandardScaler()),
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy = 'most_frequent')),
    ('onehot', OneHotEncoder())
])


numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

preprocessor =ColumnTransformer([
    ('num', numerical_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])

accuracies = []
k_values = [1, 3, 5, 10, 25, 50, 100]
for k in k_values:
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('KNeighborsClassifier', KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)

    print(f"Accuracy (k={k}): {accuracy}")
    print(f"Classification Report (k={k}):")
    print(classification_report(y_test, y_pred))
    print(accuracies)

# Plot using x-axis as k and y-axis as accuracy
plt.plot(k_values, accuracies, marker='o')
plt.title('KNN Accuracy by k')
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.xticks(k_values)
plt.grid(True)
plt.show()

loaded_model = joblib.dump(model, "telco_churn_KNN_model.joblib")

print(
    model.score(x_test, y_test)
)

print(
    loaded_model.score(x_test, y_test)
)


    
