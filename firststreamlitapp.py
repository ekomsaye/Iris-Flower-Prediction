#Training Code
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib


iris = load_iris()

X = iris.data
y = iris.target

model = RandomForestClassifier(n_estimators=100,max_depth=6,max_features='sqrt',n_jobs=-1,random_state=8348)

model.fit(X, y)

joblib.dump(model, "iris_model.pkl")

print("Model saved successfully!")