import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from preprocessing import load_data, preprocess

print("Loading dataset...")

df = load_data("data/raw/diabetes.csv")

X_train, X_test, y_train, y_test = preprocess(df)

print("Dataset berhasil diproses")
print("Jumlah data train:", len(X_train))

params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("Training dimulai...")

try:
    grid.fit(X_train, y_train)

    print("Training selesai!")

    best_model = grid.best_estimator_

    joblib.dump(best_model, "models/model.pkl")

    print("Model berhasil disimpan!")

    print("Best Params:", grid.best_params_)

except Exception as e:
    print("ERROR SAAT TRAINING:")
    print(e)