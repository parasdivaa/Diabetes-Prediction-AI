import joblib
import numpy as np

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict(
    pregnancies,
    glucose,
    bloodpressure,
    skin,
    insulin,
    bmi,
    pedigree,
    age,
):

    data = np.array([[
        pregnancies,
        glucose,
        bloodpressure,
        skin,
        insulin,
        bmi,
        pedigree,
        age
    ]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)

    return prediction[0], probability[0][1]