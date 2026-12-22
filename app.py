
from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("neuron_model.pkl")
scaler = joblib.load("scaler.pkl")
actions = joblib.load("actions.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    values = request.json["features"]
    values = np.array(values).reshape(1, -1)
    values = scaler.transform(values)

    prediction = model.predict(values)[0]
    confidence = max(model.predict_proba(values)[0])

    return jsonify({
        "action": actions[prediction],
        "confidence": round(float(confidence) * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
