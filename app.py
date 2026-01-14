from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
model = load_model("and_gate_model.h5")

@app.route("/predict", methods=["POST"])
def predict():
    x = np.array(request.json["input"]).reshape(1,2)
    y = model.predict(x)[0][0]
    return jsonify({"prediction": int(y > 0.5)})

app.run(host="0.0.0.0", port=5000)
