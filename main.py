from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("gofood_price_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    is_discount = float(data["is_discount"])
    discount_price = float(data["discount_price"])

    prediction = model.predict([[is_discount, discount_price]])[0]

    return jsonify({
        "predicted_price": round(prediction, 2)
    })

if __name__ == "__main__":
    app.run(port=8000)


