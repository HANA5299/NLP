from flask import Flask, request, jsonify
import joblib

model = joblib.load("sentiment_model.pkl")


app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Sentiment API is running ✅"})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    try:
        if request.method == "GET":
            sample = request.args.get("text", "")
            if not sample:
                return jsonify({"error": "No text provided in query string"}), 400
            prediction = model.predict([sample])[0]
            return jsonify({"input_text": sample, "predicted_sentiment": str(prediction)})

        elif request.method == "POST":
            data = request.get_json(force=True)
            tweet = data.get("text", "")
            if not tweet:
                return jsonify({"error": "No text provided"}), 400
            prediction = model.predict([tweet])[0]
            return jsonify({"input_text": tweet, "predicted_sentiment": str(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
