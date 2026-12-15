from pathlib import Path
import math
import os
import pickle as pkl

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "iris.pkl"

with MODEL_PATH.open("rb") as f:
    model = pkl.load(f)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

FEATURE_FIELDS = (
    ("a", "Sepal Length"),
    ("b", "Sepal Width"),
    ("c", "Petal Length"),
    ("d", "Petal Width"),
)


def _parse_features(form_data):
    """Parse and validate the four Iris measurement inputs from form data."""
    features = []
    for field_name, label in FEATURE_FIELDS:
        raw_value = form_data.get(field_name)
        if raw_value is None or str(raw_value).strip() == "":
            raise ValueError(f"{label} is required.")
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{label} must be a valid number.") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be a non-negative number.")
        features.append(value)
    return features


@app.route("/", methods=["GET", "POST"])
def iris():
    if request.method == "POST":
        try:
            features = _parse_features(request.form)
        except ValueError as exc:
            return render_template("index.html", error=str(exc)), 400

        prediction = model.predict([features])
        return render_template("index.html", result=str(prediction[0]))

    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    app.run(host="0.0.0.0", port=port, debug=debug)
