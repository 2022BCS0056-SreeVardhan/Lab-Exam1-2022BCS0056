from flask import Flask
import pickle

app = Flask(__name__)

NAME = "Sree Vardhan Reddy"
ROLL_NO = "2022BCS0056"

with open("model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def home():
    return (
        f"Docker deployment successful.<br>"
        f"Name: {NAME}<br>"
        f"Register Number: {ROLL_NO}<br>"
        f"Model loaded successfully."
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)