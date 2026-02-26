import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image

app = Flask(__name__)

# ===============================
# Upload Folder Setup
# ===============================

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create folder automatically if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===============================
# Load Trained Model
# ===============================

model = tf.keras.models.load_model("model.keras")

# ===============================
# Prediction Function (FIXED)
# ===============================

def predict_image(image_path):
    # 🔥 Convert image to RGB (removes 4th channel issue)
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        return "Rotten ❌"
    else:
        return "Fresh ✅"

# ===============================
# Flask Route
# ===============================

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    image_file = ""

    if request.method == "POST":
        file = request.files["file"]

        if file:
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(image_path)

            image_file = image_path
            result = predict_image(image_path)

    return render_template("index.html", result=result, image_file=image_file)

# ===============================
# Run App
# ===============================

if __name__ == "__main__":
    app.run(debug=True)