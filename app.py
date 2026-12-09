
from flask import Flask, request, render_template_string
import tensorflow as tf
import numpy as np
import json
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load AI model
model = tf.keras.models.load_model("crop_disease_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>CropCare AI</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {
    font-family: Arial;
    background: #edf7ed;
    text-align: center;
    padding: 25px;
}
.container {
    background: white;
    max-width: 450px;
    margin: 35px auto;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0 3px 12px #ccc;
}
h1 { color: #18753a; }
input { margin: 20px 0; max-width: 100%; }
button {
    background: #18753a;
    color: white;
    padding: 13px 25px;
    border: none;
    border-radius: 8px;
    font-size: 16px;
}
#loading {
    display: none;
    color: #18753a;
    margin-top: 18px;
}
.result {
    background: #e7f5e9;
    padding: 15px;
    margin-top: 20px;
    border-radius: 8px;
    overflow-wrap: anywhere;
}
.error { color: #b00020; margin-top: 15px; }
</style>
</head>
<body>
<div class="container">
<h1>🌱 CropCare AI</h1>
<h3>Plant Disease Detection</h3>
<p>Upload a clear image of a plant leaf.</p>

<form method="POST" enctype="multipart/form-data"
onsubmit="document.getElementById('loading').style.display='block';
document.getElementById('detect').disabled=true;">

<input type="file" name="image" accept="image/*" required>
<br>
<button id="detect" type="submit">Detect Disease</button>
</form>

<div id="loading">Please wait... Analysing your leaf image 🌿</div>

{% if result %}
<div class="result">
<h3>Detection Result</h3>
<p><b>{{ result }}</b></p>
<p>{{ confidence }}</p>
</div>
{% endif %}

{% if error %}
<p class="error">{{ error }}</p>
{% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    error = None

    if request.method == "POST":
        try:
            if "image" not in request.files:
                raise ValueError("Please select an image.")

            uploaded_file = request.files["image"]

            if uploaded_file.filename == "":
                raise ValueError("Please select an image.")

            image_bytes = uploaded_file.read()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image = image.resize((224, 224))

            arr = np.array(image, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)
            arr = preprocess_input(arr)

            prediction = model.predict(arr, verbose=0)[0]

            if len(prediction) != len(class_names):
                raise ValueError(
                    "Model and class names do not match. "
                    "Please check the saved model and class_names.json."
                )

            index = int(np.argmax(prediction))
            result = class_names[index]
            confidence = f"Model score: {float(prediction[index]):.2%}"

        except (UnidentifiedImageError, OSError):
            error = "Invalid image. Please upload a JPG or PNG leaf photo."
        except Exception as e:
            error = str(e)

    return render_template_string(
        HTML, result=result, confidence=confidence, error=error
    )

@app.errorhandler(413)
def file_too_large(e):
    return "Image is too large. Please upload an image under 10 MB.", 413

@app.route("/health")
def health():
    return "CropCare AI is running!"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
