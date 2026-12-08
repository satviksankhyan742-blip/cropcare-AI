from flask import Flask, request, render_template_string
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

model = tf.keras.models.load_model("crop_disease_model.keras")

with open("class_names.json") as f:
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
    background: #f0f7f0;
    text-align: center;
    padding: 25px;
}
.container {
    background: white;
    max-width: 500px;
    margin: auto;
    padding: 30px;
    border-radius: 15px;
}
h1 { color: #218838; }
button {
    background: #218838;
    color: white;
    padding: 13px 25px;
    border: none;
    border-radius: 8px;
    margin-top: 15px;
}
.result {
    background: #e5f5e5;
    padding: 15px;
    margin-top: 20px;
    border-radius: 8px;
}
</style>
</head>
<body>
<div class="container">
<h1>🌱 CropCare AI</h1>
<h3>Plant Disease Detection System</h3>
<p>Upload a plant leaf image for AI analysis.</p>
<form method="POST" enctype="multipart/form-data">
<input type="file" name="image" accept="image/*" required>
<br>
<button type="submit">Detect Disease</button>
</form>
{% if result %}
<div class="result">
<h3>Analysis Result</h3>
<p>{{ result }}</p>
<p>{{ confidence }}</p>
</div>
{% endif %}
<p><small>Student project prototype. Results are not a confirmed diagnosis.</small></p>
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None

    if request.method == "POST":
        image = Image.open(request.files["image"]).convert("RGB")
        image = image.resize((224, 224))

        arr = np.array(image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)

        prediction = model.predict(arr, verbose=0)[0]
        index = int(np.argmax(prediction))

        result = class_names[index]
        confidence = f"Model confidence: {prediction[index]:.2%}"

    return render_template_string(
        HTML, result=result, confidence=confidence
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
