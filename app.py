from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load trained model
model = load_model("caries_model.h5")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    img_path = None

    if request.method == "POST":

        file = request.files["image"]

        if file:
            # Save uploaded image
            img_path = "static/uploaded.jpg"
            file.save(img_path)

            # Load image
            img = image.load_img(img_path, target_size=(224,224))

            # Convert to array
            img_array = image.img_to_array(img)

            # Expand dimensions
            img_array = np.expand_dims(img_array, axis=0)

            # Normalize
            img_array = img_array / 255.0

            # Predict
            result = model.predict(img_array)

            print("Prediction value:", result)

            # Correct label mapping
            if result[0][0] < 0.5:
                prediction = "🦷 Cavity Detected"
            else:
                prediction = "✅ Normal Tooth"

    return render_template("index.html", prediction=prediction, img_path=img_path)


if __name__ == "__main__":
    app.run(debug=True)