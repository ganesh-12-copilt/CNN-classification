from flask import Flask, request, render_template, redirect, url_for
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import os

# Set template/static folders explicitly so paths work regardless of CWD
app = Flask(__name__, static_folder='static', template_folder='.')

# Paths
ROOT_DIR = app.root_path
MODEL_PATH = os.path.join(ROOT_DIR, 'model.h5')
UPLOAD_FOLDER = os.path.join(app.static_folder, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model once if present
model = load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def preprocess_image(image, target_size=(100, 100)):
    """Resize and scale image to model input."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize(target_size)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = arr.reshape((1, target_size[0], target_size[1], 3))
    return arr


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=None)


@app.route('/predict', methods=['POST'])
def predict():
    global model

    # Ensure model exists
    if model is None:
        if not os.path.exists(MODEL_PATH):
            msg = 'Error: Model file not found (model.h5). Please place it in the project root.'
            return render_template('index.html', result=msg), 500
        model = load_model(MODEL_PATH)

    # Validate upload presence
    if 'image' not in request.files:
        return redirect(url_for('index'))

    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    if not filename:
        return render_template('index.html', result='Error: Invalid file name.'), 400

    # Process image
    img = Image.open(file.stream)
    x = preprocess_image(img, target_size=(100, 100))

    # Predict
    proba = float(model.predict(x)[0][0])
    confidence_margin = abs(proba - 0.5)
    if confidence_margin > 0.3:
        label = 'cat' if proba > 0.5 else 'dog'
    else:
        label = 'neither'

    # Save upload for display
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.stream.seek(0)
    with open(save_path, 'wb') as f:
        f.write(file.stream.read())

    img_url = url_for('static', filename=f'uploads/{filename}')

    return render_template(
        'index.html',
        result=label,
        prob=proba,
        img_url=img_url,
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)