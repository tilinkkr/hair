from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from algorithms import detect_follicular_void, analyze_hair_metrics

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/prophecy', methods=['POST'])
def prophecy_endpoint():
    # Receive uploaded image
    if 'image' not in request.files:
        return jsonify({'error': 'BALD_DETECTED', 'message': 'ഗുരുജിക്ക് ഇവിടെ ഒന്നും കാണാൻ സാധിക്കുന്നില്ല. മോൻ പോയി ഒരു ചായ കുടിക്ക്. (Guruji cannot see anything here. Son, go have a tea.)'}), 400

    image_file = request.files['image']
    data = np.frombuffer(image_file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({'error': 'BALD_DETECTED', 'message': 'ഗുരുജിക്ക് ഇവിടെ ഒന്നും കാണാൻ സാധിക്കുന്നില്ല. മോൻ പോയി ഒരു ചായ കുടിക്ക്. (Guruji cannot see anything here. Son, go have a tea.)'}), 400

    # Baldness check
    if detect_follicular_void(image):
        return jsonify({'error': 'BALD_DETECTED', 'message': 'ഗുരുജിക്ക് ഇവിടെ ഒന്നും കാണാൻ സാധിക്കുന്നില്ല. മോൻ പോയി ഒരു ചായ കുടിക്ക്. (Guruji cannot see anything here. Son, go have a tea.)'})

    # Useless-but-complex metrics
    results = analyze_hair_metrics(image)
    return jsonify(results)


if __name__ == '__main__':
    app.run(debug=True)

if __name__ == '__main__':
    app.run(debug=True)