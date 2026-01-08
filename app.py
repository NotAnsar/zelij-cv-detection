from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
from pathlib import Path
import os

app = Flask(__name__, static_folder='frontend/build')
CORS(app)

model = YOLO("best.pt")

# Distance estimation parameters
KNOWN_WIDTH = 4.0  # Known width of object in cm
KNOWN_HEIGHT = 12.0  # Known height of object in cm
FOCAL_LENGTH = 700  # Camera focal length (calibrate for accuracy)

def calculate_distance(pixel_width, pixel_height):
    """Calculate distance using object dimensions"""
    if pixel_width <= 0 or pixel_height <= 0:
        return None
    
    # Calculate distance using width
    distance_width = (KNOWN_WIDTH * FOCAL_LENGTH) / pixel_width
    
    # Calculate distance using height
    distance_height = (KNOWN_HEIGHT * FOCAL_LENGTH) / pixel_height
    
    # Weighted average (width is typically more stable)
    distance = (distance_width * 0.6 + distance_height * 0.4)
    
    return round(distance, 1)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)
Path(RESULTS_FOLDER).mkdir(exist_ok=True)

@app.route('/api/detect', methods=['POST'])
def detect_image():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        
        results = model(filepath, conf=0.25)
        
        annotated_img = results[0].plot()
        
        _, buffer = cv2.imencode('.jpg', annotated_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        detections = []
        for box in results[0].boxes:
            bbox = box.xyxy[0].tolist()
            x1, y1, x2, y2 = bbox
            pixel_width = x2 - x1
            pixel_height = y2 - y1
            distance = calculate_distance(pixel_width, pixel_height)
            
            detections.append({
                'class': results[0].names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': bbox,
                'distance': distance
            })
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'detections': detections,
            'count': len(detections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect-webcam', methods=['POST'])
def detect_webcam():
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({'error': 'No image data'}), 400
        
        img_data = base64.b64decode(image_data.split(',')[1])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        results = model(frame, conf=0.25)
        
        annotated_frame = results[0].plot()
        
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        detections = []
        for box in results[0].boxes:
            bbox = box.xyxy[0].tolist()
            x1, y1, x2, y2 = bbox
            pixel_width = x2 - x1
            pixel_height = y2 - y1
            distance = calculate_distance(pixel_width, pixel_height)
            
            detections.append({
                'class': results[0].names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': bbox,
                'distance': distance
            })
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'detections': detections,
            'count': len(detections)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'best.pt'})

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    if path != "" and os.path.exists(app.static_folder + '/' + path):
        return send_from_directory(app.static_folder, path)
    else:
        return send_from_directory(app.static_folder, 'index.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
