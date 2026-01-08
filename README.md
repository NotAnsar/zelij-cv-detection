# Moroccan Zellige Detector with Distance Estimation

A modern web application and standalone tools for detecting Moroccan Zellige patterns using YOLOv8 deep learning, with real-time **distance estimation** capabilities.

![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue)
![React](https://img.shields.io/badge/React-18-61dafb)
![Flask](https://img.shields.io/badge/Flask-Python-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

- 🖼️ **Image Upload Detection**: Upload images and detect Zellige patterns
- 📹 **Live Real-time Detection**: Continuous webcam detection with bounding boxes overlay
- 📏 **Distance Estimation**: Calculate object distance from camera in centimeters
- 🎯 **Confidence Scores**: View detection confidence for each object
- 🎨 **Beautiful UI**: Modern, responsive interface with TailwindCSS
- ⚡ **Fast Inference**: Powered by YOLOv8 for accurate real-time detection
- 🔄 **Smooth Distance Display**: Kalman filtering for stable distance readings

## 🛠️ Tech Stack

### Backend

- **Flask** - Python web framework
- **YOLOv8** - Ultralytics object detection
- **OpenCV** - Image processing
- **Flask-CORS** - Cross-origin support

### Frontend

- **React 18** - UI framework
- **TailwindCSS** - Styling
- **Axios** - API calls
- **Lucide React** - Icons
- **React Webcam** - Camera access

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Node.js 16+
- Webcam (for live detection)

### 1. Backend Setup

```bash
# Install Python dependencies
pip install -r backend-requirements.txt

# Start the Flask server
python app.py
```

Backend runs on `http://localhost:5000`

### 2. Frontend Setup

```bash
# Navigate to frontend
cd frontend

# Install dependencies
npm install

# Start development server
npm start
```

Frontend runs on `http://localhost:3000`

## 📖 Usage

### Web Application

#### Image Upload Mode

1. Go to **"Image Upload"** tab
2. Select an image containing Zellige patterns
3. Click **"Run AI Detection"**
4. View results with bounding boxes, confidence scores, and **distance estimation**

#### Live Camera Mode

1. Go to **"Live Camera"** tab
2. Click **"Start Live Detection"**
3. See real-time detection with:
   - Green bounding boxes
   - Distance in centimeters
   - Confidence percentage
   - FPS counter
4. Click **"Stop Live Detection"** when done

### Standalone Scripts

#### Basic Distance Detection

```bash
python distanceWebcam.py
```

Simple webcam detection with distance estimation. Press `ESC` to quit.

#### Advanced Detection (with Kalman filtering)

```bash
python advanced_distance_detection.py
```

Features:

- Kalman filtering for smooth distance
- Multi-frame averaging
- Quality score indicators
- Press `ESC` to quit, `C` to clear tracking

#### Camera Calibration (optional)

```bash
python advanced_distance_detection.py --calibrate
```

Calibrate your camera with a chessboard pattern for more accurate distance measurements.

## 📡 API Endpoints

| Endpoint             | Method | Description                     |
| -------------------- | ------ | ------------------------------- |
| `/api/detect`        | POST   | Upload image for detection      |
| `/api/detect-webcam` | POST   | Detect from base64 webcam image |
| `/api/health`        | GET    | Check API status                |

### Example Response

```json
{
	"success": true,
	"image": "data:image/jpeg;base64,...",
	"detections": [
		{
			"class": "zlij",
			"confidence": 0.87,
			"bbox": [100, 150, 300, 400],
			"distance": 45.2
		}
	],
	"count": 1
}
```

## 📏 Distance Calibration

For accurate distance measurements, you can adjust these parameters in `app.py` or `distanceWebcam.py`:

```python
KNOWN_WIDTH = 4.0      # Real object width in cm
KNOWN_HEIGHT = 12.0    # Real object height in cm
FOCAL_LENGTH = 700     # Camera focal length (calibrate for your camera)
```

**Calibration steps:**

1. Place the object at a known distance (e.g., 50 cm)
2. Measure the pixel width of the detected object
3. Calculate: `FOCAL_LENGTH = (pixel_width × known_distance) / KNOWN_WIDTH`

## 📁 Project Structure

```
cv-detection-estimator/
├── app.py                          # Flask backend with distance API
├── distanceWebcam.py               # Standalone webcam detection
├── advanced_distance_detection.py  # Advanced detection with Kalman filter
├── train.ipynb                     # Model training notebook
├── best.pt                         # Trained YOLOv8 model
├── backend-requirements.txt        # Python dependencies
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
├── frontend/
│   ├── src/
│   │   ├── App.js                  # Main React component
│   │   ├── App.css                 # Styles
│   │   └── index.js                # Entry point
│   ├── public/
│   │   └── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   └── postcss.config.js
├── uploads/                        # Uploaded images (auto-created)
└── results/                        # Detection results (auto-created)
```

## 🏗️ Production Build

```bash
# Build frontend
cd frontend
npm run build

# Run production server (serves React build)
cd ..
python app.py
```

Access at `http://localhost:5000`

## 📄 License

MIT License - feel free to use this project for your own purposes.

## 🙏 Credits

Built with ❤️ using:

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [React](https://reactjs.org/)
- [Flask](https://flask.palletsprojects.com/)
- [TailwindCSS](https://tailwindcss.com/)
