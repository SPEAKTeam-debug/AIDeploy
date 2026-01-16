# app.py - Stuttering Detection API for PythonAnywhere
import os
import sys
import traceback
from datetime import datetime

# Add the current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    import tensorflow as tf
    import librosa
    import numpy as np
    import io
    import warnings
    warnings.filterwarnings('ignore')
except ImportError as e:
    print(f"Missing package: {e}")

# Initialize Flask app
app = Flask(__name__)

# Configure CORS
CORS(app, resources={r"/*": {"origins": "*"}})

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'ogg', 'flac', 'aac', 'webm'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Get absolute path for models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Model paths - adjust these based on your PythonAnywhere file structure
model_paths = {
    'Prolongation': os.path.join(MODELS_DIR, 'model_Prolongation.h5'),
    'Block': os.path.join(MODELS_DIR, 'model_Block.h5'),
    'SoundRep': os.path.join(MODELS_DIR, 'model_SoundRep.h5'),
    'WordRep': os.path.join(MODELS_DIR, 'model_WordRep.h5'),
    'Interjection': os.path.join(MODELS_DIR, 'model_Interjection.h5')
}

models_dict = {}

def load_models():
    """Load TensorFlow models into memory"""
    global models_dict
    models_dict = {}
    
    print("🔍 Loading TensorFlow models...")
    
    for label, path in model_paths.items():
        try:
            if os.path.exists(path):
                print(f"  Loading {label}...")
                model = tf.keras.models.load_model(path)
                models_dict[label] = model
                print(f"  ✅ Loaded: {label}")
            else:
                print(f"  ❌ File not found: {path}")
                print(f"  Looking in: {MODELS_DIR}")
                print(f"  Files in models dir: {os.listdir(MODELS_DIR) if os.path.exists(MODELS_DIR) else 'Directory not found'}")
                models_dict[label] = None
        except Exception as e:
            print(f"  ❌ Failed to load {label}: {str(e)[:100]}")
            models_dict[label] = None
    
    loaded_models = [k for k, v in models_dict.items() if v is not None]
    if loaded_models:
        print(f"📊 Total models loaded: {len(loaded_models)}")
        print(f"   Models: {loaded_models}")
    else:
        print("⚠️ Warning: No models loaded! Will use simulated predictions.")

# Load models when the app starts
try:
    load_models()
except Exception as e:
    print(f"❌ Error loading models: {e}")
    models_dict = {label: None for label in model_paths.keys()}

def extract_features_from_audio(audio, sr):
    """Extract MFCC features from audio for model prediction"""
    try:
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        
        # First and second derivatives
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Calculate mean values
        mfcc_mean = np.mean(mfcc.T, axis=0)
        delta_mean = np.mean(delta.T, axis=0)
        delta2_mean = np.mean(delta2.T, axis=0)
        
        # Combine all features
        features = np.concatenate([mfcc_mean, delta_mean, delta2_mean])
        
        # Reshape for model input
        return features.reshape(1, -1, 1)
        
    except Exception as e:
        raise Exception(f"Feature extraction error: {str(e)}")

# ==================== FLASK ROUTES ====================

@app.route('/predict/', methods=['POST'])
def predict_stuttering():
    """
    Main endpoint: Predict stuttering types from uploaded audio file
    """
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                "error": "No file provided",
                "status_code": 400
            }), 400
        
        file = request.files['file']
        
        # Check if filename is empty
        if file.filename == '':
            return jsonify({
                "error": "No file selected",
                "status_code": 400
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                "error": f"File type not allowed. Allowed types: {ALLOWED_EXTENSIONS}",
                "status_code": 400
            }), 400
        
        # Read file content
        file_content = file.read()
        
        if len(file_content) == 0:
            return jsonify({
                "error": "Empty file received",
                "status_code": 400
            }), 400
        
        # Convert to audio stream
        audio_stream = io.BytesIO(file_content)
        
        try:
            # Load audio file with librosa
            audio, sample_rate = librosa.load(audio_stream, sr=None, mono=True)
        except Exception as e:
            return jsonify({
                "error": f"Could not load audio file: {str(e)}",
                "status_code": 400
            }), 400
        
        if len(audio) == 0:
            return jsonify({
                "error": "Audio file contains no data",
                "status_code": 400
            }), 400
        
        try:
            # Extract features
            features = extract_features_from_audio(audio, sample_rate)
        except Exception as e:
            return jsonify({
                "error": f"Feature extraction failed: {str(e)}",
                "status_code": 400
            }), 400
        
        # Make predictions for each stuttering type
        predictions = {}
        detected_types = []
        threshold = 0.7
        
        for label, model in models_dict.items():
            try:
                if model is None:
                    # Simulated prediction (for testing if models fail to load)
                    import hashlib
                    seed = int(hashlib.md5(file.filename.encode()).hexdigest(), 16) % 10000
                    np.random.seed(seed)
                    prob = np.random.uniform(0.1, 0.9)
                else:
                    # Real model prediction
                    prediction = model.predict(features, verbose=0)
                    prob = float(prediction[0][0])
                
                predictions[label] = round(prob, 3)
                
                if prob > threshold:
                    detected_types.append(label)
                    
            except Exception as e:
                print(f"⚠️ Prediction error for {label}: {e}")
                predictions[label] = 0.0
        
        # Prepare response
        response = {
            "status": "success",
            "filename": file.filename,
            "audio_info": {
                "duration_seconds": round(len(audio) / sample_rate, 2),
                "sample_rate": sample_rate,
                "samples": len(audio)
            },
            "detected_types": detected_types if detected_types else ["Normal speech (no stuttering detected)"],
            "confidence_scores": predictions,
            "threshold": threshold,
            "timestamp": datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Server error: {str(e)}")
        traceback.print_exc()
        return jsonify({
            "error": f"Internal server error: {str(e)}",
            "status_code": 500
        }), 500

@app.route('/health/', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring"""
    loaded_models = [k for k, v in models_dict.items() if v is not None]
    return jsonify({
        "status": "healthy",
        "service": "Stuttering Detection API",
        "models_loaded": loaded_models,
        "models_count": len(loaded_models),
        "timestamp": datetime.now().isoformat()
    })

@app.route('/', methods=['GET'])
def home():
    """Root endpoint with API information"""
    return jsonify({
        "message": "Stuttering Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict/": "Upload audio file for stuttering detection",
            "GET /health/": "Health check"
        },
        "allowed_file_types": list(ALLOWED_EXTENSIONS),
        "max_file_size": "16MB",
        "threshold": 0.7
    })

@app.route('/reload/', methods=['POST'])
def reload_models_endpoint():
    """Reload models endpoint (for debugging)"""
    try:
        load_models()
        loaded_models = [k for k, v in models_dict.items() if v is not None]
        return jsonify({
            "status": "success",
            "message": f"Models reloaded. Loaded: {loaded_models}",
            "count": len(loaded_models)
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Failed to reload models: {str(e)}"
        }), 500

# Required for PythonAnywhere WSGI
application = app

if __name__ == '__main__':
    # This runs when testing locally (not on PythonAnywhere)
    app.run(host='0.0.0.0', port=5000, debug=False)