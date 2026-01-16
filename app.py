from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import librosa
import numpy as np
import io
from datetime import datetime
import os
import traceback

# Create FastAPI app
app = FastAPI(
    title="Stuttering Detection API",
    description="API for detecting stuttering in audio files",
    version="1.0.0"
)

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
model_paths = {
    'Prolongation': 'models/model_Prolongation.h5',
    'Block': 'models/model_Block.h5',
    'SoundRep': 'models/model_SoundRep.h5',
    'WordRep': 'models/model_WordRep.h5',
    'Interjection': 'models/model_Interjection.h5'
}

models_dict = {}
for label, path in model_paths.items():
    if os.path.exists(path):
        models_dict[label] = tf.keras.models.load_model(path)
    else:
        models_dict[label] = None

# Feature extraction
def extract_features_from_audio(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.concatenate([np.mean(mfcc.T, axis=0),
                               np.mean(delta.T, axis=0),
                               np.mean(delta2.T, axis=0)])
    return features.reshape(1, -1, 1)

# Predict endpoint
@app.post("/predict/")
async def predict_stuttering(file: UploadFile = File(...)):
    try:
        audio_content = await file.read()
        audio_stream = io.BytesIO(audio_content)
        audio, sr = librosa.load(audio_stream, sr=None)
        features = extract_features_from_audio(audio, sr)

        predictions = {}
        detected_types = []
        threshold = 0.7

        for label, model in models_dict.items():
            if model:
                prob = float(model.predict(features, verbose=0)[0][0])
            else:
                prob = 0.0
            predictions[label] = prob
            if prob > threshold:
                detected_types.append(label)

        response = {
            "status": "success",
            "filename": file.filename,
            "audio_info": {
                "duration_seconds": round(len(audio) / sr, 2),
                "sample_rate": sr,
                "samples": len(audio)
            },
            "detected_types": detected_types if detected_types else ["Normal speech (no stuttering detected)"],
            "confidence_scores": predictions,
            "threshold": threshold,
            "timestamp": datetime.now().isoformat()
        }

        return JSONResponse(content=response)
    except Exception as e:
        return JSONResponse(
            content={"error": str(e), "traceback": traceback.format_exc()},
            status_code=500
        )

# Health endpoint
@app.get("/health/")
def health_check():
    loaded = [k for k,v in models_dict.items() if v is not None]
    return {"status": "healthy", "models_loaded": loaded, "timestamp": datetime.now().isoformat()}

# Run server (used only for local testing)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
