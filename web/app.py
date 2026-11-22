import base64
import gc
import io
import logging
import uuid
import threading
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from web.explanations import explain

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='Orbital Lens')
LOCK = threading.Lock()
KEYS = ['yolov8_baseline', 'yolov8_physics', 'yolo11_baseline', 'yolo11_physics']
Image.MAX_IMAGE_PIXELS = 16_000_000

@app.get('/')
def index():
    return FileResponse(ROOT/'static/index.html')

@app.get('/health')
def health():
    return {'status': 'ok', 'models': {k:(ROOT/'weights'/f'{k}.pt').is_file() for k in KEYS}}

def infer(payload, confidence, objects="debris"):
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429, 'Another comparison is running. Please try again shortly.')
    try:
        try:
            image = Image.open(io.BytesIO(payload))
            if image.format not in {'JPEG','PNG','WEBP'}: raise ValueError()
            if image.width*image.height > 16_000_000: raise ValueError()
            image = ImageOps.exif_transpose(image).convert('RGB')
        except (UnidentifiedImageError, ValueError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, 'Use a valid JPG, PNG or WebP image, up to 16 megapixels.')
        from space_debris.data.preprocess import preprocess_image
        from preprocessing.physics_pipeline import preprocess_image_3ch, PhysicsPipelineConfig
        from preprocessing.experiment_config import load_physics_config
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        rgb = np.array(image)
        settings = load_physics_config()['preprocessing']
        cfg = PhysicsPipelineConfig(**{f.name:settings[f.name] for f in fields(PhysicsPipelineConfig) if f.name in settings})
        features = {'baseline':preprocess_image(rgb), 'physics':preprocess_image_3ch(rgb,cfg)}
        output=[]
        for key in KEYS:
            weight=ROOT/'weights'/f'{key}.pt'
            if not weight.is_file():
                output.append({'key':key,'error':'Trained model is not installed yet.'}); continue
            logging.getLogger('uvicorn.error').info('Starting inference: %s', key)
            model=YOLO(str(weight))
            debris=[i for i,n in model.names.items() if n.lower()=='debris']
            if not debris: raise RuntimeError('Checkpoint has no debris class')
            result=model.predict(cv2.cvtColor(features[key.split('_')[1]],cv2.COLOR_RGB2BGR),
                imgsz=640,conf=confidence,device='cpu',verbose=False)[0]
            detected = [{'class':model.names[int(b.cls.item())], 'confidence':round(float(b.conf.item()),4)} for b in result.boxes]
            if objects == 'debris':
                result = result[result.boxes.cls == debris[0]]
            result.orig_img=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            rendered=result.plot()
            ok,encoded=cv2.imencode('.jpg',rendered)
            if not ok: raise RuntimeError('Image encoding failed')
            output.append({'key':key,'count':len(result.boxes),'predictions':detected,'threshold':confidence,
                           'explanation':explain(detected,confidence,objects),
                           'image':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode()})
            del result, model, rendered, encoded
            gc.collect()
        return {'results':output}
    finally:
        LOCK.release()

@app.post('/api/compare')
async def compare(request: Request, confidence: float = 0.25, objects: str = "debris"):
    if not 0.05 <= confidence <= 0.95: raise HTTPException(400,'Confidence must be between 0.05 and 0.95.')
    if objects not in {'debris','all'}: raise HTTPException(400,'Invalid object filter.')
    payload=bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload)>10*1024*1024: raise HTTPException(413,'Image must be smaller than 10 MB.')
    try:
        return await run_in_threadpool(infer,bytes(payload),confidence,objects)
    except HTTPException:
        raise
    except Exception:
        incident = uuid.uuid4().hex[:10]
        logging.getLogger('uvicorn.error').exception('Comparison failed [%s]', incident)
        raise HTTPException(500, f'Image comparison failed. Please retry. Reference: {incident}')
