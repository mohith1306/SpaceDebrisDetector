# Orbital Lens

Four-model debris comparison website. Images are processed in memory, using the exact baseline and physics preprocessing functions. Predictions are filtered to the checkpoint's debris class and drawn on the original image. No training or tracking is launched by this application.

## Local preview

From the SpaceDebrisDetector project root:

```powershell
python -m pip install -r web/requirements.txt
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. All four trained checkpoints must exist in web/weights with names yolov8_baseline.pt, yolov8_physics.pt, yolo11_baseline.pt and yolo11_physics.pt. Use only trusted model files; PyTorch checkpoint loading is not safe for arbitrary uploads. Users can upload images only.

## Render deployment

1. Create a Render account and connect your GitHub account.
2. Push the reviewed website files to your repository. Include the four checkpoint files: if the repository ignores *.pt, explicitly add only these four files with `git add -f web/weights/*.pt`. Never add tracking_using_drive/_data or credentials.
3. In Render select New > Web Service, then this repository.
4. Select Docker, Dockerfile path `./Dockerfile.web`. If the Git repository contains SpaceDebrisDetector as a subfolder, set Root Directory to SpaceDebrisDetector.
5. Choose a CPU plan with sufficient RAM for PyTorch and four loaded models. Start with at least 2 GB and measure peak memory; the free service may be insufficient. Review Render's displayed price before creating the service.
6. Set health check path `/health`, then deploy. The Docker command binds the provided PORT automatically. No GPU, Drive key or JarvisLabs key is needed.
7. Open the generated onrender.com URL. Check /health lists all four models as true, then upload a known validation image and confirm all four panels return results.

The render.yaml Blueprint is an alternative to manual setup. Before sharing publicly, measure inference latency and memory on the selected plan. One comparison runs at a time; concurrent callers receive a retry message. Uploads are capped at 10 MB and 16 megapixels. The app does not retain images, but the hosting provider controls infrastructure logs. Static-host-only deployment cannot run this Python inference backend.

## Interpretation

Confidence is not accuracy. A panel with no boxes means no debris met the threshold. Baseline YOLOv8 and physics YOLOv8 use custom P1/P2 heads; YOLO11 is standard nano. This is a research demonstration, not a verified operational detection service. Single images do not demonstrate tracking.
