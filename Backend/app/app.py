"""GoBreed web pages and local breed prediction."""

from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps
from ultralytics import YOLO

from gobreed_auth import install_auth

HERE = Path(__file__).resolve().parent
PAGES = HERE.parents[1] / "app" / "templates"

app = FastAPI(title="GoBreed")
app.mount("/css", StaticFiles(directory=PAGES / "css"), name="css")
app.mount("/images", StaticFiles(directory=PAGES / "images"), name="images")
templates = Jinja2Templates(directory=PAGES)
install_auth(app, templates)
model = YOLO(str(HERE / "best.pt"))


@app.get("/", response_class=HTMLResponse)
async def landing_page(request: Request):
    return templates.TemplateResponse(request=request, name="landing.html")


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html")


@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse(request=request, name="upload.html")


@app.get("/know-about", response_class=HTMLResponse)
async def know_about_page(request: Request):
    return templates.TemplateResponse(request=request, name="know-about.html")


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html")


@app.get("/learn-more", response_class=HTMLResponse)
async def learn_more(request: Request):
    return templates.TemplateResponse(request=request, name="learn-more.html")


@app.get("/index.html", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Return the first detection from the bundled four-breed model."""
    # Decode the upload directly. Client filenames never become local paths.
    try:
        with Image.open(file.file) as photo:
            image = ImageOps.exif_transpose(photo).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return JSONResponse({"error": "Please upload a readable image."}, status_code=400)

    result = model(image, verbose=False)[0]
    if not len(result.boxes):
        return JSONResponse({"error": "No cattle detected in the image"}, status_code=400)

    first = result.boxes[0]
    return {
        "breed": result.names[int(first.cls.item())],
        "confidence": round(float(first.conf.item()) * 100, 2),
    }
