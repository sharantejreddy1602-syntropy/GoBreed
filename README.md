# GoBreed

GoBreed suggests a breed from a photo of Indian cattle or buffalo. The local web app combines a YOLOv8n detector with a breed guide, so you can compare a prediction with the animal’s appearance and region of origin.

![A herd of cattle in a pasture](app/templates/css/images/gobreed-pasture.webp)

[Run locally](#run-locally) · [Try a prediction](#try-a-prediction) · [Explore the research](Training/README.md) · [Run the tests](#run-the-tests)

## What the app recognizes

| Cattle | Buffalo |
| --- | --- |
| Gir, Kankrej | Banni, Jaffrabadi |

The [trained detector](Backend/app/best.pt) ships with the app. It returns the first detected animal’s breed and confidence. Use a clear photo of one animal. With several animals in view, the first detection may be a different animal from the one you intended.

## Run locally

Use Python 3.13 and Git. The app runs on CPU and needs no training data, API key or database server.

```sh
git clone https://github.com/sharantejreddy1602-syntropy/GoBreed.git
cd GoBreed
python -m venv .venv
```

Activate the environment in **Windows PowerShell** with `.\.venv\Scripts\Activate.ps1` or in **macOS / Linux** with `source .venv/bin/activate`. Use `python3` for the environment creation step if needed.

```sh
python -m pip install -r requirements.txt
python gobreed_auth.py create-demo
python run_gobreed.py
```

Open [GoBreed on localhost](http://127.0.0.1:8000/) and choose **Get Started**. Sign in as `demo` with the password printed by `create-demo`. Save it when it appears. The command runs once per database and leaves an existing account unchanged.

For later sessions, activate the environment and run `python run_gobreed.py`. If port 8000 is busy, use `python run_gobreed.py --port 8080` and open [port 8080](http://127.0.0.1:8080/).

## Try a prediction

1. Open [Upload](http://127.0.0.1:8000/upload) after signing in.
2. Choose a JPG, PNG or WebP file. The [Gir illustration](app/templates/images/gir.png) works as a quick check.
3. Review the predicted breed and confidence, then compare it with the [breed guide](http://127.0.0.1:8000/know-about).

**Interpret the score with care.** The model can assign a familiar label to an unfamiliar breed. In a local check it labeled the Jaffrabadi illustration as Banni. A high score cannot establish ancestry.

The browser sends the image to the local FastAPI server for inference. The app keeps no photo library. SQLite stores accounts and eight-hour sessions in `data/gobreed.sqlite3`. The server listens on loopback, and the pages request fonts from Google Fonts.

## Inside the project

| Path | Purpose |
| --- | --- |
| [run_gobreed.py](run_gobreed.py) | Local server and runtime configuration |
| [Backend/app](Backend/app/) | FastAPI routes, image decoding and YOLOv8n weights |
| [app/templates](app/templates/) | Pages, styles and breed illustrations |
| [gobreed_auth.py](gobreed_auth.py) | Account setup, login and session handling |
| [Training](Training/README.md) | Detector notebook, five-breed experiments and validation results |
| [Working Split](Working%20Split/breed_counts.csv) | Current research split counts and manifests |

The [five-breed study](Training/README.md) investigates whether augmentation, class weighting and segmentation help a classifier recognize unfamiliar animals. It uses a different model and dataset. Only Gir overlaps with the web app’s four labels. The study’s validation scores apply exclusively to that research.

## Run the tests

```sh
python -m unittest discover -s tests -v
```

The [web test](tests/test_app.py) starts a temporary local server and uses its own SQLite database. It exercises login, static assets, prediction and logout. The [split test](tests/test_split.py) checks the manifest and group boundaries without loading research photos.
