# Emotion Detection in Python

Finds faces in a photo or webcam and labels each expression as angry, disgust, fearful,
happy, neutral, sad or surprised. Uses pretrained models, so there is no training and
no GPU needed.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Use it

```bash
python main.py image photo.jpg      # prints the scores and saves photo_result.jpg
python main.py webcam               # live; press Q to quit
```

The first run downloads the models (about 5 MB).
Run the tests with `python -m pytest`.

It is good at happy, surprised and disgust, and **weak at angry and fearful**.
Results and how it works: see [EXPLANATION.md](EXPLANATION.md).
