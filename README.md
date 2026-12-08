# Face Recognition: guided enrollment + photo recognition

Enroll a person with guided head-pose prompts (front, left, right, up, down, eyes closed, mouth open), with face-quality checks on every frame, then recognize them in photos using ArcFace-style embeddings (InsightFace `buffalo_l`) and cosine matching. Includes a Streamlit UI and a CLI.

## Features
- Guided enrollment from webcam, DroidCam or a video file, with automatic pose gates (MediaPipe face landmarker)
- Quality checks before capture: detection score, blur, too dark / too bright
- Embedding gallery stored locally (`data/gallery/`), merged per person
- Recognition on any image, with boxes, names and landmarks drawn on the output
- Streamlit app (`streamlit_app.py`) using the same gallery as the CLI

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Get sample data (no private photos)
This repo ships **no face images**. Download public sample faces from the LFW dataset (Labeled Faces in the Wild):
```bash
python scripts/download_dataset.py                       # 5 people x 6 images
python scripts/download_dataset.py --people 10 --per-person 4
```
Images are saved to `data/image/lfw/<Person_Name>/`. `data/image/`, `data/gallery/` and `captured_faces/` are git-ignored, so your own photos and embeddings are never committed.

## Usage
```bash
# enroll from webcam with pose prompts
python main.py enroll --name alice
# enroll from a video file or stream
python main.py enroll --name bob --video ./clip.mp4
# recognize faces in a photo
python main.py recognize --image data/image/lfw/<Person_Name>/01.jpg --out out.jpg --show
# web UI
streamlit run streamlit_app.py
```

## Privacy
Face data is personal data. Only enroll people who have agreed to it, and keep galleries local.

## Status
Personal prototype.

## Dataset credit
LFW: G. B. Huang et al., "Labeled Faces in the Wild", University of Massachusetts Amherst, downloaded via scikit-learn's `fetch_lfw_people`.
