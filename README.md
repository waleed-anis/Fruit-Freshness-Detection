# 🍎 Fruit Freshness Detection

Real-time detection of **fresh, medium-fresh and rotten fruit** from a webcam feed, using **YOLOv8** (Ultralytics), **OpenCV** and a small **Flask** web app.

## 🏷️ Classes (13)

| Fruit | Fresh | Medium fresh | Rotten |
|-------|-------|--------------|--------|
| Apple | `fresh apple` | `medium fresh apple` | `rotten apple` |
| Guava | `fresh guava` | `medium fresh guava` | `rotten guava` |
| Orange | `fresh orange` | `medium fresh orange` | `rotten orange` |
| Pear | `fresh pear` | `medium fresh pear` | `rotten pear` |

Plus one extra class, `non fruits`, so the model can ignore objects that are not fruit.

## 🧠 How it works

1. A YOLOv8 model (`models/best.pt`) was trained on a custom fruit dataset with the 13 classes above (config in `fruits_detection.yaml`).
2. `app.py` reads frames from the webcam in a background thread.
3. Each frame is resized, passed to the model, and the detections are drawn on the image.
4. The annotated frames are streamed to the browser through the `/video_feed` route.

## 📁 Repository contents

| Path | Description |
|------|-------------|
| `app.py` | Flask web app with live webcam detection |
| `file.py` | Simple OpenCV window for testing the model (press `q` to quit) |
| `01_dataset_preparation.ipynb` | Splitting the dataset and fixing label files |
| `02_rename_images_and_baseline_yolo.ipynb` | Renaming images and a baseline test with pretrained YOLOv8n |
| `03_train_yolov8.ipynb` | Training the model (70 epochs, 640 px) and plotting results |
| `04_evaluate_on_test_images.ipynb` | Running the model on test images in a grid |
| `05_webcam_detection.ipynb` | Live webcam detection |
| `06_webcam_demo_expo.ipynb` | Threaded live demo used for an expo |
| `models/best.pt` | Trained YOLOv8 weights |
| `templates/`, `static/` | Web pages (home, about, prediction) and images |
| `fruits_detection.yaml` | Dataset configuration (classes) used for training |
| `requirements.txt` | Python dependencies |

## 🚀 Usage

```bash
git clone https://github.com/waleed-anis/Fruit-Freshness-Detection.git
cd Fruit-Freshness-Detection
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. A webcam is required.

## 🔮 Future work

- Add evaluation results (precision, recall, mAP) to this README
- Support more fruit types
- Detect from uploaded images, not only the webcam

## 👤 Author

**Waleed Anis**: Karachi, Pakistan · [GitHub](https://github.com/waleed-anis) · [LinkedIn](https://www.linkedin.com/in/waleed-anis-4b5b48247/)
