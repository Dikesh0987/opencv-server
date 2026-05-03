from flask import Flask, request, send_file
import cv2
import numpy as np
import requests
import uuid

app = Flask(__name__)

def download_image(url):
    resp = requests.get(url)
    arr = np.asarray(bytearray(resp.content), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

@app.route("/")
def home():
    return "OpenCV API Running 🚀"

@app.route("/sketch", methods=["POST"])
def sketch():
    data = request.json
    image_url = data["imageUrl"]

    img = download_image(image_url)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21,21), 0)
    sketch = cv2.divide(gray, blur, scale=256)

    path = f"{uuid.uuid4()}.jpg"
    cv2.imwrite(path, sketch)

    return send_file(path, mimetype='image/jpeg')

@app.route("/cartoon", methods=["POST"])
def cartoon():
    data = request.json
    image_url = data["imageUrl"]

    img = download_image(image_url)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)

    edges = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 9, 9
    )

    color = cv2.bilateralFilter(img, 9, 250, 250)
    cartoon = cv2.bitwise_and(color, color, mask=edges)

    path = f"{uuid.uuid4()}.jpg"
    cv2.imwrite(path, cartoon)

    return send_file(path, mimetype='image/jpeg')