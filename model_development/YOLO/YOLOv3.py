import cv2
import numpy as np
import json
from pycocotools.coco import COCO

src_file = 'COCOdataset2017/annotations/instances_train2017.json'

coco_obj = COCO(src_file)
with open(src_file, 'r') as f:
    root = json.load(f)

def load_yolo():
    net = cv2.dnn.readNetFromDarknet("model_development/YOLO/YOLO_data/yolov3.cfg", "model_development/YOLO/YOLO_data/yolov3.weights")
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    ln = net.getLayerNames()
    output_layers = [ln[i - 1] for i in net.getUnconnectedOutLayers()]
    return net, output_layers

def detect_objects_yolov3(image):
    net, output_layers = load_yolo()
    
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    H, W = image.shape[:2]
    
    blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    detections = net.forward(output_layers)

    classes = [category['name'] for category in root['categories']]
    colors = np.random.randint(0, 255, size=(len(classes), 3), dtype='uint8')

    boxes, confidences, class_ids = [], [], []
    for output in detections:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                box = detection[:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")
                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))
                boxes.append([x, y, int(width), int(height)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    for i in indices.flatten():
        x, y, w, h = boxes[i]
        color = [int(c) for c in colors[class_ids[i]]]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        text = f'{classes[class_ids[i]]}: {np.round(confidences[i], 2)}'
        cv2.putText(image, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return image