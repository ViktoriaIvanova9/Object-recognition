import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from pycocotools.coco import COCO
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
from torch.utils.data import DataLoader, Subset
from PIL import Image

from CustomCOCODataset import CocoDataset
from CustomCNN import SimpleCNN

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Dataset paths
dataset_dir = '../../COCOdataset2017'
train_annotations = os.path.join(dataset_dir, 'annotations', 'instances_train2017.json')
val_annotations = os.path.join(dataset_dir, 'annotations', 'instances_val2017.json')

def compute_loss(outputs, boxes_list, labels_list):
    pred_class_logits = outputs[:, :, :num_classes]
    pred_boxes = outputs[:, :, num_classes:]

    classification_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
    regression_loss_fn = nn.SmoothL1Loss()

    classification_loss = 0.0
    regression_loss = 0.0

    for i, (boxes, labels) in enumerate(zip(boxes_list, labels_list)):
        labels = labels.long()

        classification_loss += classification_loss_fn(pred_class_logits[i], labels)

        if len(boxes) > 0:
            regression_loss += regression_loss_fn(pred_boxes[i], boxes)

    classification_loss /= len(boxes_list)
    regression_loss /= len(boxes_list)

    total_loss = classification_loss + regression_loss
    return total_loss

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def pad_collate_fn(batch, max_objects=100):
    images = [item[0] for item in batch]
    boxes = [item[1] for item in batch]
    labels = [item[2] for item in batch]

    images = torch.stack(images, dim=0)

    padded_boxes = []
    padded_labels = []
    for boxes_per_image, labels_per_image in zip(boxes, labels):
        num_objects = boxes_per_image.shape[0]
        if num_objects < max_objects:
            pad_size = max_objects - num_objects
            padded_boxes.append(torch.cat([boxes_per_image, torch.zeros(pad_size, 4)], dim=0))
            padded_labels.append(torch.cat([labels_per_image, torch.full((pad_size,), -1, dtype=torch.int64)], dim=0))
        else:
            padded_boxes.append(boxes_per_image[:max_objects])
            padded_labels.append(labels_per_image[:max_objects])

    padded_boxes = torch.stack(padded_boxes, dim=0)
    padded_labels = torch.stack(padded_labels, dim=0)

    return images, padded_boxes, padded_labels

img_dir_train = '../../COCOdataset2017/train_images2017'
img_dir_val = '../../COCOdataset2017/val_images2017'
train_dataset = CocoDataset(annotation_file=train_annotations, image_dir=img_dir_train, transform=transform)
val_dataset = CocoDataset(annotation_file=val_annotations, image_dir=img_dir_val, transform=transform)

subset_indices = np.random.choice(len(train_dataset), size=100, replace=False)
train_subset = Subset(train_dataset, subset_indices)

train_loader = DataLoader(dataset=train_subset, batch_size=16, shuffle=True, collate_fn=pad_collate_fn)
val_loader = DataLoader(dataset=val_dataset, batch_size=16, shuffle=False, collate_fn=pad_collate_fn)


num_classes = 80
model = SimpleCNN(num_classes)
model.to(device)
criterion_class = nn.CrossEntropyLoss()
criterion_bbox = nn.SmoothL1Loss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 1
for epoch in range(num_epochs):
    model.train()
    for images, boxes_list, labels_list in train_loader:

        images = images.to(device)
        boxes_list = [boxes.to(device) for boxes in boxes_list]
        labels_list = [labels.long().to(device) for labels in labels_list]

        outputs = model(images)

        loss = compute_loss(outputs, boxes_list, labels_list)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {np.round(loss.item(), 4)}')


def detect_objects(image_path, model, transform):
    model.eval()
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_pil = Image.fromarray(image)

    image_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        pred_boxes = outputs[:, num_classes:num_classes+4].cpu().numpy()
        pred_labels = torch.argmax(outputs[:, :num_classes], dim=1).cpu().numpy()

    image = np.array(image_pil)

    for box, label in zip(pred_boxes, pred_labels):
        print()
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(image, f'Class: {label}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    plt.imshow(image)
    plt.show()

detect_objects('../../cars.png', model, transform)

