import io
import numpy as np
from PIL import Image
import urllib.request
from torchvision.datasets import CocoDetection
import torch
from torch.utils.data import DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2

batch_size = 64
num_epochs = 50
learning_rate = 0.0001
image_size = 128

save_best_models_dir = 'best_models/'

dataset_train_dir = 'COCOdataset2017/annotations/instances_train2017.json'
dataset_test_dir = 'COCOdataset2017/annotations/instances_val2017.json'

class CocoDetectionURL(CocoDetection):
    def __init__(self, annFile, transform=None):
        super().__init__(root="", annFile=annFile, transform=None) 
        self.transform = transform

    def __getitem__(self, index):
        img_info = self.coco.loadImgs(self.ids[index])[0]
        img_url = img_info["coco_url"]

        response = urllib.request.urlopen(img_url)
        image = np.array(Image.open(io.BytesIO(response.read())).convert("RGB"))

        target = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_info["id"]))

        bboxes, labels = [], []
        for ann in target:
            x, y, w, h = ann["bbox"]
            bboxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        if self.transform:
            transformed = self.transform(image=image, bboxes=bboxes, class_labels=labels)
            image = transformed["image"]
            bboxes = transformed["bboxes"]
            labels = transformed["class_labels"]

        return image, torch.tensor(bboxes), torch.tensor(labels)


train_transform = A.Compose([A.SmallestMaxSize(max_size=image_size),
                             A.RandomCrop(height=image_size, width=image_size),
                             A.HorizontalFlip(p=0.5),
                             A.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.2, rotate_limit=30, p=0.5),
                             A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),
                             A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
                             A.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]),
                            ToTensorV2()], 
                            bbox_params=A.BboxParams(format='coco',
                                                     min_area=0, min_visibility=0.0, 
                                                     label_fields=['class_labels']))

test_transform = A.Compose([A.SmallestMaxSize(max_size=image_size),
                       A.RandomCrop(height=image_size, width=image_size),
                       A.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225]),
                       ToTensorV2()], 
                      bbox_params=A.BboxParams(format='coco',
                                               min_area=0, min_visibility=0.0, 
                                               label_fields=['class_labels']))

train_data = CocoDetectionURL(dataset_train_dir, transform=train_transform)
test_data = CocoDetectionURL(dataset_test_dir, transform=test_transform)


validation_split = 0.9
n_train_examples = int(len(train_data) * validation_split)
n_valid_examples = len(train_data) - n_train_examples

train_data, valid_data = random_split(train_data, [n_train_examples, n_valid_examples],
                                      generator=torch.Generator().manual_seed(42))
validation_split = 0.9

train_loader = DataLoader(train_data, batch_size=8, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
val_loader = DataLoader(valid_data, batch_size=8, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))
test_loader = DataLoader(test_data, batch_size=8, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

print(train_data[:10])