import os
import torch
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from PIL import Image

class CocoDataset(Dataset):
    def __init__(self, annotation_file, image_dir, transform=None):
        self.coco = COCO(annotation_file)
        self.transform = transform
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.image_dir = image_dir

        cat_ids = self.coco.getCatIds()
        self.cat_id_to_continuous = {cat_id: i for i, cat_id in enumerate(cat_ids)}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        img_id = self.ids[index]
        
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.image_dir, img_info['file_name'])

        image = Image.open(img_path).convert('RGB')

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        for ann in anns:
            x1, y1, w, h = ann['bbox']
            boxes.append([x1, y1, x1 + w, y1 + h])
            labels.append(self.cat_id_to_continuous[ann['category_id']])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if self.transform is not None:
            image = self.transform(image)

        return image, boxes, labels