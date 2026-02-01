from pycocotools.coco import COCO
from tqdm import notebook
import urllib.request
import os, cv2
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = (20.0, 10.0)

# Initialize COCO api for instance annotations
# COCO take the .json annotation file as input
coco = COCO('COCOdataset2017/annotations/instances_train2017.json')

# Get all categories
cats = coco.loadCats(coco.getCatIds())

# Print categories
nms=[cat['name'] for cat in cats]
print(f"{len(cats)} categories: \n{', '.join(nms)}")


# Specify classes to download
catIds = coco.getCatIds(catNms=['person', 'car', 'bicycle'])

# Get images ids
imgIds = coco.getImgIds(catIds=catIds)

# Load images
images = coco.loadImgs(imgIds)

print(len(imgIds))
print("imgIds: ", imgIds[0])
print("images: ", images[0])

im_folder = 'COCOdataset2017/images/train/'

# Display a random image
img = images[np.random.randint(0, len(imgIds))]
im = cv2.imread(im_folder + img['file_name'])
im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
plt.imshow(im)
plt.axis('off')
annIds = coco.getAnnIds(imgIds=img['id'], catIds=catIds, iscrowd=None)
anns = coco.loadAnns(annIds)
coco.showAnns(anns, draw_bbox=True)

# Show bbox labels
print([{nms[annot['category_id'] - 1]: annot['bbox']} for annot in anns])

plt.show()

 


