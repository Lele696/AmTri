"""Image-level WSSS training loader and independent dense validation loader."""
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from . import transforms
from .cityscapes_meta import CLASS_NAMES, NUM_CLASSES
from .cityscapes_io import read_names, read_mask, image_path, load_rgb

class_list = ['_aux_background_'] + list(CLASS_NAMES)

class CityscapesClsDataset(Dataset):
    def __init__(self, root_dir, name_list_dir, split='train', crop_size=320,
                 rescale_range=(0.5,2.0), img_fliplr=True, ignore_index=255,
                 train_long_side=640, **kwargs):
        if split != 'train':
            raise ValueError('Training must use official train split.')
        self.root = Path(root_dir)
        self.names = read_names(name_list_dir, split)
        self.labels = np.load(Path(name_list_dir)/'cls_labels_onehot.npy', allow_pickle=True).item()
        self.crop_size, self.rescale_range = crop_size, rescale_range
        self.train_long_side = train_long_side
        self.img_fliplr, self.ignore_index = img_fliplr, ignore_index
        for name in self.names:
            v = np.asarray(self.labels[name])
            if v.shape != (NUM_CLASSES,) or not np.all((v == 0) | (v == 1)) or not np.any(v):
                raise ValueError('Expected nonempty 19-D multi-hot vector: ' + name)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        # No pixel labels, boxes, or coordinates derived from masks are used here.
        image = load_rgb(image_path(self.root, 'train', name))
        if self.train_long_side > 0:
            h,w = image.shape[:2]
            r = self.train_long_side / max(h,w)
            size = (max(1,round(w*r)),max(1,round(h*r)))
            image = np.asarray(Image.fromarray(image).resize(size, getattr(Image,'Resampling',Image).BILINEAR))
        image = transforms.random_scaling(image, scale_range=self.rescale_range)
        if self.img_fliplr:
            image = transforms.random_fliplr(image)
        image, box = transforms.random_crop(
            image, crop_size=self.crop_size, mean_rgb=[0,0,0], ignore_index=self.ignore_index)
        image = np.ascontiguousarray(transforms.normalize_img(image).transpose(2,0,1))
        return name, image, np.asarray(self.labels[name],dtype=np.float32), box

class CityscapesSegDataset(Dataset):
    def __init__(self, root_dir, name_list_dir, split='val', **kwargs):
        if split != 'val':
            raise ValueError('Dense evaluation only uses the official validation split.')
        self.root = Path(root_dir)
        self.names = read_names(name_list_dir, split)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        image = load_rgb(image_path(self.root,'val',name))
        mask = read_mask(self.root,'val',name)
        if image.shape[:2] != mask.shape:
            raise ValueError('Image/mask dimensions differ: ' + name)
        return name, np.ascontiguousarray(transforms.normalize_img(image).transpose(2,0,1)), mask.astype(np.int64)
