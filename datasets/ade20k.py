from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from . import transforms
from .ade20k_meta import CLASS_NAMES

class_list = ['_aux_background_'] + list(CLASS_NAMES)

def read_names(folder, split):
    return [x.strip() for x in (Path(folder) / (split + '.txt')).read_text().splitlines() if x.strip()]

def read_mask(path):
    a = np.asarray(Image.open(path))
    if a.ndim != 2 or not np.all((a <= 150) | (a == 255)):
        raise ValueError('Expected original ADE20K indexed mask: ' + str(path))
    return a.astype(np.int64)

class ADE20KClsDataset(Dataset):
    def __init__(self, root_dir, name_list_dir, split='train', crop_size=320, rescale_range=(0.5,2.0), img_fliplr=True, ignore_index=255, **kwargs):
        self.root = Path(root_dir)
        self.names = read_names(name_list_dir, split)
        self.labels = np.load(Path(name_list_dir)/'cls_labels_onehot.npy', allow_pickle=True).item()
        self.crop_size, self.rescale_range = crop_size, rescale_range
        self.img_fliplr, self.ignore_index = img_fliplr, ignore_index
        if not self.names or any(np.asarray(self.labels[n]).shape != (150,) or not np.any(self.labels[n]) for n in self.names):
            raise ValueError('Training labels must be nonempty 150-dimensional image-level vectors.')
    def __len__(self):
        return len(self.names)
    def __getitem__(self, i):
        name = self.names[i]
        # No segmentation masks are opened in the training loader.
        image = np.asarray(Image.open(self.root/'images'/'training'/(name+'.jpg')).convert('RGB'))
        image = transforms.random_scaling(image, scale_range=self.rescale_range)
        if self.img_fliplr:
            image = transforms.random_fliplr(image)
        image, box = transforms.random_crop(image, crop_size=self.crop_size, mean_rgb=[0,0,0], ignore_index=self.ignore_index)
        image = np.ascontiguousarray(transforms.normalize_img(image).transpose(2,0,1))
        return name, image, np.asarray(self.labels[name], dtype=np.float32), box

class ADE20KSegDataset(Dataset):
    def __init__(self, root_dir, name_list_dir, split='val', **kwargs):
        self.root = Path(root_dir)
        self.names = read_names(name_list_dir, split)
        self.folder = 'training' if split.startswith('train') else 'validation'
    def __len__(self):
        return len(self.names)
    def __getitem__(self, i):
        name = self.names[i]
        image = np.asarray(Image.open(self.root/'images'/self.folder/(name+'.jpg')).convert('RGB'))
        mask = read_mask(self.root/'annotations'/self.folder/(name+'.png'))
        if image.shape[:2] != mask.shape:
            raise ValueError('Image/mask dimensions differ: '+name)
        return name, np.ascontiguousarray(transforms.normalize_img(image).transpose(2,0,1)), mask
