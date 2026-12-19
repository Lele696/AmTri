"""Cityscapes path and label utilities, independent of PyTorch."""
from pathlib import Path
import numpy as np
from PIL import Image
from .cityscapes_meta import to_train_ids

IMAGE_SUFFIX = '_leftImg8bit.png'

def read_names(folder, split):
    if split not in ('train', 'val'):
        raise ValueError('Only official train and val splits are supported.')
    names = [x.strip() for x in (Path(folder)/(split+'.txt')).read_text().splitlines() if x.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError('Empty or duplicate entries in ' + str(split) + '.txt')
    for name in names:
        city_from_name(name)
    return names

def city_from_name(name):
    # City names are the prefix before the sequence and frame numbers.
    parts = name.rsplit('_', 2)
    if (len(parts) != 3 or not parts[0] or not parts[1].isdigit()
            or not parts[2].isdigit() or '/' in name or '\\' in name):
        raise ValueError('Invalid Cityscapes sample ID: ' + name)
    return parts[0]

def image_path(root, split, name):
    return Path(root)/'leftImg8bit'/split/city_from_name(name)/(name+IMAGE_SUFFIX)

def mask_path(root, split, name):
    base = Path(root)/'gtFine'/split/city_from_name(name)
    raw = base/(name+'_gtFine_labelIds.png')
    train = base/(name+'_gtFine_labelTrainIds.png')
    # Explicit filename disambiguation: labelIds=7 means road, trainId=7 means traffic sign.
    if raw.is_file(): return raw, 'labelIds'
    if train.is_file(): return train, 'labelTrainIds'
    raise FileNotFoundError('Neither indexed labelIds nor labelTrainIds exists: ' + str(raw))

def read_mask(root, split, name):
    file, encoding = mask_path(root, split, name)
    with Image.open(file) as im:
        return to_train_ids(np.asarray(im), encoding)

def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))
