import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import albumentations as A
import numpy as np

img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

tests = {
    'RandomResizedCrop_size_tuple': lambda: A.RandomResizedCrop(size=(224, 224), scale=(0.7, 1.0)),
    'RandomResizedCrop_size_int':   lambda: A.RandomResizedCrop(size=224, scale=(0.7, 1.0)),
    'Rotate':              lambda: A.Rotate(limit=15, p=1.0),
    'GaussianBlur':        lambda: A.GaussianBlur(blur_limit=(3, 5), p=1.0),
    'Sharpen':             lambda: A.Sharpen(p=1.0),
    'ColorJitter':         lambda: A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=1.0),
    'RandomGamma':         lambda: A.RandomGamma(p=1.0),
    'ToGray':              lambda: A.ToGray(p=1.0),
    'HorizontalFlip':      lambda: A.HorizontalFlip(p=1.0),
    'VerticalFlip':        lambda: A.VerticalFlip(p=1.0),
    'GaussNoise':          lambda: A.GaussNoise(p=1.0),
    'ISONoise':            lambda: A.ISONoise(p=1.0),
    'MultiplicativeNoise': lambda: A.MultiplicativeNoise(p=1.0),
    'ImageCompression':    lambda: A.ImageCompression(quality_range=(60, 99), p=1.0),
    'CoarseDropout':       lambda: A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=1.0),
    'ElasticTransform':    lambda: A.ElasticTransform(p=1.0),
    'GridDistortion':      lambda: A.GridDistortion(p=1.0),
    'CLAHE':               lambda: A.CLAHE(p=1.0),
    'Downscale':           lambda: A.Downscale(p=1.0),
}

for name, fn in tests.items():
    try:
        t = fn()
        result = t(image=img)
        shape = result['image'].shape
        print(f'OK   {name:<35} shape={shape}')
    except Exception as e:
        print(f'ERR  {name:<35} {str(e)[:80]}')
