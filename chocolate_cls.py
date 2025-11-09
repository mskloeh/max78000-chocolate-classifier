###################################################################################################
#
# Copyright (C) 2022 Maxim Integrated Products, Inc. All Rights Reserved.
#
###################################################################################################
"""
White vs Dark Chocolate Dataset
(based on cats_vs_dogs dataset loader)
"""

import os
import torch
import torchvision
from torchvision import transforms
import ai8x

from PIL import Image
import errno
import shutil
import sys

torch.manual_seed(0)


def augment_affine_jitter_blur(orig_img):
    """
    Augment with multiple transformations
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), shear=5),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.2),
        transforms.CenterCrop((180, 180)),
        transforms.ColorJitter(brightness=.7),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5)),
        transforms.RandomHorizontalFlip(),
    ])
    return train_transform(orig_img)


def augment_blur(orig_img):
    """
    Augment with center crop and blurring
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((220, 220)),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))
    ])
    return train_transform(orig_img)


def chocolate_get_datasets(data, load_train=True, load_test=True, aug=2):
    """
    Load White vs Dark chocolate dataset.
    Expects:
      data/chocolate_cls/train/white
      data/chocolate_cls/train/dark
      data/chocolate_cls/test/white
      data/chocolate_cls/test/dark
    """
    (data_dir, args) = data
    path = data_dir
    dataset_path = os.path.join(path, "chocolate_cls")
    is_dir = os.path.isdir(dataset_path)
    if not is_dir:
        print("******************************************")
        print("Chocolate dataset not found.")
        print("Create folders like this:")
        print("  data/chocolate_cls/train/white")
        print("  data/chocolate_cls/train/dark")
        print("  data/chocolate_cls/test/white")
        print("  data/chocolate_cls/test/dark")
        print("Then re-run. The script will make an 'augmented' folder.")
        print("******************************************")
        sys.exit("Dataset not found!")
    else:
        processed_dataset_path = os.path.join(dataset_path, "augmented")

        if os.path.isdir(processed_dataset_path):
            print("augmented folder exists. Remove if you want to regenerate")

        train_path = os.path.join(dataset_path, "train")
        test_path = os.path.join(dataset_path, "test")
        processed_train_path = os.path.join(processed_dataset_path, "train")
        processed_test_path = os.path.join(processed_dataset_path, "test")

        if not os.path.isdir(processed_dataset_path):
            os.makedirs(processed_dataset_path, exist_ok=True)
            os.makedirs(processed_test_path, exist_ok=True)
            os.makedirs(processed_train_path, exist_ok=True)

            # create label folders under processed/train
            for d in os.listdir(train_path):
                mk = os.path.join(processed_train_path, d)
                try:
                    os.mkdir(mk)
                except OSError as e:
                    if e.errno == errno.EEXIST:
                        print(f'{mk} already exists!')
                    else:
                        raise

            # create label folders under processed/test
            for d in os.listdir(test_path):
                mk = os.path.join(processed_test_path, d)
                try:
                    os.mkdir(mk)
                except OSError as e:
                    if e.errno == errno.EEXIST:
                        print(f'{mk} already exists!')
                    else:
                        raise

            # copy test images as-is
            test_cnt = 0
            for (dirpath, _, filenames) in os.walk(test_path):
                print(f'copying {dirpath} -> {processed_test_path}')
                for filename in filenames:
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        relsourcepath = os.path.relpath(dirpath, test_path)
                        destpath = os.path.join(processed_test_path, relsourcepath)
                        os.makedirs(destpath, exist_ok=True)
                        destfile = os.path.join(destpath, filename)
                        shutil.copyfile(os.path.join(dirpath, filename), destfile)
                        test_cnt += 1

            # copy + augment train images
            train_cnt = 0
            for (dirpath, _, filenames) in os.walk(train_path):
                print(f'copying and augmenting {dirpath} -> {processed_train_path}')
                for filename in filenames:
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        relsourcepath = os.path.relpath(dirpath, train_path)
                        destpath = os.path.join(processed_train_path, relsourcepath)
                        os.makedirs(destpath, exist_ok=True)

                        srcfile = os.path.join(dirpath, filename)
                        destfile = os.path.join(destpath, filename)

                        # original
                        shutil.copyfile(srcfile, destfile)
                        train_cnt += 1

                        orig_img = Image.open(srcfile).convert("RGB")

                        # simple blur/crop
                        aug_img = augment_blur(orig_img)
                        augfile = destfile[:-4] + '_ab0.jpg'
                        aug_img.save(augfile)
                        train_cnt += 1

                        # random strong augs
                        for i in range(aug):
                            aug_img = augment_affine_jitter_blur(orig_img)
                            augfile = destfile[:-4] + f'_aj{i}.jpg'
                            aug_img.save(augfile)
                            train_cnt += 1

            print(f'Augmented dataset: {test_cnt} test, {train_cnt} train samples')

    # ---- build torchvision datasets from the processed folders ----
    if load_train:
        train_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            ai8x.normalize(args=args),
        ])
        train_dataset = torchvision.datasets.ImageFolder(
            root=processed_train_path,
            transform=train_transform
        )
    else:
        train_dataset = None

    if load_test:
        test_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            ai8x.normalize(args=args),
        ])
        test_dataset = torchvision.datasets.ImageFolder(
            root=processed_test_path,
            transform=test_transform
        )
        if getattr(args, "truncate_testset", False):
            test_dataset.samples = test_dataset.samples[:1]
    else:
        test_dataset = None

    return train_dataset, test_dataset


datasets = [
    {
        'name': 'chocolate_cls',          # this is what you use in --dataset ...
        'input': (3, 128, 128),
        'output': ('white', 'dark'),      # 2 classes
        'loader': chocolate_get_datasets,
    },
]
