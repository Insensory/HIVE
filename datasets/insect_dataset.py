import os
import cv2
import json
import pandas as pd
import albumentations as A
from typing import Optional, Any, Dict, Sequence
from pathlib import Path
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder

class IP102(Dataset):
    def __init__(self, root: str, transform:A.Compose=None, split: str='train'):
        assert split in ['train', 'val', 'test']
        self.image_list = []
        self.label_list = []

        with open(os.path.join(root, f'{split}.txt')) as f:
            lines = f.readlines()

        for line in lines:
            filename, class_id = line.strip().split()
            class_id = int(class_id)

            self.image_list.append(os.path.join(root, 'images', filename))
            self.label_list.append(class_id)

        self.transform = transform
        print(f"Dataset has {len(self.image_list)} images")
    def __len__(self):
        return len(self.image_list)
    def __getitem__(self, index):
        """Loads an image using OpenCV and applies Albumentations transformations."""
        image_path = self.image_list[index]
        label = self.label_list[index]
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Error loading image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]

        return {"images": image, "labels": label}

class HIVE(Dataset):
    def __init__(
        self, 
        root: str, 
        transform: A.Compose = None, 
        split: str ='train', # train, val, test
        problem: str = 'Species', # Order, Family, Genus, Species
    ):
        assert split in ['train', 'val', 'test']
        assert problem in ['Order', 'Family', 'Genus', 'Species']
        
        self.root = root
        self.transform = transform
        self.split = split
        self.problem = problem
        
        # setup the image, label list
        df = pd.read_csv(f"{root}/{split}.csv")
        print(f"{split}",len(df))
        
        # load the image path and each label
        self.image_list = [p for p in df["id"].tolist() if not p.endswith(".gif")]
        self.label_list = df[problem].values.tolist()
        
        # load the insect label (order, family, genus, species)
        with open(f"{root}/labels.json", "r", encoding="utf-8") as f:
            self.label_map = json.load(f)[problem]
    def __len__(self):
        return len(self.image_list)
    def __getitem__(self, index):
        image_path = self.image_list[index]
        
        image = cv2.imread(Path(self.root, "images", image_path))
        if image is None:
            raise ValueError(f"Error loading image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        
        label = self.label_map[self.label_list[index]]

        return {"images": image, "labels": label, "image_path": image_path}


class HIVEHMC(Dataset):
    def __init__(self,  root: str,  transform: A.Compose = None,  split: str = 'train'):
        assert split in ['train', 'val', 'test']
        
        self.root = root
        self.transform = transform
        self.split = split
        
        df = pd.read_csv(f"{root}/{split}_df_filtered.csv")
        print(f"{split} dataset size:", len(df))
        
        self.image_list = [p for p in df["id"].tolist()]
        self.labels = {
            "Order": df["Order"].values.tolist(),
            "Family": df["Family"].values.tolist(),
            "Genus": df["Genus"].values.tolist(),
            "Species": df["Species"].values.tolist(),
        }

        with open(f"{root}/labels.json", "r", encoding="utf-8") as f:
            self.full_label_map = json.load(f)
            
        self.label_maps = {
            "Order": self.full_label_map["Order"],
            "Family": self.full_label_map["Family"],
            "Genus": self.full_label_map["Genus"],
            "Species": self.full_label_map["Species"],
        }

        self.idx_to_name = {level: {v: k for k, v in label_map.items()} for level, label_map in self.label_maps.items()}
        self.num_classes = {level: len(label_map) for level, label_map in self.label_maps.items()}
    def __len__(self):
        return len(self.image_list)
    def __getitem__(self, index):
        image_path = self.image_list[index]
        
        image = cv2.imread(Path(self.root, "real_images", image_path))
        if image is None:
            raise ValueError(f"Error loading image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        
        order_label = self.label_maps["Order"][self.labels["Order"][index]]
        family_label = self.label_maps["Family"][self.labels["Family"][index]]
        genus_label = self.label_maps["Genus"][self.labels["Genus"][index]]
        species_label = self.label_maps["Species"][self.labels["Species"][index]]

        return {
            "images": image, 
            "labels": {
                "Order": order_label, 
                "Family": family_label, 
                "Genus": genus_label, 
                "Species": species_label
            }, 
            "image_path": image_path
        }


class Mosquito(ImageFolder):
    def __init__(
        self,
        root: str,
        transform: Any,  # albumentations.Compose
        valid_exts: Optional[Sequence[str]] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
    ):
        def _is_valid(path: str) -> bool:
            return valid_exts is None or Path(path).suffix.lower() in valid_exts

        super().__init__(root=root, transform=None, target_transform=None, is_valid_file=_is_valid)
        self.root = Path(root)
        self.transform = transform
        self.idx_to_class: Dict[int, str] = {v: k for k, v in self.class_to_idx.items()}
        
        print("class_to_idx", self.class_to_idx)
        print("idx_to_class", self.idx_to_class)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path, target = self.samples[index]
        class_name = self.idx_to_class[target]

        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Error loading image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]

        return {
            "images": img,            # torch.Tensor (C,H,W)
            "labels": target,         # int
            "image_path": path,       # str
            "class_name": class_name  # str
        }
