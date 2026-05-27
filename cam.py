import os
import argparse
import torch
import albumentations as A
import torch.nn as nn
import numpy as np
import cv2
from glob import glob
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from collections import OrderedDict
import utils
from models.pretrained import load_pretrained_model
from configs.parser import load_yaml_as_dotdict
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.reshape_transforms import vit_reshape_transform

class InsectImageDataset(Dataset):
    def __init__(
        self, 
        root: str, 
        transform: A.Compose = None, 
        dataset_name: str = None,
        problem: str = None,
    ):
        self.root = root
        self.transform = transform
        self.dataset_name = dataset_name
        
        patterns = ['*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff','*.gif','*.webp','*.ppm','*.pgm','*.avif','*.heic','*.heif']
        self.image_list = sorted(
            sum((glob(os.path.join(root, pat)) for pat in patterns), [])
        )
        print("image_list", self.image_list)
    def __len__(self):
        return len(self.image_list)
        
    def __getitem__(self, index):
        image_path = self.image_list[index]
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Error loading image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        
        label = int(image_path.split(".")[0].split("label=")[-1])
        
        id_ = image_path.split("/")[-1].split(".")[0] 

        return {"images": image, "image_path": image_path, "labels": label, "id":id_}

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    Loads a model checkpoint and restores model, optimizer, and scheduler states.

    Args:
        checkpoint_path (str): Path to the saved checkpoint.
        model (torch.nn.Module): Model to load weights into.
        optimizer (torch.optim.Optimizer, optional): Optimizer to restore state.
        scheduler (torch.optim.lr_scheduler, optional): Scheduler to restore state.

    Returns:
        dict: Loaded checkpoint containing additional metadata (epoch, best_acc, config, etc.).
    """
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"), weights_only=False)
    
    new_state_dict = OrderedDict()
    for k, v in checkpoint["model_state_dict"].items():
        name = k.replace("module.", "")  # remove `module.`
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=False)

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint

def cnn_cam(root, config, model, test_loader):
    for idx, data in enumerate(pbar):
        id_ = data["id"]
        image_path = data["image_path"]
        input_tensor = data["images"].to(device)
        labels = data["labels"].to(device)
        targets = [ClassifierOutputTarget(labels)]
        # Normalize and convert tensor to RGB NumPy image for CAM overlay
        input_numpy = input_tensor[0].detach().cpu().numpy()
        input_numpy = np.transpose(input_numpy, (1, 2, 0))  # CHW -> HWC
        rgb_img = (input_numpy * std + mean)
        rgb_img = np.clip(rgb_img, 0, 1).astype(np.float32)

        with EigenCAM(model=model, target_layers=target_layers) as cam:
          grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
          grayscale_cam = grayscale_cam[0, :]
          visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
          model_outputs = cam.outputs
          print(model_outputs)
          
          if config.problem != "":
              save_dir = f"{root}/{args.model_name}/{config.dataset_name}/{config.problem}"
          else:
              save_dir = f"{root}/{args.model_name}/{config.dataset_name}"
          os.makedirs(save_dir, exist_ok=True)
          
          save_path = os.path.join(save_dir, f"{id_}_{labels.item()}.jpg")
          cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
          print(f"Saved to {save_path}")

def vit_cam(root, config, model, test_loader):
    pbar = tqdm(test_loader, desc="Testing", unit="batch", ncols=150)
    for idx, data in enumerate(pbar):
        id_ = data["id"]
        image_path = data["image_path"]
        input_tensor = data["images"].to(device)
        labels = data["labels"].to(device)
        targets = [ClassifierOutputTarget(labels)]
        # Normalize and convert tensor to RGB NumPy image for CAM overlay
        input_numpy = input_tensor[0].detach().cpu().numpy()
        input_numpy = np.transpose(input_numpy, (1, 2, 0))  # CHW -> HWC
        rgb_img = (input_numpy * std + mean)
        rgb_img = np.clip(rgb_img, 0, 1).astype(np.float32)

        # Construct the CAM object once, and then re-use it on many images.
        with EigenCAM(model=model, target_layers=target_layers, reshape_transform=vit_reshape_transform) as cam:
          grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
          grayscale_cam = grayscale_cam[0, :]
          visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
          
          if config.problem != "":
              save_dir = f"{root}/{args.model_name}/{config.dataset_name}/{config.problem}"
          else:
              save_dir = f"{root}/{args.model_name}/{config.dataset_name}"
          os.makedirs(save_dir, exist_ok=True)
          save_path = os.path.join(save_dir, f"{id_}_{labels.item()}.jpg")
          cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
          print(f"Saved to {save_path}")

def get_target_layer(model_name: str):
    if model_name in ["resnet50"]:
        target_layers = [model.layer4[-1].conv2]
    elif model_name in ["vit_base_patch16_224", "deit_base_patch16_224"]:
        target_layers = [model.blocks[-1].norm1]
    elif model_name in ["tf_efficientnetv2_m"]:
        target_layers = [model.conv_head]
    elif model_name in ["coatnet_0_rw_224"]:
        target_layers = [model.norm]
    elif model_name in ["convnext_base"]:
        target_layers = [model.stages[-1].blocks[-1].conv_dw]
    
    return target_layers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="resnet50", 
                        help="resnet50 / tf_efficientnetv2_m / convnext_base / vit_base_patch16_224 / deit_base_patch16_224 / coatnet_0_rw_224")
    parser.add_argument("--dataset_name", default="hive_test", help="ip102_test / hive_test")
    parser.add_argument("--image_size", default=224, type=int)
    parser.add_argument("--checkpoint", required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--problem", default="", help="Order / Family / Genus / Species")
    args = parser.parse_args()
    
    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_{args.dataset_name}.yaml")
    
    if args.dataset_name == "ip102":
        num_classes = 102
        cam_test_root = f"cam_results/{args.dataset_name}"
    elif args.dataset_name == "mosquito":
        num_classes = 6
        cam_test_root = f"cam_results/{args.dataset_name}"
    else: # hive
        num_classes = utils.task(args.problem)
        cam_test_root = f"cam_results/{args.dataset_name}/data/{args.problem}"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    test_transform = A.Compose([
        A.Resize(height=args.image_size, width=args.image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    # Load Dataset
    test_dataset = InsectImageDataset(
        root=cam_test_root, 
        transform=test_transform, 
        dataset_name=args.dataset_name,
        problem=args.problem,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

    model = load_pretrained_model(config, num_classes).to(device)
    model.eval()

    # Load Checkpoint
    checkpoint = load_checkpoint(args.checkpoint, model)
    target_layers = get_target_layer(args.model_name)
    print("target_layers", target_layers)
    pbar = tqdm(test_loader, desc="Testing", unit="batch", ncols=150)
    
    if args.model_name in ["resnet50", "tf_efficientnetv2_m", "coatnet_0_rw_224", "convnext_base"]:
        cnn_cam(cam_test_root, args, model, test_loader)
        
    elif args.model_name in ["vit_base_patch16_224", "deit_base_patch16_224"]:
        vit_cam(cam_test_root, args, model, test_loader)
        