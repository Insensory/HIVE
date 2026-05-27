import torch
import argparse
import albumentations as A
import torch.nn as nn
from tqdm import tqdm
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from collections import OrderedDict

import utils
from models.pretrained import load_pretrained_model
from dataset.insect_dataset import IP102, HIVE, Mosquito
from configs.parser import load_yaml_as_dotdict
from metrics import Metrics


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(
        checkpoint_path, 
        map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        weights_only=False,
    )
    
    new_state_dict = OrderedDict()
    for k, v in checkpoint["model_state_dict"].items():
        name = k.replace("module.", "")
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint


@torch.inference_mode()
def test_model(model, dataloader, criterion, device):
    model.eval() 
    metric_runner = Metrics()
    pbar = tqdm(dataloader, desc="Testing", unit="batch", ncols=150)
    for data in pbar:
        images = data["images"].to(device)
        labels = data["labels"].to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        metric_runner.update(labels, outputs, loss.item())

        computed = metric_runner.compute()
        pbar.set_postfix({k:f'{v:.4f}' for k, v in computed.items()})
        
    test_metrics = metric_runner.finish()
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="vit",
                        help="resnet50 / tf_efficientnetv2_m / convnext_base / vit_base_patch16_224 / deit_base_patch16_224 / coatnet_0_rw_224")
    parser.add_argument("--dataset_name", default="hive", help="Dataset name (ip102 / hive)")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--problem", default="Species", help="Order / Family / Genus / Species")
    args = parser.parse_args()
    
    num_classes = utils.task(args.problem)
    
    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_{args.dataset_name}.yaml")
    
    utils.set_randomness(config.training.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_transform = A.Compose([
        A.Resize(height=config.dataset.image_size, width=config.dataset.image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    dataset_root = config.dataset.root
    if args.dataset_name == "ip102":
        test_dataset = IP102(root=dataset_root, transform=test_transform, split="test")
    elif args.dataset_name == "mosquito":
        test_dataset = Mosquito(root=dataset_root+"/valid", transform=test_transform)
    else:
        test_dataset = HIVE(root=dataset_root, transform=test_transform, split="test", problem=args.problem)
        
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=8)

    model = load_pretrained_model(config, num_classes).to(device)

    checkpoint = load_checkpoint(args.checkpoint, model)

    criterion = nn.CrossEntropyLoss()

    test_metrics = test_model(model, test_loader, criterion, device)
    print(f"\n[Test Metrics]")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
