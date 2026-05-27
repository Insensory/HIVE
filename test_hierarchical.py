import os
import random
import numpy as np
import argparse
import torch
import albumentations as A
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import OrderedDict

import utils
from models.pretrained import HierarchicalClassifier, HierarchicalLoss
from dataset.insect_dataset import IP102, HIVEHMC, Mosquito 
from configs.parser import load_yaml_as_dotdict
from metrics import Metrics


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    
def load_checkpoint(checkpoint_path, model, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    new_state_dict = OrderedDict()
    state_dict_key = "model_state_dict" if "model_state_dict" in checkpoint else "state_dict"
    for k, v in checkpoint[state_dict_key].items():
        name = k.replace("module.", "")  # DDP 학습 흔적 제거
        new_state_dict[name] = v
    
    model.load_state_dict(new_state_dict)
    return checkpoint
            
            
@torch.inference_mode()
def test_model(model, dataloader, criterion, device):
    model.eval()
    
    levels = ["Order", "Family", "Genus", "Species"]
    metrics_dict = {level: Metrics() for level in levels}
    pbar = tqdm(dataloader, desc="Testing", unit="batch", ncols=150)
    for data in pbar:
        images = data["images"].to(device)
        batch_labels = data["labels"]
        targets = {level: batch_labels[level].to(device) for level in levels}
        outputs = model(images)
        loss = criterion(outputs, targets)
        for level in levels:
            metrics_dict[level].update(targets[level], outputs[level], loss.item() / len(levels))

        species_computed = metrics_dict["Species"].compute()
        pbar.set_postfix({f"S_{k}": f"{v:.3f}" for k, v in species_computed.items()})
        
    final_results = {level: metrics_dict[level].finish() for level in levels}
    return final_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="convnext_base", help="timm model name")
    parser.add_argument("--dataset_name", default="hive", help="Dataset name")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--seed", default=2026)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--save_dir", required=True, help="Directory to save metric text summaries")
    args = parser.parse_args()
    
    num_classes_dict = {
        'Order': 23, 
        'Family': 79, 
        'Genus': 4229, 
        'Species': 13434
    }
    
    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_{args.dataset_name}_hmc.yaml")

    random_seed = int(args.seed)
    utils.set_randomness(random_seed)

    print("random_seed", random_seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu != "-1" else "cpu")

    test_transform = A.Compose([
        A.Resize(height=config.dataset.image_size, width=config.dataset.image_size),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    dataset_root = config.dataset.root
    test_dataset = HIVEHMC(root=dataset_root, transform=test_transform, split="test")
        
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size if hasattr(config.training, 'batch_size') else 128,
        shuffle=False,
        num_workers=8,
        worker_init_fn=seed_worker, 
    )

    model = HierarchicalClassifier(args.model_name, num_classes_dict).to(device)
    checkpoint = load_checkpoint(args.checkpoint, model, device)
    print(f"Loaded checkpoint from {args.checkpoint}")

    criterion = HierarchicalLoss()

    # 테스트 실행
    test_metrics = test_model(model, test_loader, criterion, device)
    
    os.makedirs(args.save_dir, exist_ok=True)
    save_filename = f"Hierarchical-{args.model_name}-{random_seed}-metrics.txt"
    save_path = os.path.join(args.save_dir, save_filename)
    
    with open(save_path, "w") as f:
        # 터미널 화면 출력과 동시에 파일에 기록 바인딩
        header = f"==================================================\n" \
                 f" [Hierarchical Classification Metrics]\n" \
                 f" Model: {args.model_name} | Seed: {random_seed}\n" \
                 f"=================================================="
        print("\n" + header)
        f.write(header + "\n")
        
        for level, metrics in test_metrics.items():
            level_title = f"\n>>> Level: {level}"
            print(level_title)
            f.write(level_title + "\n")
            
            for k, v in metrics.items():
                metric_line = f"  - {k}: {v:.4f}"
                print(metric_line)
                f.write(metric_line + "\n")
                
        footer = "=================================================="
        print(footer + "\n")
        f.write("\n" + footer + "\n")
        
    print(f"[Metric Log Saved] -> {save_path}\n")