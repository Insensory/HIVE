import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
import albumentations as A
from tqdm import tqdm
from albumentations.pytorch import ToTensorV2
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import get_cosine_schedule_with_warmup
import utils
from collections import OrderedDict
from models.pretrained import HierarchicalClassifier, HierarchicalLoss
from dataset.insect_dataset import IP102, HIVEHMC, Mosquito
from configs.parser import load_yaml_as_dotdict
from torch import autocast
try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler
from torchmetrics.classification import MulticlassF1Score, MulticlassAccuracy
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


def setup_distributed_training(rank, world_size, config, gpu_id):
    os.environ["MASTER_ADDR"] = config.server.master_addr
    os.environ["MASTER_PORT"] = config.server.master_port
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["NCCL_P2P_DISABLE"] = "1"
    
    torch.cuda.set_device(gpu_id)
    
    dist.init_process_group(
        backend=config.server.backend,
        rank=rank,
        world_size=world_size,
    )


def cleanup_distributed():
    dist.destroy_process_group()


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    new_state_dict = OrderedDict()
    for k, v in checkpoint["model_state_dict"].items():
        new_state_dict["module." + k] = v
    model.load_state_dict(new_state_dict)

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    print(f"[Checkpoint] Loaded from '{checkpoint_path}' epoch {checkpoint['epoch']}")
    return checkpoint["epoch"]


def get_dataloaders(problem, config, rank, world_size):
    dataset_root = config.dataset.root

    train_transform = A.Compose([
        A.Resize(height=224, width=224),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=30, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    valid_test_transform = A.Compose([
        A.Resize(height=config.dataset.image_size, width=config.dataset.image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    if config.dataset.name == "ip102":
        train_dataset = IP102(root=dataset_root, transform=train_transform, split="train")
        val_dataset = IP102(root=dataset_root, transform=valid_test_transform, split="val")

    elif config.dataset.name == "hive":
        train_dataset = HIVEHMC(root=dataset_root, transform=train_transform, split="train")
        val_dataset = HIVEHMC(root=dataset_root, transform=valid_test_transform, split="val")

    elif config.dataset.name == "mosquito":
        train_dataset = Mosquito(root=dataset_root + "/train", transform=train_transform)
        val_dataset = Mosquito(root=dataset_root + "/valid", transform=valid_test_transform)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    batch_size = config.training.batch_size // world_size

    return {
        "train": DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler,
                            num_workers=config.dataset.num_workers,
                            pin_memory=True, shuffle=(train_sampler is None), persistent_workers=True),
        "val": DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler,
                          num_workers=config.dataset.num_workers,
                          pin_memory=True, shuffle=False, persistent_workers=True),
    }


def train_one_epoch(config, model, dataloader, criterion, optimizer, scaler, device, num_classes, rank, epoch):
    model.train()

    running_loss = 0.0
    total_size = 0

    metrics = {level: {
        'f1': MulticlassF1Score(num_classes=num_classes[level], average='macro').to(device),
        'acc1': MulticlassAccuracy(num_classes=num_classes[level], top_k=1).to(device),
        'acc5': MulticlassAccuracy(num_classes=num_classes[level], top_k=5).to(device),
    } for level in ['Order', 'Family', 'Genus', 'Species']}

    pbar = tqdm(dataloader, disable=(rank != 0), ncols=150)

    for batch_idx, data in enumerate(pbar):
        images = data["images"].to(device)
        labels = {
            "Order": data["labels"]["Order"].to(device),
            "Family": data["labels"]["Family"].to(device),
            "Genus": data["labels"]["Genus"].to(device),
            "Species": data["labels"]["Species"].to(device),
        }

        optimizer.zero_grad()

        if config.training.fp16:
            with autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        batch_size = labels["Species"].size(0)
        total_size += batch_size
        running_loss += loss.item() * batch_size

        for level in ['Order', 'Family', 'Genus', 'Species']:
            metrics[level]['f1'].update(outputs[level], labels[level])
            metrics[level]['acc1'].update(outputs[level], labels[level])
            metrics[level]['acc5'].update(outputs[level], labels[level])

        pbar.set_postfix({
            "loss": f"{running_loss / total_size:.4f}",
            "acc1": f"{metrics['Species']['acc1'].compute().item() * 100:.2f}%",
            "acc5": f"{metrics['Species']['acc5'].compute().item() * 100:.2f}%",
            "f1": f"{metrics['Species']['f1'].compute().item() * 100:.2f}%"
        })
        
        

    return {
        "Loss": running_loss / total_size,
        "Acc@1": {level: metrics[level]['acc1'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
        "Acc@5": {level: metrics[level]['acc5'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
        "F1": {level: metrics[level]['f1'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
    }, total_size


@torch.no_grad()
def validate_one_epoch(config, model, dataloader, criterion, scaler, device, num_classes, rank, epoch):
    model.eval()
    running_loss = 0.0
    total_size = 0

    metrics = {level: {
        'f1': MulticlassF1Score(num_classes=num_classes[level], average='weighted').to(device),
        'acc1': MulticlassAccuracy(num_classes=num_classes[level], top_k=1).to(device),
        'acc5': MulticlassAccuracy(num_classes=num_classes[level], top_k=5).to(device),
    } for level in ['Order', 'Family', 'Genus', 'Species']}

    pbar = tqdm(dataloader, disable=(rank != 0), ncols=150)

    for data in pbar:
        images = data["images"].to(device)
        labels = {
            "Order": data["labels"]["Order"].to(device),
            "Family": data["labels"]["Family"].to(device),
            "Genus": data["labels"]["Genus"].to(device),
            "Species": data["labels"]["Species"].to(device),
        }

        # 모델 예측
        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels["Species"].size(0)
        total_size += batch_size  # 전체 크기 업데이트
        running_loss += loss.item() * batch_size

        for level in ['Order', 'Family', 'Genus', 'Species']:
            metrics[level]['f1'].update(outputs[level], labels[level])
            metrics[level]['acc1'].update(outputs[level], labels[level])
            metrics[level]['acc5'].update(outputs[level], labels[level])
            
    return {
        "Loss": running_loss / total_size,
        "Acc@1": {level: metrics[level]['acc1'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
        "Acc@5": {level: metrics[level]['acc5'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
        "F1": {level: metrics[level]['f1'].compute().item() for level in ['Order', 'Family', 'Genus', 'Species']},
    }


def save_checkpoint(epoch, model, optimizer, scheduler, scaler, metrics, config, mode="best"):
    checkpoint_dir = os.path.join(config.checkpoint.save_dir, f"seed_{config.training.random_seed}", config.problem)
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_to_save = model.module if isinstance(model, DDP) else model

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_to_save.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "metrics": metrics,
        "config": config,
    }

    path = os.path.join(checkpoint_dir, f"{config.checkpoint.filename}_{mode}.pth")
    torch.save(checkpoint, path)
    print(f"[Checkpoint] Saved to {path}")

def update_best_accuracy(current_accuracies, best_accuracies, epoch, model, optimizer, scheduler, scaler, val_metrics, config):
    for level in ['Order', 'Family', 'Genus', 'Species']:
        if current_accuracies[level] > best_accuracies[level]:
            best_accuracies[level] = current_accuracies[level]
            save_checkpoint(epoch, model, optimizer, scheduler, scaler, val_metrics, config, f"best_{level}")
            
            
def train_model(rank, world_size, config, problem, resume, device_list):
    gpu_id = int(device_list[rank])
    print(f"[Rank {rank}] → GPU {gpu_id}")

    torch.cuda.set_device(gpu_id)

    if world_size > 1:
        setup_distributed_training(rank, world_size, config, gpu_id)

    device = torch.device(f"cuda:{gpu_id}")

    num_classes = utils.task(problem)
    model = HierarchicalClassifier(config.model.name, num_classes).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[gpu_id], output_device=gpu_id)

    criterion = HierarchicalLoss().to(device)

    dataloaders = get_dataloaders(problem, config, rank, world_size)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        betas=(config.optimizer.beta1, config.optimizer.beta2),
        weight_decay=config.optimizer.weight_decay,
    )

    if config.scheduler.name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.training.epochs
        )

    elif config.scheduler.name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.scheduler.step_size,
            gamma=config.scheduler.gamma
        )

    elif config.scheduler.name == "linear":
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=config.scheduler.start_factor,
            end_factor=config.scheduler.end_factor,
            total_iters=config.training.epochs,
        )

    elif config.scheduler.name == "warmup":
        steps_per_epoch = len(dataloaders["train"])
        total_steps = config.training.epochs * steps_per_epoch
        warmup_steps = int(config.scheduler.warmup_ratio * total_steps)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            t_initial=total_steps,
            warmup_t=warmup_steps,
            warmup_lr_init=1e-6,
            lr_min=1e-6,
            cycle_limit=1,
            t_in_epochs=False,
        )

    scaler = GradScaler() if config.training.fp16 else None

    start_epoch = 0
    if resume != "":
        start_epoch = load_checkpoint(resume, model, optimizer, scheduler, scaler)

    if rank == 0:
        log_dir = os.path.join(
            config.logging.log_dir,
            config.model.name,
            config.dataset.name,
            problem,
            f"seed_{config.training.random_seed}",
        )
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)

    global_step = 0
    best_accuracies = {'Order': 0.0,'Family': 0.0,'Genus': 0.0,'Species': 0.0}
    for epoch in range(start_epoch, config.training.epochs):
        if world_size > 1:
            dataloaders["train"].sampler.set_epoch(epoch)
            dataloaders["val"].sampler.set_epoch(epoch)

        if rank == 0:
            print(f"\n[Epoch {epoch+1}/{config.training.epochs}]")

        train_metrics, batch_step = train_one_epoch(
            config, model, dataloaders["train"],
            criterion, optimizer, scaler, device,
            num_classes, rank, epoch
        )

        val_metrics = validate_one_epoch(
            config, model, dataloaders["val"],
            criterion, scaler, device,
            num_classes, rank, epoch
        )
        print("val_metrics", val_metrics)

        if config.scheduler.name in ["cosine", "step", "linear"]:
            scheduler.step()
        elif config.scheduler.name == "warmup":
            global_step += batch_step
            scheduler.step_update(global_step)

        if rank == 0:
            for k, v in train_metrics.items():
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        writer.add_scalar(f"Train/{k}_{sub_k}", sub_v, epoch)
                else:
                    writer.add_scalar(f"Train/{k}", v, epoch)

            for k, v in val_metrics.items():
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        writer.add_scalar(f"Val/{k}_{sub_k}", sub_v, epoch)
                else:
                    writer.add_scalar(f"Val/{k}", v, epoch)

            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

            current_accuracies = {
                'Order': val_metrics.get("Acc@1", {}).get('Order', 0),
                'Family': val_metrics.get("Acc@1", {}).get('Family', 0),
                'Genus': val_metrics.get("Acc@1", {}).get('Genus', 0),
                'Species': val_metrics.get("Acc@1", {}).get('Species', 0)
            }
            
            update_best_accuracy(current_accuracies, best_accuracies, epoch, model, optimizer, scheduler, scaler, val_metrics, config)

            if all(current_accuracies[level] > 0 for level in ['Order', 'Family', 'Genus', 'Species']):
                save_checkpoint(epoch, model, optimizer, scheduler, scaler, val_metrics, config, "best_all")

            save_checkpoint(epoch, model, optimizer, scheduler, scaler, val_metrics, config, "latest")
        
    if rank == 0:
        writer.close()

    if world_size > 1:
        cleanup_distributed()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="vit_base_patch16_224")
    p.add_argument("--dataset_name", default="hive")
    p.add_argument("--problem", default="Species")
    p.add_argument("--resume", default="")

    args = p.parse_args()
    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_{args.dataset_name}_hmc.yaml")

    config.problem = args.problem
    utils.set_randomness(config.training.random_seed)

    device_list = [d.strip() for d in config.training.device.split(",")]
    world_size = len(device_list)

    if world_size > 1:
        mp.spawn(
            train_model,
            args=(world_size, config, args.problem, args.resume, device_list),
            nprocs=world_size,
            join=True
        )
    else:
        train_model(0, 1, config, args.problem, args.resume, device_list)
