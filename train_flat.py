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
import utils
from collections import OrderedDict
from models.pretrained import load_pretrained_model
from dataset.insect_dataset import IP102, HIVE, Mosquito
from configs.parser import load_yaml_as_dotdict
from torch.amp import autocast, GradScaler
from torchmetrics.classification import MulticlassF1Score, MulticlassAccuracy
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
    
    
def setup_distributed_training(rank, world_size, config):
    """Initialize Distributed Data Parallel (DDP) setup."""
    os.environ["MASTER_ADDR"] = config.server.master_addr
    os.environ["MASTER_PORT"] = config.server.master_port
    os.environ["PYTHONUNBUFFERED"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group(config.server.backend, rank=rank, world_size=world_size)
    

def cleanup_distributed():
    """Destroy process group for DDP cleanup."""
    dist.destroy_process_group()
    

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None):
    """
    Loads a model checkpoint and restores model, optimizer, and scheduler states.

    Args:
        checkpoint_path (str): Path to the saved checkpoint.
        model (torch.nn.Module): Model to load weights into.
        optimizer (torch.optim.Optimizer, optional): Optimizer to restore state.
        scheduler (torch.optim.lr_scheduler, optional): Scheduler to restore state.
        scaler (torch.cuda.amp.GradScaler, optional): AMP scaler to restore state.

    Returns:
        int: Loaded epoch number.
    """
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    new_state_dict = OrderedDict()
    for k, v in checkpoint["model_state_dict"].items():
        new_state_dict["module."+k] = v
    model.load_state_dict(new_state_dict)

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
    if scaler and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    print(f"[Checkpoint] Loaded successfully from '{checkpoint_path}' (epoch {checkpoint['epoch']})")

    return checkpoint["epoch"]


def get_dataloaders(problem, config, rank, world_size):
    """Prepare train/validation dataset and DataLoader with DDP support."""
    dataset_root = config.dataset.root

    train_transform = A.Compose([
        A.Resize(height=config.dataset.image_size, width=config.dataset.image_size),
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
        print("dataset: IP102")
        train_dataset = IP102(root=dataset_root, transform=train_transform, split="train")
        val_dataset = IP102(root=dataset_root, transform=valid_test_transform, split="val")
        
    elif config.dataset.name == "hive":
        print("dataset: HIVE")
        train_dataset = HIVE(root=dataset_root, transform=train_transform, split="train", problem=problem)
        val_dataset = HIVE(root=dataset_root, transform=valid_test_transform, split="val", problem=problem)
        
    elif config.dataset.name == "mosquito":
        print("dataset: mosquito")
        train_dataset = Mosquito(root=dataset_root+"/train", transform=train_transform)
        val_dataset = Mosquito(root=dataset_root+"/valid", transform=valid_test_transform)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    batch_size = config.training.batch_size // world_size  # Adjust batch size for DDP

    return {
        "train": DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler,
                            num_workers=config.dataset.num_workers, 
                            pin_memory=True, shuffle=(train_sampler is None),
                            persistent_workers=False,
                            ),
        "val": DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler,
                          num_workers=config.dataset.num_workers,
                          persistent_workers=False, 
                          pin_memory=True, shuffle=False),
    }


def train_one_epoch(config, model, dataloader, criterion, optimizer, scaler, device, num_classes, rank, epoch):
    model.train()
    
    running_loss, total_size = 0.0, 0
    f1_metric = MulticlassF1Score(num_classes=num_classes, average='weighted', sync_on_compute=False).to(device)
    top1_metric = MulticlassAccuracy(num_classes=num_classes, top_k=1, sync_on_compute=False).to(device)
    top5_metric = MulticlassAccuracy(num_classes=num_classes, top_k=5, sync_on_compute=False).to(device)
    
    pbar = tqdm(dataloader, desc="Training", unit="batch", ncols=150, disable=(rank != 0))

    for batch_idx, data in enumerate(pbar):
        images = data["images"].to(device)
        labels = data["labels"].to(device)
        
        optimizer.zero_grad()

        if config.training.fp16:
            with autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
                scaler.scale(loss).backward()     # gradient scaling
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_size += labels.size(0)
        running_loss += loss.item() * labels.size(0)
        
        f1_metric.update(outputs, labels)
        top1_metric.update(outputs, labels)
        top5_metric.update(outputs, labels)
        
        acc1 = top1_metric.compute().item()
        acc5 = top5_metric.compute().item()
        f1 = f1_metric.compute().item()
        
        pbar.set_postfix(
            epoch=epoch,
            batch=batch_idx,
            loss=f"{running_loss / total_size:.4f}",
            acc1=f"{acc1*100:.2f}%",
            acc5=f"{acc5*100:.2f}%",
            f1=f"{f1*100:.2f}%",
        )

    return {
        "Loss": running_loss / total_size,
        "Acc@1": top1_metric.compute().item(),
        "Acc@5": top5_metric.compute().item(),
        "F1": f1_metric.compute().item(),
    }, total_size


@torch.no_grad()
def validate_one_epoch(config, model, dataloader, criterion, scaler, device, num_classes, rank, epoch):
    model.eval()
    
    running_loss, total_size = 0.0, 0
    
    f1_metric = MulticlassF1Score(num_classes=num_classes, average='weighted', sync_on_compute=False).to(device)
    top1_metric = MulticlassAccuracy(num_classes=num_classes, top_k=1, sync_on_compute=False).to(device)
    top5_metric = MulticlassAccuracy(num_classes=num_classes, top_k=5, sync_on_compute=False).to(device)

    pbar = tqdm(dataloader, desc="Validation", unit="batch", ncols=150, disable=(rank != 0))

    with torch.no_grad():
        for batch_idx, data in enumerate(pbar):
            images = data["images"].to(device)
            labels = data["labels"].to(device)

            if config.training.fp16 and scaler:
                with autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_size += labels.size(0)
            running_loss += loss.item() * labels.size(0)
            
            f1_metric.update(outputs, labels)
            top1_metric.update(outputs, labels)
            top5_metric.update(outputs, labels)
            
            acc1 = top1_metric.compute().item()
            acc5 = top5_metric.compute().item()
            f1 = f1_metric.compute().item()
            
            pbar.set_postfix(
                epoch=epoch,
                batch=batch_idx,
                loss=f"{running_loss / total_size:.4f}",
                acc1=f"{acc1*100:.2f}%",
                acc5=f"{acc5*100:.2f}%",
                f1=f"{f1*100:.2f}%",
            )
    
    return {
        "Loss": running_loss / total_size,
        "Acc@1": top1_metric.compute().item(),
        "Acc@5": top5_metric.compute().item(),
        "F1": f1_metric.compute().item(),
    }


def save_checkpoint(epoch, model, optimizer, scheduler, scaler, metrics, config, mode:str = "best"):
    """Save model checkpoint with additional metadata."""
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
    
    save_path = os.path.join(checkpoint_dir, f"{config.checkpoint.filename}_{mode}.pth")
    torch.save(checkpoint, save_path)
    print(f"Model checkpoint saved at {save_path}")


def train_model(rank, world_size, config, problem, resume):
    """Main training loop with DDP support."""
    setup_distributed_training(rank, world_size, config) if world_size > 1 else None
        
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    
    num_classes = utils.task(problem)
    model = load_pretrained_model(config, num_classes).to(device)
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    criterion = nn.CrossEntropyLoss().to(device)
    
    dataloaders = get_dataloaders(problem, config, rank, world_size)
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config.optimizer.lr, 
        betas=(config.optimizer.beta1, config.optimizer.beta2), 
        weight_decay=config.optimizer.weight_decay,
    )
    
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, 
        start_factor=config.scheduler.start_factor, 
        end_factor=config.scheduler.end_factor, 
        total_iters=config.training.epochs,
    )

    scaler = GradScaler() if config.training.fp16 else None
    
    
    # FIXME: !!
    start_epoch = 0
    if resume != "":
        start_epoch = load_checkpoint(resume, model, optimizer, scheduler, scaler)
        
    print("start_epoch", start_epoch)

    best_loss = float("inf")
    best_f1 = 0.0
    best_acc = 0.0

    if rank == 0:
        log_dir = os.path.join(
            config.logging.log_dir, 
            config.model.name,
            config.dataset.name, 
            problem, 
            f"seed_{config.training.random_seed}"
        )
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        
        
    if config.dataset.name == "ip102":
        num_classes = 102
    elif config.dataset.name == "mosquito":
        num_classes = 6

    global_step = 0
    for epoch in range(start_epoch, config.training.epochs):
        if world_size > 1:
            dataloaders["train"].sampler.set_epoch(epoch)
            dataloaders["val"].sampler.set_epoch(epoch)
            
        if rank == 0:
            print(f"\n[GPU {rank}] Epoch {epoch+1}/{config.training.epochs}")

        train_metrics, batch_step  = train_one_epoch(config, model, dataloaders["train"], criterion, optimizer, scaler, device, num_classes, rank, epoch)
        val_metrics = validate_one_epoch(config, model, dataloaders["val"], criterion, scaler, device, num_classes, rank, epoch)

        if config.scheduler.name in ["cosine", "step", "linear"]:
            scheduler.step()  # PyTorch
        elif config.scheduler.name == "warmup":
            global_step += batch_step
            scheduler.step_update(global_step)  # timm.scheduler.CosineLRScheduler

        if rank == 0:
            for k, v in train_metrics.items():
                writer.add_scalar(f"Train/{k}", v, epoch)
                
            for k, v in val_metrics.items():
                writer.add_scalar(f"Val/{k}", v, epoch)
                
            writer.add_scalar("Train/lr", optimizer.param_groups[0]['lr'], epoch)

            if best_f1 < val_metrics["F1"] and best_acc < val_metrics["Acc@1"]:
                best_f1 = val_metrics["F1"]
                best_acc = val_metrics["Acc@1"]
                save_checkpoint(epoch, model, optimizer, scheduler, scaler, val_metrics, config, "best")
            
            save_checkpoint(epoch, model, optimizer, scheduler, scaler, val_metrics, config, "latest")
            
            print(
                f"[Epoch {epoch+1:03}/{config.training.epochs}] "
                f"Train: Loss={train_metrics['Loss']:.4f} | Acc1={train_metrics['Acc@1']*100:.2f}% | Acc@5={train_metrics['Acc@5']*100:.2f}%"
                f"Val: Loss={val_metrics['Loss']:.4f} | Acc@1={val_metrics['Acc@1']*100:.2f}% | Acc@5={val_metrics['Acc@5']*100:.2f}% | F1={val_metrics['F1']*100:.4f}"
            )

    if rank == 0:
        writer.close()

    cleanup_distributed() if world_size > 1 else None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="vit_base_patch16_224", 
                   help="resnet50 / tf_efficientnetv2_m / convnext_base / vit_base_patch16_224 / deit_base_patch16_224 / coatnet_0_rw_224")
    p.add_argument("--dataset_name", default="hive", help="Dataset name (hive/ip102/mosquito)")
    p.add_argument("--problem", default="Species", help="Order / Genus / Family / Species")
    p.add_argument("--resume", default="", type=str, help="Resume training from checkpoint")
    
    args = p.parse_args()

    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_{args.dataset_name}.yaml")
    config.problem = args.problem
    print("config", config)
    
    utils.set_randomness(config.training.random_seed)

    device_list = config.training.device.split(",")
    world_size = len(device_list)

    if world_size > 1:
        mp.spawn(train_model, args=(world_size, config, args.problem, args.resume), nprocs=world_size, join=True)
    else:
        train_model(0, 1, config, args.problem, args.resume)