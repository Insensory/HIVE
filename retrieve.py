import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import albumentations as A
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import OrderedDict
from albumentations.pytorch import ToTensorV2

import utils
from models.pretrained import load_pretrained_model
from dataset.insect_dataset import HIVE
from configs.parser import load_yaml_as_dotdict


class CoAtNetEmbedder(nn.Module):
    def __init__(self, base_model: nn.Module, return_normalized: bool = False):
        super().__init__()
        self.base = base_model
        self.return_normalized = return_normalized

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = x
        for name, blk in self.base.named_children():
            emb = blk(emb)  # [B,C,H,W] or [B,C]
            if name == "norm":
                break
            
        emb = self.base.head.global_pool(emb)
            
        if self.return_normalized:
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        print("emb", emb.shape)
        return emb


def get_class_names(dataset, num_classes: int):
    if hasattr(dataset, "idx_to_class") and isinstance(dataset.idx_to_class, dict):
        return [str(dataset.idx_to_class.get(i, i)) for i in range(num_classes)]
    if hasattr(dataset, "classes") and isinstance(dataset.classes, (list, tuple)):
        if len(dataset.classes) == num_classes:
            return [str(c) for c in dataset.classes]
    return [str(i) for i in range(num_classes)]


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(
        checkpoint_path,
        map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        weights_only=False,
    )
    new_state = OrderedDict()
    for k, v in ckpt["model_state_dict"].items():
        new_state[k.replace("module.", "")] = v
    model.load_state_dict(new_state)

    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def build_embedding_index(embedder, dataloader, device, with_paths=True):
    embedder.eval()
    all_embs, all_labels, all_indices = [], [], []
    all_paths = [] if with_paths else None
    idx_offset = 0

    for batch in tqdm(dataloader, desc="Extracting embeddings", ncols=150):
        images = batch["images"].to(device)
        labels = batch["labels"].long()
        paths = batch.get("image_path") if with_paths else None

        with torch.no_grad():
            embs = embedder(images)  # (B, D) normalized
        all_embs.append(embs.cpu().float())
        all_labels.append(labels)
        bsz = labels.shape[0]
        all_indices.append(torch.arange(idx_offset, idx_offset + bsz))
        idx_offset += bsz

        if with_paths and paths is not None:
            all_paths.extend(paths)

    embeddings = torch.cat(all_embs, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    indices = torch.cat(all_indices, dim=0).numpy()
    return embeddings, labels, (all_paths if with_paths else None), indices


def save_index_npz(save_path, embeddings, labels, indices, paths=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if paths is not None:
        np.savez_compressed(
            save_path,
            embeddings=embeddings.astype(np.float32),
            labels=labels.astype(np.int64),
            indices=indices.astype(np.int64),
            paths=np.array(paths, dtype=object),
        )
    else:
        np.savez_compressed(
            save_path,
            embeddings=embeddings.astype(np.float32),
            labels=labels.astype(np.int64),
            indices=indices.astype(np.int64),
        )
    print(f"[Saved] {save_path} (N={embeddings.shape[0]}, D={embeddings.shape[1]})")


def cosine_retrieve(query_embs, corpus_embs, topk=10, exclude_self=False):
    """
    query_embs: (Q, D)  # L2 normalized
    corpus_embs: (N, D) # L2 normalized
    return: scores (Q, K), indices (Q, K)
    """
    sims = np.matmul(query_embs.astype(np.float32), corpus_embs.T.astype(np.float32))  # (Q,N)
    if exclude_self and query_embs.shape[0] == corpus_embs.shape[0] and np.allclose(query_embs, corpus_embs):
        n = sims.shape[0]
        sims[np.arange(n), np.arange(n)] = -np.inf
    k = min(topk, sims.shape[1])
    idxs = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    part = np.take_along_axis(sims, idxs, axis=1)
    order = np.argsort(-part, axis=1)
    top_indices = np.take_along_axis(idxs, order, axis=1)
    top_scores = np.take_along_axis(part, order, axis=1)
    return top_scores, top_indices


def cosine_retrieve_batched(query_embs, corpus_embs, topk=10, chunk=50000):
    Q, D = query_embs.shape
    N = corpus_embs.shape[0]
    all_top_scores = np.full((Q, topk), -np.inf, dtype=np.float32)
    all_top_indices = np.full((Q, topk), -1, dtype=np.int64)

    base = 0
    while base < N:
        end = min(base + chunk, N)
        sims = np.matmul(query_embs.astype(np.float32), corpus_embs[base:end].T.astype(np.float32))  # (Q, chunk)
        k_local = min(topk, sims.shape[1])
        idxs = np.argpartition(-sims, kth=k_local - 1, axis=1)[:, :k_local]
        part = np.take_along_axis(sims, idxs, axis=1)

        cand_scores = np.concatenate([all_top_scores, part], axis=1)
        cand_indices = np.concatenate([all_top_indices, idxs + base], axis=1)
        order = np.argsort(-cand_scores, axis=1)[:, :topk]
        all_top_scores = np.take_along_axis(cand_scores, order, axis=1)
        all_top_indices = np.take_along_axis(cand_indices, order, axis=1)
        base = end

    return all_top_scores, all_top_indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="coatnet")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained classification model checkpoint")
    parser.add_argument("--problem", default="Species", help="Taxonomic level for evaluation: Order / Family / Genus / Species")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--build_index", action="store_true", help="Build and save embedding index from the test set")
    parser.add_argument("--index_out", default="runs/index/test_embed.npz", help="Path to save NPZ index file")
    parser.add_argument("--query_path", default="", help="Image path")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--batched", action="store_true", help="Enable batched retrieval for large-scale search (corpus chunking)")
    parser.add_argument("--chunk", type=int, default=50000, help="Chunk size for batched retrieval")

    args = parser.parse_args()

    num_classes = utils.task(args.problem)

    config = load_yaml_as_dotdict(f"configs/{args.model_name}/{args.model_name}_hive.yaml")
    utils.set_randomness(config.training.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_transform = A.Compose([
        A.Resize(height=config.dataset.image_size, width=config.dataset.image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    test_dataset = HIVE(root=config.dataset.root, transform=test_transform, split="test", problem=args.problem)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = load_pretrained_model(config, num_classes).to(device)
    _ = load_checkpoint(args.checkpoint, model)

    embedder = CoAtNetEmbedder(model, return_normalized=True).to(device)

    if args.build_index:
        embs, labels, paths, indices = build_embedding_index(embedder, test_loader, device, with_paths=True)
        save_index_npz(args.index_out, embs, labels, indices, paths=paths)

    img = cv2.imread(args.query_path)
    assert img is not None, f"Fail to read image: {args.query_path}"
    img = img[:, :, ::-1]  # BGR->RGB
    q = test_transform(image=img)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        q_emb = embedder(q).cpu().numpy()  # (1, D)

    assert os.path.isfile(args.index_out), f"Index npz not found: {args.index_out}"
    data = np.load(args.index_out, allow_pickle=True)
    corpus_embs = data["embeddings"]        # (N, D), normalized
    corpus_labels = data["labels"]          # (N,)
    corpus_paths = data["paths"] if "paths" in data else None
    
    if args.batched:
        scores, idxs = cosine_retrieve_batched(q_emb, corpus_embs, topk=args.topk, chunk=args.chunk)
    else:
        scores, idxs = cosine_retrieve(q_emb, corpus_embs, topk=args.topk, exclude_self=False)

    print(f"\n[Top-{args.topk} similar images]")
    for rank, (sc, idx) in enumerate(zip(scores[0], idxs[0]), start=1):
        label_info = f" label={int(corpus_labels[idx])}"
        path_info = f" path={corpus_paths[idx]}" if corpus_paths is not None else ""
        print(f"{rank:2d}. score={sc:.4f}{label_info}{path_info}")
