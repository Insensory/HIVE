import numpy as np
import torch
from typing import List, Optional
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, roc_auc_score


def accuracy(output, target, topk=(1,)):
    """
    Computes the accuracy over the k top predictions for the specified values of k.

    Args:
        output (torch.Tensor): Model predictions (logits).
        target (torch.Tensor): Ground truth labels.
        topk (tuple): Tuple of k values for top-k accuracy computation.

    Returns:
        List of top-k accuracy values.
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)  # Get top-k predictions
        pred = pred.t()  # Transpose
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        return [correct[:k].reshape(-1).float().sum(0, keepdim=True).mul_(100.0 / batch_size) for k in topk]


class Metrics:
    def __init__(self, average: List[str] = ["macro", "micro", "weighted"], labels: Optional[List[int]] = None):
        self.average = average
        self.labels = labels
        self.reset()

    def reset(self):
        self.total = 0
        self.loss_sum = 0.0
        self.correct1_sum = 0.0
        self.correct5_sum = 0.0
        self._all_true = []
        self._all_pred = []

    @staticmethod
    @torch.inference_mode()
    def accuracy(y_true_t: torch.Tensor, logits_t: torch.Tensor, topk=(1, 5)):
        """
        y_true_t: (N,) int64 class indices
        logits_t: (N, C) float tensor
        """
        if not isinstance(y_true_t, torch.Tensor):
            y_true_t = torch.as_tensor(y_true_t)
        if not isinstance(logits_t, torch.Tensor):
            logits_t = torch.as_tensor(logits_t)

        logits_t = logits_t.detach()
        y_true_t = y_true_t.detach().to(logits_t.device).long()

        num_classes = logits_t.size(1)
        valid_topk = [k for k in topk if k <= num_classes]
        if not valid_topk:
            return [0.0 for _ in topk]

        maxk = max(valid_topk)
        batch_size = y_true_t.size(0)

        _, pred = logits_t.topk(maxk, dim=1, largest=True, sorted=True)  # (N, maxk)
        pred = pred.t()  # (maxk, N)
        correct = pred.eq(y_true_t.view(1, -1).expand_as(pred))  # (maxk, N)

        out = []
        for k in topk:
            k_eff = min(k, num_classes)
            correct_k = correct[:k_eff].reshape(-1).float().sum(0).item()
            out.append(correct_k * 100.0 / batch_size)
        return out

    def update(self, y_true, logits, loss):
        """
        y_true: (N,) torch.Tensor[int] or np.ndarray[int]
        logits: (N, C) torch.Tensor[float] or np.ndarray[float]
        loss: float
        """
        logits_t = logits.detach() if isinstance(logits, torch.Tensor) else torch.as_tensor(logits)
        y_true_t = y_true.detach() if isinstance(y_true, torch.Tensor) else torch.as_tensor(y_true)

        # Acc@1/5
        acc1, acc5 = self.accuracy(y_true_t, logits_t, topk=(1, 5))
        bs = int(y_true_t.shape[0])
        self.correct1_sum += acc1 * bs
        self.correct5_sum += acc5 * bs

        if isinstance(logits, torch.Tensor):
            y_pred_np = torch.argmax(logits_t, dim=1).cpu().numpy()
        else:
            y_pred_np = np.argmax(logits, axis=1)

        y_true_np = y_true_t.detach().cpu().numpy()

        self._all_true.append(y_true_np)
        self._all_pred.append(y_pred_np)

        self.loss_sum += float(loss) * bs
        self.total += bs

    def compute(self):
        if self.total == 0:
            return {}

        y_true = np.concatenate(self._all_true, axis=0)
        y_pred = np.concatenate(self._all_pred, axis=0)

        scores = {
            "Loss": self.loss_sum / self.total,
            "Acc@1": self.correct1_sum / self.total,
            "Acc@5": self.correct5_sum / self.total,
        }

        for avg in self.average:
            scores[f"Precision ({avg})"] = precision_score(y_true, y_pred, average=avg, labels=self.labels, zero_division=0)
            scores[f"Recall ({avg})"]    = recall_score(y_true, y_pred, average=avg, labels=self.labels, zero_division=0)
            scores[f"F1 ({avg})"]        = f1_score(y_true, y_pred, average=avg, labels=self.labels, zero_division=0)
        return scores

    def finish(self):
        return self.compute()

    def __call__(self, y_true, logits):
        if isinstance(logits, torch.Tensor):
            y_pred_np = torch.argmax(logits.detach(), dim=1).cpu().numpy()
        else:
            y_pred_np = np.argmax(logits, axis=1)

        y_true_np = y_true.detach().cpu().numpy() if isinstance(y_true, torch.Tensor) else np.asarray(y_true)

        out = {}
        for avg in self.average:
            out[f"Precision ({avg})"] = precision_score(y_true_np, y_pred_np, average=avg, labels=self.labels, zero_division=0)
            out[f"Recall ({avg})"]    = recall_score(y_true_np, y_pred_np, average=avg, labels=self.labels, zero_division=0)
            out[f"F1 ({avg})"]        = f1_score(y_true_np, y_pred_np, average=avg, labels=self.labels, zero_division=0)

        acc1, acc5 = self.accuracy(torch.as_tensor(y_true_np), torch.as_tensor(logits), topk=(1, 5))
        out["Acc@1"], out["Acc@5"] = acc1, acc5
        return out

