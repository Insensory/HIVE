import timm
import torch
from torch import nn


def load_pretrained_model(config, num_classes: int) -> nn.Module:
    model_name = config.model.name
    pretrained = config.model.pretrained
    print(f"model: {model_name}, pretrained: {pretrained}")
    
    if config.dataset.name == "ip102":
        num_classes = 102
            
    elif config.dataset.name == "mosquito":
        num_classes = 6        
            
    if model_name in ["vit_base_patch16_224", "deit_base_patch16_224"]:
        model = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=num_classes,
            drop_rate=0.2,
            attn_drop_rate=0.2,
        )
    else:
        model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    
    print(model)
    return model


class HierarchicalClassifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()
        self.backbone = load_pretrained_model(model_name, pretrained=True)
        self.backbone.reset_classifier(0)

        self.order_head = nn.Linear(self.backbone.num_features, num_classes['Order'])
        self.family_head = nn.Linear(self.backbone.num_features, num_classes['Family'])
        self.genus_head = nn.Linear(self.backbone.num_features, num_classes['Genus'])
        self.species_head = nn.Linear(self.backbone.num_features, num_classes['Species'])

    def forward(self, x):
        feats = self.backbone(x)
        
        order_pred = self.order_head(feats)
        family_pred = self.family_head(feats)
        genus_pred = self.genus_head(feats)
        species_pred = self.species_head(feats)

        return {
            "Order": order_pred,
            "Family": family_pred,
            "Genus": genus_pred,
            "Species": species_pred
        }

    def extract_embedding(self, x, normalize=True):
        model = self.backbone
        emb = x

        # CoAtNet
        for name, blk in model.named_children():
            emb = blk(emb)

            if name == "norm":
                break
        emb = model.head.global_pool(emb)
        if normalize:
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        return emb


class HierarchicalLoss(nn.Module):
    def __init__(self):
        super(HierarchicalLoss, self).__init__()
        self.loss_fns = {
            "Order": nn.CrossEntropyLoss(),
            "Family": nn.CrossEntropyLoss(),
            "Genus": nn.CrossEntropyLoss(),
            "Species": nn.CrossEntropyLoss(),
        }
    
    def forward(self, preds, targets):
        total_loss = 0
        for level in ["Order", "Family", "Genus", "Species"]:
            pred = preds[level]
            target = targets[level]
            
            if target is not None:
                loss = self.loss_fns[level](pred, target)
                total_loss += loss
            
        return total_loss
