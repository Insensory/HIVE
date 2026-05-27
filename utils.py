import json
import torch
import random
import numpy as np


def set_randomness(random_seed: int = 42):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed) # if use multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)
    
    
def task(problem: str = 'Species', label_path: str = "dataset/hive/labels.json"):
    assert problem in ['Order', 'Family', 'Genus', 'Species', 'All']
    
    with open(label_path, "r", encoding="utf-8") as f:
        label_dict = json.load(f)
    
    if problem == 'All':
        return {
            'Order': len(label_dict['Order']), 
            'Family': len(label_dict['Family']), 
            'Genus': len(label_dict['Genus']), 
            'Species': len(label_dict['Species'])
        }
    
    print(f"Task: {problem}, num_classes: {len(label_dict[problem])}")
    
    return len(label_dict[problem])