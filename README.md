# HIVE: Hierarchical Identification in Visual Entomology for Pest Recognition
## Abstract
Pest recognition is essential to precision agriculture, enabling higher crop yields and sustainable pest management. This issue has recently been addressed using deep learning–based approaches, but existing datasets suffer from insufficient species diversity, limited samples, and a lack of detailed taxonomic ranks required for effective training. To address these limitations, we introduce HIVE, a large-scale benchmark dataset comprising 13,434 pest categories and 2,292,900 images annotated across 19 taxonomic levels. HIVE strengthens pest recognition by providing fine-grained morphological cues across diverse species and enables accurate classification across multiple hierarchical taxonomic ranks. Moreover, HIVE achieves superior downstream performance on existing pest datasets, consistently surpassing models pretrained on widely used benchmarks. It also allows retrieval of morphologically similar species from unseen pest images.

## Environment Setup
```
# Create the conda environment
conda env create -f environment.yaml

# Activate the environment
conda activate hive
```

## Dataset Preparation
- **HIVE:** The taxonomic hierarchy and label annotations (datasets/hive/labels.json, datasets/hive/train_val_test.zip) are publicly available. However, the raw image data (≈ 1 TB) is not hosted online due to its large size. Researchers interested in accessing the full image set may contact us directly at `jy_park@insensory.net` or `hwkwon@inu.ac.kr` for download assistance.
- **IP102:** The dataset can be freely downloaded from the official repository: https://github.com/xpwu95/IP102 
- **Mosquito:** The dataset is available through the following GitHub repository: https://github.com/jypark1994/MosquitoDL

## Training
```
python3 train_flat.py --model_name <MODEL_NAME> --dataset_name hive --problem Species
```

## Test
```
python3 test_flat.py --model_name <MODEL_NAME> \
                --dataset_name hive \
                --checkpoint <PATH_TO_CHECKPOINT> \
                --problem Species
```

## CAM
```
python3 cam.py --model_name <MODEL_NAME> \
                --dataset_name <DATASET_NAME> \
                --checkpoint <PATH_TO_CHECKPOINT> \
                --problem <TAXONOMIC_LEVEL> \
                --image_size 224
```

## Retrieval
```
python3 retrieve.py --model_name <MODEL_NAME> \
                    --checkpoint <PATH_TO_CHECKPOINT> \
                    --problem <TAXONOMIC_LEVEL> \ 
                    --build_index \
                    --query_path <IMAGE_PATH> \ 
                    --topk 5 \ 
                    --batched \
                    --chunk 50000
```

## Additional Information
The HIVE dataset is provided exclusively for academic and research use.
Any form of commercial exploitation, redistribution, or modification for non-research purposes is strictly forbidden.
By accessing or using this dataset, you acknowledge and agree to the following terms:
- **Academic Use Only.** The dataset may be used solely for non-commercial, academic research activities.
- **Proper Citation.** Users must cite the corresponding publication(s) when publishing results obtained using the dataset.
- **No Redistribution.** You may not share, distribute, or sublicense the dataset or any modified version of it to third parties.

For inquiries requests, please contact:  jy_park@insensory.net, hwkwon@inu.ac.kr