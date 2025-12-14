# PointGroup for Point Cloud Instance Segmentation

This repository implements PointGroup, a point-based instance segmentation method for indoor scene understanding, specifically designed for household shelter inspection tasks.

## Features

- **Point-based architecture**: Maintains original point cloud structure without voxelization
- **Fast training**: Simpler than complex attention-based methods
- **Good accuracy**: State-of-the-art performance on ScanNet dataset
- **Easy to use**: Complete training and inference pipeline

## Architecture

PointGroup consists of:
1. **PointNet++ backbone**: Hierarchical feature extraction
2. **Semantic segmentation head**: Point-wise classification
3. **Instance segmentation head**: Center and offset prediction
4. **DBSCAN clustering**: Groups points into instances
5. **Post-processing**: Confidence scoring and filtering

## Installation

### For NVIDIA CUDA Users

1. Clone the repository:
```bash
git clone <repository-url>
cd pc-testing
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### For AMD ROCm Users

1. Install ROCm (see [ROCm Setup Guide](docs/ROCM_SETUP.md)):
```bash
# Install ROCm 5.4.2 or later
sudo amdgpu-install --usecase=rocm --no-dkms
```

2. Install PyTorch with ROCm support:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.4.2
```

3. Install other dependencies:
```bash
pip install -r requirements.txt
```

### Dataset Setup

Download ScanNet dataset (optional for training):
```bash
# Download from http://www.scan-net.org/
# Extract to ./data/scannet/
```

## Usage

### Training

```bash
# Basic training (auto-detects CUDA/ROCm)
python scripts/train.py --data_root ./data/scannet

# Custom configuration
python scripts/train.py \
    --data_root ./data/scannet \
    --batch_size 16 \
    --num_epochs 200 \
    --learning_rate 0.001 \
    --num_classes 20

# ROCm-specific training
python scripts/train.py \
    --device rocm \
    --batch_size 4 \
    --data_root ./data/scannet

# CUDA-specific training
python scripts/train.py \
    --device cuda \
    --data_root ./data/scannet
```

### Inference

```bash
# Basic inference (auto-detects CUDA/ROCm)
python scripts/inference.py \
    --checkpoint ./checkpoints/best_model.pth \
    --input_file ./test_data/room.ply \
    --output_dir ./outputs

# With visualization
python scripts/inference.py \
    --checkpoint ./checkpoints/best_model.pth \
    --input_file ./test_data/room.ply \
    --output_dir ./outputs \
    --visualize \
    --save_visualization

# ROCm-specific inference
python scripts/inference.py \
    --device rocm \
    --checkpoint ./checkpoints/best_model.pth \
    --input_file ./test_data/room.ply \
    --output_dir ./outputs
```

## Project Structure

```
pc-testing/
├── models/
│   ├── pointnet2_utils.py      # PointNet++ operations
│   └── pointgroup.py           # Main PointGroup model
├── data/
│   └── scannet_dataset.py      # ScanNet data loader
├── utils/
│   ├── postprocessing.py       # Clustering and post-processing
│   └── trainer.py              # Training utilities
├── scripts/
│   ├── train.py                # Training script
│   └── inference.py            # Inference script
├── configs/
├── checkpoints/
├── logs/
└── requirements.txt
```

## Configuration

Key parameters for training:

- `input_channels`: 6 (XYZ + RGB)
- `num_classes`: 20 (ScanNet classes)
- `num_points`: 8192 (points per scene)
- `batch_size`: 8 (adjust based on GPU memory)
- `learning_rate`: 0.001
- `cluster_radius`: 0.05 (for DBSCAN)
- `min_cluster_size`: 10

## Dataset

The implementation uses ScanNet dataset with 20 semantic classes:
- wall, floor, cabinet, bed, chair, sofa, table, door
- window, bookshelf, picture, counter, blinds, desk, shelves
- curtain, dresser, pillow, mirror, garbage bin

For shelter inspection, you can adapt the dataset to include:
- Structural elements (walls, floors, ceilings)
- Furniture and fixtures
- Damage indicators (cracks, water damage)
- Safety hazards

## Performance

Expected performance on ScanNet:
- Semantic mIoU: ~65-70%
- Instance mAP: ~45-50%
- Training time: ~24-48 hours on single GPU
- Inference time: ~100-200ms per scene

## Customization

### Adding New Classes

1. Update `num_classes` in configuration
2. Modify class labels in dataset loader
3. Retrain the model

### Different Point Cloud Formats

The inference script supports:
- PLY files (.ply)
- PCD files (.pcd) 
- XYZ files (.xyz)

### Post-processing Parameters

Adjust clustering parameters for different environments:
- `cluster_radius`: Larger for outdoor scenes
- `min_cluster_size`: Smaller for detailed objects
- `confidence_threshold`: Higher for precision

## Troubleshooting

### Common Issues

1. **CUDA/ROCm out of memory**: Reduce batch_size or num_points
2. **Poor convergence**: Adjust learning rate or loss weights
3. **Too many/few instances**: Tune clustering parameters
4. **ROCm not detected**: Check ROCm installation and drivers

### ROCm-Specific Issues

1. **ROCm installation fails**: Follow [ROCm Setup Guide](docs/ROCM_SETUP.md)
2. **Performance slower than expected**: 
   - Use smaller batch sizes (2-4)
   - Reduce num_points to 4096
   - Check GPU temperature with `rocm-smi`
3. **Import errors**: Reinstall PyTorch with ROCm support

### Performance Tips

1. Use mixed precision training for faster training
2. Implement data augmentation for better generalization
3. Use learning rate scheduling for stable training
4. For ROCm: Use batch_size 4-8, num_points 4096-8192

## License

This project is for research and educational purposes. Please cite the original PointGroup paper if used in academic work.

## Citation

```
@article{jiang2020pointgroup,
  title={PointGroup: Dual-Set Point Grouping for 3D Instance Segmentation},
  author={Jiang, Lue and Zhao, Hengshuang and Shi, Shaoshuai and Liu, Jiaya and Jia, Jiaya},
  journal={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2020}
}
```