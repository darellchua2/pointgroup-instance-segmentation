# ROCm Installation Guide for PointGroup

This guide explains how to set up PointGroup with AMD ROCm for GPU acceleration.

## Prerequisites

- AMD GPU with ROCm support (RX 6000/7000 series, Instinct series)
- Linux operating system (Ubuntu 20.04/22.04 recommended)
- ROCm 5.4.2 or later

## Installation Steps

### 1. Install ROCm

```bash
# Add AMD repository
wget https://repo.radeon.com/amdgpu-install/6.0.2/ubuntu/jammy/amdgpu-install_6.0.60200-1_all.deb
sudo apt-get install ./amdgpu-install_6.0.60200-1_all.deb

# Install ROCm
sudo amdgpu-install --usecase=rocm --no-dkms

# Add user to render and video groups
sudo usermod -a -G render,video $LOGNAME

# Reboot to apply changes
sudo reboot
```

### 2. Verify ROCm Installation

```bash
# Check ROCm installation
rocminfo
rocm-smi

# Should show your AMD GPU information
```

### 3. Install PyTorch with ROCm Support

```bash
# Create virtual environment
python3 -m venv pointgroup_env
source pointgroup_env/bin/activate

# Install PyTorch with ROCm support
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.4.2

# Or install specific versions from requirements.txt
pip install -r requirements.txt
```

### 4. Install Additional Dependencies

```bash
# Install Open3D with ROCm support
pip install open3d

# Install other dependencies
pip install numpy scikit-learn matplotlib tqdm h5py plyfile tensorboard
```

## Usage

### Training with ROCm

```bash
# Automatic device detection (will use ROCm if available)
python scripts/train.py --data_root ./data/scannet

# Explicitly use ROCm
python scripts/train.py --device rocm --data_root ./data/scannet

# Reduce batch size for ROCm compatibility
python scripts/train.py --device rocm --batch_size 4 --data_root ./data/scannet
```

### Inference with ROCm

```bash
# Automatic device detection
python scripts/inference.py --checkpoint ./checkpoints/best_model.pth --input_file room.ply

# Explicitly use ROCm
python scripts/inference.py --device rocm --checkpoint ./checkpoints/best_model.pth --input_file room.ply
```

## ROCm-Specific Optimizations

### 1. Memory Management

ROCm may have different memory characteristics than CUDA. Consider these optimizations:

```bash
# Use smaller batch sizes
--batch_size 4  # instead of 8

# Reduce number of points
--num_points 4096  # instead of 8192

# Use mixed precision (if supported)
--mixed_precision
```

### 2. Performance Tuning

```python
# In your training script, you can add ROCm-specific settings
if torch.version.hip:
    # ROCm-specific optimizations
    torch.backends.cudnn.benchmark = True  # May still apply to ROCm
    # Adjust for ROCm memory patterns
```

### 3. Environment Variables

```bash
# Set ROCm environment variables
export HSA_OVERRIDE_GFX_VERSION=10.3.0  # For specific GPU architectures
export ROC_ENABLE_PRE_VEGA=1  # For older GPUs
export HIP_VISIBLE_DEVICES=0  # Use specific GPU
```

## Troubleshooting

### Common Issues

1. **ROCm not detected**:
   ```bash
   # Check if ROCm is properly installed
   python -c "import torch; print(torch.version.hip)"
   # Should print ROCm version, not None
   ```

2. **Out of memory errors**:
   - Reduce batch size: `--batch_size 2` or `--batch_size 4`
   - Reduce points: `--num_points 4096`
   - Use gradient accumulation

3. **Performance issues**:
   - Ensure proper ROCm drivers
   - Check GPU temperature with `rocm-smi`
   - Use appropriate batch sizes

4. **Import errors**:
   ```bash
   # Reinstall PyTorch with ROCm
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.4.2
   ```

### Verification

```bash
# Test PyTorch ROCm installation
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'ROCm available: {torch.version.hip is not None}')
if torch.version.hip:
    print(f'ROCm version: {torch.version.hip}')
    print(f'GPU available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU count: {torch.cuda.device_count()}')
        print(f'GPU name: {torch.cuda.get_device_name(0)}')
"
```

## Performance Comparison

Expected performance with ROCm:

| GPU | Training Speed | Inference Speed | Memory Usage |
|-----|---------------|----------------|-------------|
| RX 6800 XT | ~80% of CUDA | ~85% of CUDA | Similar |
| RX 7900 XTX | ~90% of CUDA | ~95% of CUDA | Similar |
| Instinct MI100 | ~95% of CUDA | ~98% of CUDA | Lower |

## Supported AMD GPUs

- **Consumer**: RX 6000 series, RX 7000 series
- **Professional**: Radeon Pro series
- **Datacenter**: Instinct MI series

## Notes

- ROCm support is continuously improving
- Some features may not be fully optimized compared to CUDA
- Performance may vary by GPU architecture
- Always check AMD ROCm documentation for latest updates