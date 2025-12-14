#!/usr/bin/env python3

import argparse
import os
import sys
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.trainer import PointGroupTrainer, get_default_config
from data.scannet_dataset import get_dataloader


def parse_args():
    parser = argparse.ArgumentParser(description='Train PointGroup model')
    
    # Data arguments
    parser.add_argument('--data_root', type=str, default='./data/scannet',
                        help='Root directory of ScanNet dataset')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--num_points', type=int, default=8192,
                        help='Number of points per scene')
    
    # Model arguments
    parser.add_argument('--num_classes', type=int, default=20,
                        help='Number of semantic classes')
    parser.add_argument('--input_channels', type=int, default=6,
                        help='Number of input channels (XYZ + RGB)')
    parser.add_argument('--feature_channels', type=int, default=256,
                        help='Number of feature channels')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--lr_step_size', type=int, default=30,
                        help='Learning rate step size')
    parser.add_argument('--lr_gamma', type=float, default=0.7,
                        help='Learning rate decay factor')
    
    # Loss weights
    parser.add_argument('--semantic_weight', type=float, default=1.0,
                        help='Weight for semantic loss')
    parser.add_argument('--center_weight', type=float, default=1.0,
                        help='Weight for center loss')
    parser.add_argument('--offset_weight', type=float, default=1.0,
                        help='Weight for offset loss')
    
    # Post-processing
    parser.add_argument('--cluster_radius', type=float, default=0.05,
                        help='Clustering radius for DBSCAN')
    parser.add_argument('--min_cluster_size', type=int, default=10,
                        help='Minimum cluster size')
    parser.add_argument('--confidence_threshold', type=float, default=0.1,
                        help='Confidence threshold for instance prediction')
    
    # Paths
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory to save logs')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Save checkpoint every N epochs')
    
    # Resume training
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, rocm, cuda)')
    
    return parser.parse_args()


def setup_device(device_arg):
    """Setup device for ROCm or CUDA"""
    if device_arg == 'auto':
        # Check for ROCm first, then CUDA, then CPU
        if torch.version.hip:
            device = torch.device('hip')
            print(f"Using ROCm device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'Unknown'}")
        elif torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("Using CPU device")
    elif device_arg == 'rocm':
        if torch.version.hip:
            device = torch.device('hip')
            print(f"Using ROCm device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'Unknown'}")
        else:
            print("ROCm not available, falling back to CPU")
            device = torch.device('cpu')
    elif device_arg == 'cuda':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            print("CUDA not available, falling back to CPU")
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')
        print("Using CPU device")
    
    return device


def main():
    args = parse_args()
    
    # Set device with ROCm support
    device = setup_device(args.device)
    
    # Print device info
    if device.type in ['cuda', 'hip']:
        print(f"Device count: {torch.cuda.device_count()}")
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name()}")
        print(f"Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create config
    config = get_default_config()
    
    # Update config with args
    config.update({
        'data_root': args.data_root,
        'batch_size': args.batch_size,
        'num_points': args.num_points,
        'num_classes': args.num_classes,
        'input_channels': args.input_channels,
        'feature_channels': args.feature_channels,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'lr_step_size': args.lr_step_size,
        'lr_gamma': args.lr_gamma,
        'semantic_weight': args.semantic_weight,
        'center_weight': args.center_weight,
        'offset_weight': args.offset_weight,
        'cluster_radius': args.cluster_radius,
        'min_cluster_size': args.min_cluster_size,
        'confidence_threshold': args.confidence_threshold,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'save_interval': args.save_interval,
    })
    
    # Adjust batch size for ROCm if needed
    if device.type == 'hip' and args.batch_size > 4:
        print("Warning: Reducing batch size for ROCm compatibility")
        config['batch_size'] = min(args.batch_size, 4)
    
    # Create directories
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Create data loaders
    print("Creating data loaders...")
    try:
        train_loader = get_dataloader(
            root_dir=config['data_root'],
            batch_size=config['batch_size'],
            split='train'
        )
        
        val_loader = get_dataloader(
            root_dir=config['data_root'],
            batch_size=config['batch_size'],
            split='val'
        )
        
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        print("Make sure ScanNet dataset is properly set up.")
        return
    
    # Create trainer
    print("Creating trainer...")
    trainer = PointGroupTrainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        try:
            trainer.load_checkpoint(args.resume)
            print(f"Resumed from checkpoint: {args.resume}")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return
    
    # Print training info
    print(f"Training configuration:")
    print(f"  Device: {device}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Number of epochs: {config['num_epochs']}")
    print(f"  Number of classes: {config['num_classes']}")
    print(f"  Number of points: {config['num_points']}")
    print(f"  Checkpoint directory: {config['checkpoint_dir']}")
    print(f"  Log directory: {config['log_dir']}")
    
    # Start training
    print("Starting training...")
    try:
        trainer.train(train_loader, val_loader, config['num_epochs'])
        print("Training completed successfully!")
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    except Exception as e:
        print(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()