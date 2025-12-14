#!/usr/bin/env python3

import argparse
import os
import sys
import torch
import numpy as np
import open3d as o3d

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.pointgroup import create_model
from utils.postprocessing import PointGroupPostProcessor
from utils.trainer import get_default_config


def parse_args():
    parser = argparse.ArgumentParser(description='Inference with PointGroup model')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--num_classes', type=int, default=20,
                        help='Number of semantic classes')
    parser.add_argument('--input_channels', type=int, default=6,
                        help='Number of input channels (XYZ + RGB)')
    parser.add_argument('--feature_channels', type=int, default=256,
                        help='Number of feature channels')
    
    # Input data
    parser.add_argument('--input_file', type=str, required=True,
                        help='Input point cloud file (.ply, .pcd, .xyz)')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory for results')
    
    # Post-processing
    parser.add_argument('--cluster_radius', type=float, default=0.05,
                        help='Clustering radius for DBSCAN')
    parser.add_argument('--min_cluster_size', type=int, default=10,
                        help='Minimum cluster size')
    parser.add_argument('--confidence_threshold', type=float, default=0.1,
                        help='Confidence threshold for instance prediction')
    
    # Visualization
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize results')
    parser.add_argument('--save_visualization', action='store_true',
                        help='Save visualization as images')
    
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


def load_point_cloud(file_path):
    """Load point cloud from file"""
    try:
        if file_path.endswith('.ply'):
            pcd = o3d.io.read_point_cloud(file_path)
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors) if len(pcd.colors) > 0 else np.random.rand(len(points), 3)
        elif file_path.endswith('.pcd'):
            pcd = o3d.io.read_point_cloud(file_path)
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors) if len(pcd.colors) > 0 else np.random.rand(len(points), 3)
        elif file_path.endswith('.xyz'):
            points = np.loadtxt(file_path)
            if points.shape[1] >= 6:
                colors = points[:, 3:6]
                points = points[:, :3]
            else:
                colors = np.random.rand(len(points), 3)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
        
        return points, colors
    
    except Exception as e:
        print(f"Error loading point cloud: {e}")
        return None, None


def normalize_points(points):
    """Normalize point cloud to unit sphere"""
    centroid = np.mean(points, axis=0)
    points = points - centroid
    max_dist = np.max(np.sqrt(np.sum(points**2, axis=1)))
    points = points / max_dist
    return points


def visualize_results(points, semantic_pred, instances, class_names=None):
    """Visualize instance segmentation results"""
    if class_names is None:
        class_names = [f'class_{i}' for i in range(20)]
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Color by semantic class first
    semantic_colors = np.random.rand(len(class_names), 3)
    colors = semantic_colors[semantic_pred]
    
    # Override colors for instances
    for i, instance in enumerate(instances):
        instance_points = instance['points']
        instance_color = np.random.rand(3)
        
        # Find indices of instance points
        distances = np.linalg.norm(points[:, np.newaxis] - instance_points[np.newaxis, :], axis=2)
        instance_indices = np.where(np.min(distances, axis=1) < 0.01)[0]
        colors[instance_indices] = instance_color
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Add coordinate frame
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    
    # Visualize
    o3d.visualization.draw_geometries([pcd, coordinate_frame])
    
    return pcd


def save_results(points, semantic_pred, instances, output_dir, filename_prefix):
    """Save results to files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save semantic predictions
    semantic_file = os.path.join(output_dir, f"{filename_prefix}_semantic.txt")
    np.savetxt(semantic_file, semantic_pred, fmt='%d')
    
    # Save instance predictions
    instance_file = os.path.join(output_dir, f"{filename_prefix}_instances.txt")
    instance_labels = np.zeros(len(points), dtype=int)
    
    for i, instance in enumerate(instances):
        instance_points = instance['points']
        distances = np.linalg.norm(points[:, np.newaxis] - instance_points[np.newaxis, :], axis=2)
        instance_indices = np.where(np.min(distances, axis=1) < 0.01)[0]
        instance_labels[instance_indices] = i + 1
    
    np.savetxt(instance_file, instance_labels, fmt='%d')
    
    # Save colored point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Color by instances
    colors = np.zeros((len(points), 3))
    for i, instance in enumerate(instances):
        instance_points = instance['points']
        instance_color = np.random.rand(3)
        
        distances = np.linalg.norm(points[:, np.newaxis] - instance_points[np.newaxis, :], axis=2)
        instance_indices = np.where(np.min(distances, axis=1) < 0.01)[0]
        colors[instance_indices] = instance_color
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    colored_file = os.path.join(output_dir, f"{filename_prefix}_colored.ply")
    o3d.io.write_point_cloud(colored_file, pcd)
    
    print(f"Results saved to {output_dir}")
    print(f"  Semantic labels: {semantic_file}")
    print(f"  Instance labels: {instance_file}")
    print(f"  Colored point cloud: {colored_file}")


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
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        config = checkpoint.get('config', get_default_config())
        
        # Update config with args
        config.update({
            'num_classes': args.num_classes,
            'input_channels': args.input_channels,
            'feature_channels': args.feature_channels,
            'cluster_radius': args.cluster_radius,
            'min_cluster_size': args.min_cluster_size,
            'confidence_threshold': args.confidence_threshold,
        })
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return
    
    # Create model
    print("Creating model...")
    model = create_model(
        input_channels=config['input_channels'],
        num_classes=config['num_classes'],
        feature_channels=config['feature_channels']
    ).to(device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create post-processor
    post_processor = PointGroupPostProcessor(
        num_classes=config['num_classes'],
        cluster_radius=config['cluster_radius'],
        min_cluster_size=config['min_cluster_size'],
        confidence_threshold=config['confidence_threshold']
    )
    
    # Load point cloud
    print(f"Loading point cloud: {args.input_file}")
    points, colors = load_point_cloud(args.input_file)
    if points is None:
        return
    
    print(f"Loaded {len(points)} points")
    
    # Normalize points
    points = normalize_points(points)
    
    # Sample points if too many
    max_points = 50000
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]
        colors = colors[indices]
        print(f"Sampled {len(points)} points")
    
    # Prepare input
    features = np.concatenate([points, colors], axis=1)  # [N, 6]
    
    points_tensor = torch.from_numpy(points).float().unsqueeze(0).to(device)  # [1, N, 3]
    features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)  # [1, N, 6]
    
    # Inference
    print("Running inference...")
    with torch.no_grad():
        predictions = model(points_tensor, features_tensor)
    
    # Post-processing
    print("Post-processing...")
    results = post_processor.post_process(
        points_tensor, 
        predictions['semantic_logits'], 
        predictions['center_pred'], 
        predictions['offset_pred']
    )
    
    # Get results for first (and only) batch
    result = results[0]
    semantic_pred = result['semantic_pred'].cpu().numpy()
    instances = result['instances']
    
    print(f"Found {len(instances)} instances")
    
    # Save results
    filename_prefix = os.path.splitext(os.path.basename(args.input_file))[0]
    save_results(points, semantic_pred, instances, args.output_dir, filename_prefix)
    
    # Visualization
    if args.visualize or args.save_visualization:
        print("Creating visualization...")
        
        # Class names for ScanNet
        class_names = [
            'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
            'window', 'bookshelf', 'picture', 'counter', 'blinds', 'desk', 'shelves',
            'curtain', 'dresser', 'pillow', 'mirror', 'garbage bin'
        ]
        
        pcd = visualize_results(points, semantic_pred, instances, class_names)
        
        if args.save_visualization:
            vis_file = os.path.join(args.output_dir, f"{filename_prefix}_visualization.ply")
            o3d.io.write_point_cloud(vis_file, pcd)
            print(f"Visualization saved: {vis_file}")
    
    print("Inference completed!")


if __name__ == "__main__":
    main()