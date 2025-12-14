#!/usr/bin/env python3

import numpy as np
import os
import json
from plyfile import PlyData

def create_sample_scannet_data(output_dir="./data/scannet", num_scenes=5):
    """Create sample ScanNet-like data for testing"""
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "scans"), exist_ok=True)
    
    # Create split files
    train_scenes = [f"scene_{i:04d}_00" for i in range(num_scenes-2)]
    val_scenes = [f"scene_{i:04d}_00" for i in range(num_scenes-2, num_scenes-1)]
    test_scenes = [f"scene_{i:04d}_00" for i in range(num_scenes-1, num_scenes)]
    
    # Write split files
    with open(os.path.join(output_dir, "train.txt"), "w") as f:
        f.write("\n".join(train_scenes))
    
    with open(os.path.join(output_dir, "val.txt"), "w") as f:
        f.write("\n".join(val_scenes))
    
    with open(os.path.join(output_dir, "test.txt"), "w") as f:
        f.write("\n".join(test_scenes))
    
    # Create sample scenes
    for scene_name in train_scenes + val_scenes + test_scenes:
        scene_dir = os.path.join(output_dir, "scans", scene_name)
        os.makedirs(scene_dir, exist_ok=True)
        
        # Generate random point cloud
        num_points = np.random.randint(5000, 15000)
        points = np.random.randn(num_points, 3) * 2
        colors = np.random.rand(num_points, 3)
        
        # Create PLY file
        ply_data = create_ply_data(points, colors)
        ply_file = os.path.join(scene_dir, f"{scene_name}_vh_clean_2.ply")
        
        with open(ply_file, 'wb') as f:
            PlyData(ply_data).write(f)
        
        # Create aggregation file
        agg_data = create_aggregation_data(num_points, scene_name)
        agg_file = os.path.join(scene_dir, f"{scene_name}_vh_clean_2.0.010000.segs.json")
        
        with open(agg_file, 'w') as f:
            json.dump(agg_data, f, indent=2)
        
        print(f"Created sample scene: {scene_name} with {num_points} points")
    
    print(f"\nSample ScanNet data created in: {output_dir}")
    print(f"Train scenes: {len(train_scenes)}")
    print(f"Val scenes: {len(val_scenes)}")
    print(f"Test scenes: {len(test_scenes)}")

def create_ply_data(points, colors):
    """Create PLY data structure"""
    num_points = len(points)
    
    # Vertex data
    vertex_data = np.zeros(num_points, dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
    ])
    
    vertex_data['x'] = points[:, 0]
    vertex_data['y'] = points[:, 1]
    vertex_data['z'] = points[:, 2]
    vertex_data['red'] = (colors[:, 0] * 255).astype(np.uint8)
    vertex_data['green'] = (colors[:, 1] * 255).astype(np.uint8)
    vertex_data['blue'] = (colors[:, 2] * 255).astype(np.uint8)
    
    # PLY structure
    ply_data = PlyData([
        PlyElement.describe(vertex_data, 'vertex')
    ])
    
    return ply_data

def create_aggregation_data(num_points, scene_name):
    """Create aggregation data for instances"""
    
    # ScanNet class labels
    class_labels = [
        'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
        'window', 'bookshelf', 'picture', 'counter', 'blinds', 'desk', 'shelves',
        'curtain', 'dresser', 'pillow', 'mirror', 'garbage bin'
    ]
    
    # Create random instances
    num_instances = np.random.randint(3, 8)
    seg_groups = []
    
    for i in range(num_instances):
        # Random class
        class_name = np.random.choice(class_labels)
        
        # Random segments (simplified)
        num_segments = np.random.randint(5, 20)
        segments = np.random.choice(num_points, num_segments, replace=False).tolist()
        
        seg_group = {
            "id": i + 1,
            "label": class_name,
            "segments": segments,
            "obb": None,
            "axisAligned": False,
            "transformation": None
        }
        seg_groups.append(seg_group)
    
    return {
        "segGroups": seg_groups,
        "sceneId": scene_name
    }

def PlyElement(describe, vertex):
    """Simple PlyElement for compatibility"""
    class SimplePlyElement:
        def __init__(self, data, name):
            self.data = data
            self.name = name
    
    return SimplePlyElement(describe, 'vertex')

if __name__ == "__main__":
    create_sample_scannet_data()