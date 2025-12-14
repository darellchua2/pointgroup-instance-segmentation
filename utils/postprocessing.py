import torch
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import euclidean_distances


class PointGroupPostProcessor:
    def __init__(self, num_classes, cluster_radius=0.05, min_cluster_size=10, confidence_threshold=0.1):
        """
        Post-processor for PointGroup instance segmentation
        
        Args:
            num_classes: Number of semantic classes
            cluster_radius: Radius for DBSCAN clustering
            min_cluster_size: Minimum points per cluster
            confidence_threshold: Minimum confidence for instance prediction
        """
        self.num_classes = num_classes
        self.cluster_radius = cluster_radius
        self.min_cluster_size = min_cluster_size
        self.confidence_threshold = confidence_threshold
        
    def post_process(self, points, semantic_logits, center_pred, offset_pred, num_points=None):
        """
        Post-process model outputs to get instance predictions
        
        Args:
            points: [B, N, 3] - point coordinates
            semantic_logits: [B, N, num_classes] - semantic predictions
            center_pred: [B, N, 3] - instance center predictions
            offset_pred: [B, N, 3] - instance offset predictions
            num_points: [B] - actual number of points per batch
            
        Returns:
            List of instance predictions for each batch
        """
        batch_size = points.shape[0]
        results = []
        
        for b in range(batch_size):
            if num_points is not None:
                n_pts = num_points[b]
            else:
                n_pts = points.shape[1]
                
            batch_points = points[b, :n_pts]  # [n_pts, 3]
            batch_semantic = semantic_logits[b, :n_pts]  # [n_pts, num_classes]
            batch_centers = center_pred[b, :n_pts]  # [n_pts, 3]
            batch_offsets = offset_pred[b, :n_pts]  # [n_pts, 3]
            
            # Get semantic predictions
            semantic_pred = torch.argmax(batch_semantic, dim=-1)  # [n_pts]
            semantic_scores = torch.softmax(batch_semantic, dim=-1)  # [n_pts, num_classes]
            
            # Process each semantic class separately
            instances = []
            for class_id in range(self.num_classes):
                class_mask = (semantic_pred == class_id)
                if not class_mask.any():
                    continue
                    
                class_points = batch_points[class_mask]  # [n_class, 3]
                class_centers = batch_centers[class_mask]  # [n_class, 3]
                class_offsets = batch_offsets[class_mask]  # [n_class, 3]
                class_scores = semantic_scores[class_mask, class_id]  # [n_class]
                
                # Filter by confidence
                confident_mask = class_scores > self.confidence_threshold
                if not confident_mask.any():
                    continue
                    
                confident_points = class_points[confident_mask]
                confident_centers = class_centers[confident_mask]
                confident_offsets = class_offsets[confident_mask]
                confident_scores = class_scores[confident_mask]
                
                # Apply offset to get instance centers
                instance_centers = confident_points + confident_offsets  # [n_confident, 3]
                
                # Cluster instances
                class_instances = self._cluster_instances(
                    confident_points, instance_centers, confident_scores, class_id
                )
                instances.extend(class_instances)
            
            results.append({
                'instances': instances,
                'semantic_pred': semantic_pred,
                'semantic_scores': semantic_scores
            })
        
        return results
    
    def _cluster_instances(self, points, centers, scores, class_id):
        """
        Cluster points into instances using DBSCAN
        
        Args:
            points: [N, 3] - point coordinates
            centers: [N, 3] - instance center predictions
            scores: [N] - confidence scores
            class_id: semantic class ID
            
        Returns:
            List of instance dictionaries
        """
        if len(points) < self.min_cluster_size:
            return []
        
        # Convert to numpy for sklearn
        points_np = points.detach().cpu().numpy()
        centers_np = centers.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        
        # DBSCAN clustering on predicted centers
        clustering = DBSCAN(
            eps=self.cluster_radius,
            min_samples=self.min_cluster_size,
            metric='euclidean'
        ).fit(centers_np)
        
        labels = clustering.labels_
        unique_labels = set(labels)
        
        instances = []
        for label in unique_labels:
            if label == -1:  # Noise points
                continue
                
            mask = (labels == label)
            if np.sum(mask) < self.min_cluster_size:
                continue
                
            instance_points = points_np[mask]
            instance_scores = scores_np[mask]
            instance_center = np.mean(instance_points, axis=0)
            
            instances.append({
                'points': instance_points,
                'center': instance_center,
                'scores': instance_scores,
                'class_id': class_id,
                'confidence': np.mean(instance_scores),
                'num_points': len(instance_points)
            })
        
        return instances


class PointGroupLoss:
    def __init__(self, semantic_weight=1.0, center_weight=1.0, offset_weight=1.0, num_classes=20):
        """
        Loss function for PointGroup
        
        Args:
            semantic_weight: Weight for semantic segmentation loss
            center_weight: Weight for center prediction loss
            offset_weight: Weight for offset prediction loss
            num_classes: Number of semantic classes
        """
        self.semantic_weight = semantic_weight
        self.center_weight = center_weight
        self.offset_weight = offset_weight
        self.num_classes = num_classes
        
        self.semantic_criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
        self.center_criterion = torch.nn.L1Loss()
        self.offset_criterion = torch.nn.L1Loss()
        
    def compute_loss(self, predictions, targets, num_points=None):
        """
        Compute PointGroup loss
        
        Args:
            predictions: Model predictions dictionary
            targets: Ground truth dictionary
            num_points: Actual number of points per batch
            
        Returns:
            Dictionary of losses
        """
        semantic_logits = predictions['semantic_logits']  # [B, N, num_classes]
        center_pred = predictions['center_pred']  # [B, N, 3]
        offset_pred = predictions['offset_pred']  # [B, N, 3]
        
        semantic_labels = targets['semantic_labels']  # [B, N]
        instance_labels = targets['instance_labels']  # [B, N]
        points = targets['points']  # [B, N, 3]
        
        batch_size = semantic_logits.shape[0]
        
        # Semantic segmentation loss
        semantic_loss = 0.0
        center_loss = 0.0
        offset_loss = 0.0
        
        for b in range(batch_size):
            if num_points is not None:
                n_pts = num_points[b]
            else:
                n_pts = semantic_logits.shape[1]
            
            # Semantic loss
            batch_semantic_logits = semantic_logits[b, :n_pts]  # [n_pts, num_classes]
            batch_semantic_labels = semantic_labels[b, :n_pts]  # [n_pts]
            semantic_loss += self.semantic_criterion(batch_semantic_logits, batch_semantic_labels)
            
            # Center and offset loss (only for valid points)
            valid_mask = (batch_semantic_labels >= 0) & (batch_semantic_labels < self.num_classes)
            if valid_mask.any():
                # Compute instance centers
                batch_points = points[b, :n_pts]  # [n_pts, 3]
                batch_instance_labels = instance_labels[b, :n_pts]  # [n_pts]
                batch_center_pred = center_pred[b, :n_pts]  # [n_pts, 3]
                batch_offset_pred = offset_pred[b, :n_pts]  # [n_pts, 3]
                
                # Get ground truth instance centers
                instance_centers = self._compute_instance_centers(
                    batch_points[valid_mask], batch_instance_labels[valid_mask]
                )
                
                # Center loss
                center_loss += self.center_criterion(
                    batch_center_pred[valid_mask], instance_centers
                )
                
                # Offset loss (offset from point to instance center)
                offset_gt = instance_centers - batch_points[valid_mask]
                offset_loss += self.offset_criterion(
                    batch_offset_pred[valid_mask], offset_gt
                )
        
        # Normalize by batch size
        semantic_loss = semantic_loss / batch_size
        center_loss = center_loss / batch_size
        offset_loss = offset_loss / batch_size
        
        # Total loss
        total_loss = (self.semantic_weight * semantic_loss + 
                     self.center_weight * center_loss + 
                     self.offset_weight * offset_loss)
        
        return {
            'total_loss': total_loss,
            'semantic_loss': semantic_loss,
            'center_loss': center_loss,
            'offset_loss': offset_loss
        }
    
    def _compute_instance_centers(self, points, instance_labels):
        """
        Compute instance centers for ground truth
        
        Args:
            points: [N, 3] - point coordinates
            instance_labels: [N] - instance labels
            
        Returns:
            [N, 3] - instance center for each point
        """
        unique_instances = torch.unique(instance_labels)
        instance_centers = torch.zeros_like(points)
        
        for instance_id in unique_instances:
            if instance_id == 0:  # Background
                continue
            mask = (instance_labels == instance_id)
            if mask.any():
                center = torch.mean(points[mask], dim=0)
                instance_centers[mask] = center
        
        return instance_centers


def compute_metrics(predictions, targets, post_processor, num_points=None):
    """
    Compute evaluation metrics for instance segmentation
    
    Args:
        predictions: Model predictions
        targets: Ground truth
        post_processor: Post-processor instance
        num_points: Actual number of points per batch
        
    Returns:
        Dictionary of metrics
    """
    points = targets['points']
    semantic_logits = predictions['semantic_logits']
    center_pred = predictions['center_pred']
    offset_pred = predictions['offset_pred']
    
    # Post-process to get instances
    results = post_processor.post_process(
        points, semantic_logits, center_pred, offset_pred, num_points
    )
    
    # Compute metrics (simplified version)
    total_semantic_acc = 0.0
    total_instances = 0
    
    for b, result in enumerate(results):
        # Semantic accuracy
        semantic_pred = result['semantic_pred']
        semantic_gt = targets['semantic_labels'][b]
        
        if num_points is not None:
            n_pts = num_points[b]
        else:
            n_pts = semantic_pred.shape[0]
            
        semantic_acc = (semantic_pred[:n_pts] == semantic_gt[:n_pts]).float().mean()
        total_semantic_acc += semantic_acc.item()
        
        # Count instances
        total_instances += len(result['instances'])
    
    batch_size = len(results)
    avg_semantic_acc = total_semantic_acc / batch_size
    avg_instances_per_scene = total_instances / batch_size
    
    return {
        'semantic_accuracy': avg_semantic_acc,
        'avg_instances_per_scene': avg_instances_per_scene
    }