import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import time
import numpy as np
from tqdm import tqdm

from models.pointgroup import create_model
from data.scannet_dataset import get_dataloader
from utils.postprocessing import PointGroupLoss, PointGroupPostProcessor, compute_metrics


class PointGroupTrainer:
    def __init__(self, config):
        """
        Trainer for PointGroup model
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        # Setup device for ROCm or CUDA
        if torch.version.hip:
            self.device = torch.device('hip')
            print(f"Using ROCm device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'Unknown'}")
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            self.device = torch.device('cpu')
            print("Using CPU device")
        
        # Create model
        self.model = create_model(
            input_channels=config['input_channels'],
            num_classes=config['num_classes'],
            feature_channels=config['feature_channels']
        ).to(self.device)
        
        # Create loss function
        self.criterion = PointGroupLoss(
            semantic_weight=config['semantic_weight'],
            center_weight=config['center_weight'],
            offset_weight=config['offset_weight'],
            num_classes=config['num_classes']
        )
        
        # Create optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config['lr_step_size'],
            gamma=config['lr_gamma']
        )
        
        # Post-processor for evaluation
        self.post_processor = PointGroupPostProcessor(
            num_classes=config['num_classes'],
            cluster_radius=config['cluster_radius'],
            min_cluster_size=config['min_cluster_size'],
            confidence_threshold=config['confidence_threshold']
        )
        
        # Tensorboard writer
        self.writer = SummaryWriter(config['log_dir'])
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Create directories
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        os.makedirs(config['log_dir'], exist_ok=True)
        
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        semantic_loss = 0.0
        center_loss = 0.0
        offset_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {self.current_epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            points = batch['points'].to(self.device)  # [B, N, 3]
            features = batch['features'].to(self.device)  # [B, N, C]
            semantic_labels = batch['semantic_labels'].to(self.device)  # [B, N]
            instance_labels = batch['instance_labels'].to(self.device)  # [B, N]
            num_points = batch['num_points'].to(self.device)  # [B]
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(points, features)
            
            # Compute loss
            targets = {
                'points': points,
                'semantic_labels': semantic_labels,
                'instance_labels': instance_labels
            }
            
            loss_dict = self.criterion.compute_loss(predictions, targets, num_points)
            
            # Backward pass
            loss_dict['total_loss'].backward()
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss_dict['total_loss'].item()
            semantic_loss += loss_dict['semantic_loss'].item()
            center_loss += loss_dict['center_loss'].item()
            offset_loss += loss_dict['offset_loss'].item()
            
            # Log to tensorboard
            self.global_step += 1
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/total_loss', loss_dict['total_loss'].item(), self.global_step)
                self.writer.add_scalar('train/semantic_loss', loss_dict['semantic_loss'].item(), self.global_step)
                self.writer.add_scalar('train/center_loss', loss_dict['center_loss'].item(), self.global_step)
                self.writer.add_scalar('train/offset_loss', loss_dict['offset_loss'].item(), self.global_step)
                self.writer.add_scalar('train/learning_rate', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_dict["total_loss"].item():.4f}',
                'sem': f'{loss_dict["semantic_loss"].item():.4f}',
                'center': f'{loss_dict["center_loss"].item():.4f}',
                'offset': f'{loss_dict["offset_loss"].item():.4f}'
            })
        
        # Average losses
        num_batches = len(train_loader)
        avg_total_loss = total_loss / num_batches
        avg_semantic_loss = semantic_loss / num_batches
        avg_center_loss = center_loss / num_batches
        avg_offset_loss = offset_loss / num_batches
        
        return {
            'total_loss': avg_total_loss,
            'semantic_loss': avg_semantic_loss,
            'center_loss': avg_center_loss,
            'offset_loss': avg_offset_loss
        }
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        semantic_loss = 0.0
        center_loss = 0.0
        offset_loss = 0.0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            
            for batch_idx, batch in enumerate(pbar):
                # Move data to device
                points = batch['points'].to(self.device)
                features = batch['features'].to(self.device)
                semantic_labels = batch['semantic_labels'].to(self.device)
                instance_labels = batch['instance_labels'].to(self.device)
                num_points = batch['num_points'].to(self.device)
                
                # Forward pass
                predictions = self.model(points, features)
                
                # Compute loss
                targets = {
                    'points': points,
                    'semantic_labels': semantic_labels,
                    'instance_labels': instance_labels
                }
                
                loss_dict = self.criterion.compute_loss(predictions, targets, num_points)
                
                # Update statistics
                total_loss += loss_dict['total_loss'].item()
                semantic_loss += loss_dict['semantic_loss'].item()
                center_loss += loss_dict['center_loss'].item()
                offset_loss += loss_dict['offset_loss'].item()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss_dict["total_loss"].item():.4f}',
                    'sem': f'{loss_dict["semantic_loss"].item():.4f}',
                    'center': f'{loss_dict["center_loss"].item():.4f}',
                    'offset': f'{loss_dict["offset_loss"].item():.4f}'
                })
        
        # Average losses
        num_batches = len(val_loader)
        avg_total_loss = total_loss / num_batches
        avg_semantic_loss = semantic_loss / num_batches
        avg_center_loss = center_loss / num_batches
        avg_offset_loss = offset_loss / num_batches
        
        return {
            'total_loss': avg_total_loss,
            'semantic_loss': avg_semantic_loss,
            'center_loss': avg_center_loss,
            'offset_loss': avg_offset_loss
        }
    
    def train(self, train_loader, val_loader, num_epochs):
        """Main training loop"""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch(train_loader)
            
            # Validate
            val_losses = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step()
            
            # Log epoch results
            self.writer.add_scalar('epoch/train_total_loss', train_losses['total_loss'], epoch)
            self.writer.add_scalar('epoch/val_total_loss', val_losses['total_loss'], epoch)
            self.writer.add_scalar('epoch/train_semantic_loss', train_losses['semantic_loss'], epoch)
            self.writer.add_scalar('epoch/val_semantic_loss', val_losses['semantic_loss'], epoch)
            self.writer.add_scalar('epoch/train_center_loss', train_losses['center_loss'], epoch)
            self.writer.add_scalar('epoch/val_center_loss', val_losses['center_loss'], epoch)
            self.writer.add_scalar('epoch/train_offset_loss', train_losses['offset_loss'], epoch)
            self.writer.add_scalar('epoch/val_offset_loss', val_losses['offset_loss'], epoch)
            
            print(f'Epoch {epoch}: '
                  f'Train Loss: {train_losses["total_loss"]:.4f}, '
                  f'Val Loss: {val_losses["total_loss"]:.4f}, '
                  f'LR: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save checkpoint
            if val_losses['total_loss'] < self.best_val_loss:
                self.best_val_loss = val_losses['total_loss']
                self.save_checkpoint('best_model.pth')
            
            # Save regular checkpoint
            if (epoch + 1) % self.config['save_interval'] == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
        
        print('Training completed!')
        self.writer.close()
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        filepath = os.path.join(self.config['checkpoint_dir'], filename)
        torch.save(checkpoint, filepath)
        print(f'Checkpoint saved: {filepath}')
    
    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        filepath = os.path.join(self.config['checkpoint_dir'], filename)
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f'Checkpoint loaded: {filepath}')
        return checkpoint


def get_default_config():
    """Get default configuration"""
    return {
        # Model parameters
        'input_channels': 6,
        'num_classes': 20,
        'feature_channels': 256,
        
        # Training parameters
        'batch_size': 8,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'lr_step_size': 30,
        'lr_gamma': 0.7,
        
        # Loss weights
        'semantic_weight': 1.0,
        'center_weight': 1.0,
        'offset_weight': 1.0,
        
        # Post-processing parameters
        'cluster_radius': 0.05,
        'min_cluster_size': 10,
        'confidence_threshold': 0.1,
        
        # Data parameters
        'num_points': 8192,
        'data_root': './data/scannet',
        
        # Paths
        'checkpoint_dir': './checkpoints',
        'log_dir': './logs',
        'save_interval': 10
    }


if __name__ == "__main__":
    # Example usage
    config = get_default_config()
    
    # Create data loaders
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
    
    # Create trainer
    trainer = PointGroupTrainer(config)
    
    # Start training
    trainer.train(train_loader, val_loader, config['num_epochs'])