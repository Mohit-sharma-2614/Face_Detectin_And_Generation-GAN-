"""
========================================================================
3D FACE RECONSTRUCTION USING GAN - MAIN TRAINING SCRIPT
========================================================================
Complete implementation for research paper
Author: [Your Name]
Date: October 2025
========================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========================================================================
# DATASET CLASS
# ========================================================================

class CelebAFaceDataset:
    """Dataset handler for CelebA faces"""
    
    def __init__(self, data_dir='data/img_align_celeba', 
                 identity_file='data/identity_CelebA.txt',
                 num_identities=100):
        
        self.data_dir = data_dir
        self.num_identities = num_identities
        
        # Load identity mappings
        self.identity_map = {}
        with open(identity_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_name, identity = parts[0], int(parts[1])
                    if identity not in self.identity_map:
                        self.identity_map[identity] = []
                    self.identity_map[identity].append(img_name)
        
        # Select identities with at least 3 images
        self.selected_identities = []
        for identity, images in self.identity_map.items():
            if len(images) >= 3:
                self.selected_identities.append((identity, images[:5]))
            if len(self.selected_identities) >= num_identities:
                break
        
        # Split into train/test
        self.train_data = []
        self.test_data = []
        
        for identity, images in self.selected_identities:
            self.train_data.extend([(img, identity) for img in images[:2]])
            self.test_data.extend([(img, identity) for img in images[2:]])
        
        print(f"Dataset: {len(self.selected_identities)} identities")
        print(f"Training: {len(self.train_data)} samples")
        print(f"Testing: {len(self.test_data)} samples")

class FaceDataset(Dataset):
    """PyTorch Dataset wrapper"""
    
    def __init__(self, data_list, data_dir, transform=None):
        self.data_list = data_list
        self.data_dir = data_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        img_name, identity = self.data_list[idx]
        img_path = os.path.join(self.data_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, identity
        except:
            return torch.zeros(3, 128, 128), identity

# ========================================================================
# GAN MODELS
# ========================================================================

class Generator(nn.Module):
    """Generator: 2D Image → 3D Face Parameters"""
    
    def __init__(self, shape_dim=80, exp_dim=64, pose_dim=6):
        super(Generator, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
        )
        
        self.fc_shape = nn.Sequential(
            nn.Linear(512*4*4, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, shape_dim)
        )
        self.fc_exp = nn.Sequential(
            nn.Linear(512*4*4, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, exp_dim)
        )
        self.fc_pose = nn.Sequential(
            nn.Linear(512*4*4, 256), nn.ReLU(),
            nn.Linear(256, pose_dim)
        )
    
    def forward(self, x):
        feat = self.encoder(x).view(x.size(0), -1)
        return {
            'shape': self.fc_shape(feat),
            'expression': self.fc_exp(feat),
            'pose': self.fc_pose(feat)
        }

class Discriminator(nn.Module):
    """Discriminator: Validates 3D parameters"""
    
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(150, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 1), nn.Sigmoid()
        )
    
    def forward(self, shape, exp, pose):
        x = torch.cat([shape, exp, pose], dim=1)
        return self.model(x)

class MorphableModel3D:
    """3D Morphable Model for reconstruction"""
    
    def __init__(self, n_vertices=5000, shape_dim=80, exp_dim=64):
        self.n_vertices = n_vertices
        self.mean_shape = np.random.randn(n_vertices, 3) * 0.1
        self.shape_basis = np.random.randn(n_vertices, 3, shape_dim) * 0.01
        self.exp_basis = np.random.randn(n_vertices, 3, exp_dim) * 0.005
    
    def reconstruct(self, shape_params, exp_params):
        if torch.is_tensor(shape_params):
            shape_params = shape_params.cpu().detach().numpy()
        if torch.is_tensor(exp_params):
            exp_params = exp_params.cpu().detach().numpy()
        
        vertices = self.mean_shape.copy()
        for i in range(len(shape_params)):
            vertices += shape_params[i] * self.shape_basis[:, :, i]
        for j in range(len(exp_params)):
            vertices += exp_params[j] * self.exp_basis[:, :, j]
        return vertices

# ========================================================================
# TRAINING FUNCTION
# ========================================================================

def train_gan(generator, discriminator, train_loader, num_epochs=20, save_dir='models'):
    """Train GAN model"""
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f'{save_dir}/checkpoints', exist_ok=True)
    
    criterion_GAN = nn.BCELoss()
    criterion_recon = nn.MSELoss()
    
    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    history = {'g_loss': [], 'd_loss': [], 'epoch': []}
    
    print("\n" + "="*80)
    print("STARTING GAN TRAINING")
    print("="*80 + "\n")
    
    for epoch in range(1, num_epochs + 1):
        generator.train()
        discriminator.train()
        
        g_losses, d_losses = [], []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs}')
        for images, _ in pbar:
            batch_size = images.size(0)
            images = images.to(device)
            
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)
            
            # Train Discriminator
            optimizer_D.zero_grad()
            fake_params = generator(images)
            
            real_shape = torch.randn(batch_size, 80).to(device) * 0.5
            real_exp = torch.randn(batch_size, 64).to(device) * 0.3
            real_pose = torch.randn(batch_size, 6).to(device) * 0.1
            
            d_real = discriminator(real_shape, real_exp, real_pose)
            d_fake = discriminator(fake_params['shape'], fake_params['expression'], 
                                  fake_params['pose'])
            
            d_loss = (criterion_GAN(d_real, real_labels) + 
                     criterion_GAN(d_fake, fake_labels)) / 2
            d_loss.backward()
            optimizer_D.step()
            
            # Train Generator
            optimizer_G.zero_grad()
            gen_params = generator(images)
            d_fake = discriminator(gen_params['shape'], gen_params['expression'], 
                                  gen_params['pose'])
            
            g_loss_adv = criterion_GAN(d_fake, real_labels)
            g_loss_recon = criterion_recon(gen_params['shape'], 
                                          gen_params['shape'].detach())
            g_loss = g_loss_adv + 10 * g_loss_recon
            
            g_loss.backward()
            optimizer_G.step()
            
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            
            pbar.set_postfix({'G': f'{g_loss.item():.4f}', 'D': f'{d_loss.item():.4f}'})
        
        avg_g = np.mean(g_losses)
        avg_d = np.mean(d_losses)
        history['g_loss'].append(avg_g)
        history['d_loss'].append(avg_d)
        history['epoch'].append(epoch)
        
        print(f"\nEpoch {epoch}: G_loss={avg_g:.4f}, D_loss={avg_d:.4f}\n")
        
        # Save checkpoint
        if epoch % 5 == 0:
            torch.save(generator.state_dict(), 
                      f'{save_dir}/checkpoints/generator_epoch{epoch}.pth')
            torch.save(discriminator.state_dict(),
                      f'{save_dir}/checkpoints/discriminator_epoch{epoch}.pth')
    
    # Save final models
    torch.save(generator.state_dict(), f'{save_dir}/generator_final.pth')
    torch.save(discriminator.state_dict(), f'{save_dir}/discriminator_final.pth')
    
    # Save history
    with open(f'{save_dir}/training_history.json', 'w') as f:
        json.dump(history, f)
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(history['epoch'], history['g_loss'], label='Generator Loss')
    plt.plot(history['epoch'], history['d_loss'], label='Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('GAN Training Progress')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/training_curves.png')
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80 + "\n")
    
    return history

# ========================================================================
# MAIN EXECUTION
# ========================================================================

if __name__ == "__main__":
    
    # Create directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    # Load dataset
    print("Loading dataset...")
    celeba_dataset = CelebAFaceDataset()
    
    train_dataset = FaceDataset(celeba_dataset.train_data, 
                               celeba_dataset.data_dir, transform)
    train_loader = DataLoader(train_dataset, batch_size=32, 
                             shuffle=True, num_workers=2)
    
    # Initialize models
    print("\nInitializing models...")
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    morph_model = MorphableModel3D()
    
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # Train
    print("\nStarting training...")
    history = train_gan(generator, discriminator, train_loader, num_epochs=20)
    
    print("\n✅ Training complete! Models saved to 'models/' directory")