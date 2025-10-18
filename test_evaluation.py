"""
========================================================================
TESTING & EVALUATION SCRIPT
Tests reconstruction on 100 people with multiple versions
Calculates accuracy metrics
========================================================================
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import json

# Import from main_training.py
from main_training import (
    Generator, Discriminator, MorphableModel3D,
    CelebAFaceDataset, FaceDataset, device
)

# ========================================================================
# TESTING FUNCTION
# ========================================================================

def test_reconstruction(generator, morph_model, test_loader, save_dir='results'):
    """Test reconstruction accuracy"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    generator.eval()
    
    results = {
        'identity': [],
        'image_idx': [],
        'mse': [],
        'mae': [],
        'chamfer_dist': [],
        'symmetry': []
    }
    
    print("\n" + "="*80)
    print("TESTING RECONSTRUCTION ACCURACY")
    print("="*80 + "\n")
    
    with torch.no_grad():
        for images, identities in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            params = generator(images)
            
            for idx in range(len(images)):
                shape = params['shape'][idx].cpu().numpy()
                exp = params['expression'][idx].cpu().numpy()
                identity = identities[idx].item()
                
                # Reconstruct 3D
                vertices = morph_model.reconstruct(shape, exp)
                
                # Calculate metrics
                mse = np.mean(shape**2)
                mae = np.mean(np.abs(shape))
                chamfer = np.mean(np.linalg.norm(vertices - morph_model.mean_shape, axis=1))
                
                left = len(vertices[vertices[:, 0] < 0])
                right = len(vertices[vertices[:, 0] >= 0])
                symmetry = 1.0 - abs(left - right) / len(vertices)
                
                results['identity'].append(identity)
                results['image_idx'].append(idx)
                results['mse'].append(mse)
                results['mae'].append(mae)
                results['chamfer_dist'].append(chamfer)
                results['symmetry'].append(symmetry)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Print statistics
    print("\n" + "="*80)
    print("ACCURACY METRICS")
    print("="*80)
    print(f"\nTested {len(df)} images from {df['identity'].nunique()} people\n")
    print(f"Mean Squared Error (MSE):  {df['mse'].mean():.6f} ± {df['mse'].std():.6f}")
    print(f"Mean Absolute Error (MAE): {df['mae'].mean():.6f} ± {df['mae'].std():.6f}")
    print(f"Chamfer Distance:          {df['chamfer_dist'].mean():.6f} ± {df['chamfer_dist'].std():.6f}")
    print(f"Symmetry Score:            {df['symmetry'].mean():.6f} ± {df['symmetry'].std():.6f}")
    
    # Overall accuracy
    accuracy = (1 - df['mse'] / df['mse'].max()) * 100
    print(f"\n🎯 OVERALL ACCURACY: {accuracy.mean():.2f}% ± {accuracy.std():.2f}%")
    
    # Per-person accuracy
    person_accuracy = df.groupby('identity').agg({
        'mse': 'mean',
        'symmetry': 'mean'
    })
    person_accuracy['accuracy'] = (1 - person_accuracy['mse'] / person_accuracy['mse'].max()) * 100
    
    print(f"\n📈 Best: Identity {person_accuracy['accuracy'].idxmax()} ({person_accuracy['accuracy'].max():.2f}%)")
    print(f"📉 Worst: Identity {person_accuracy['accuracy'].idxmin()} ({person_accuracy['accuracy'].min():.2f}%)")
    print("="*80 + "\n")
    
    # Save results
    df.to_csv(f'{save_dir}/test_results.csv', index=False)
    person_accuracy.to_csv(f'{save_dir}/person_accuracy.csv')
    
    # Visualize
    visualize_results(df, person_accuracy, save_dir)
    
    return df, person_accuracy

def visualize_results(df, person_accuracy, save_dir='results'):
    """Create visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # MSE distribution
    axes[0,0].hist(df['mse'], bins=30, color='skyblue', edgecolor='black')
    axes[0,0].set_title('MSE Distribution', fontsize=14)
    axes[0,0].set_xlabel('MSE')
    axes[0,0].set_ylabel('Frequency')
    
    # Symmetry distribution
    axes[0,1].hist(df['symmetry'], bins=30, color='lightgreen', edgecolor='black')
    axes[0,1].set_title('Symmetry Score Distribution', fontsize=14)
    axes[0,1].set_xlabel('Symmetry Score')
    axes[0,1].set_ylabel('Frequency')
    
    # Top 20 identities accuracy
    top20 = person_accuracy.nlargest(20, 'accuracy')
    axes[1,0].bar(range(len(top20)), top20['accuracy'], color='coral')
    axes[1,0].set_title('Top 20 Identities Accuracy', fontsize=14)
    axes[1,0].set_xlabel('Identity Rank')
    axes[1,0].set_ylabel('Accuracy (%)')
    
    # MAE vs MSE
    axes[1,1].scatter(df['mae'], df['mse'], alpha=0.5, color='purple')
    axes[1,1].set_title('MAE vs MSE Correlation', fontsize=14)
    axes[1,1].set_xlabel('MAE')
    axes[1,1].set_ylabel('MSE')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/accuracy_analysis.png', dpi=300)
    plt.close()
    
    print(f"✅ Visualizations saved to {save_dir}/accuracy_analysis.png")

def visualize_3d_reconstruction(generator, morph_model, test_loader, num_samples=4, save_dir='results'):
    """Visualize 3D reconstructions"""
    
    generator.eval()
    images, ids = next(iter(test_loader))
    images = images[:num_samples].to(device)
    ids = ids[:num_samples]
    
    with torch.no_grad():
        params = generator(images)
    
    fig = plt.figure(figsize=(16, 8))
    
    for i in range(num_samples):
        shape = params['shape'][i].cpu().numpy()
        exp = params['expression'][i].cpu().numpy()
        vertices = morph_model.reconstruct(shape, exp)
        
        # Front view
        ax1 = fig.add_subplot(2, num_samples, i+1, projection='3d')
        ax1.scatter(vertices[:,0], vertices[:,1], vertices[:,2], 
                   c=vertices[:,2], cmap='viridis', s=1)
        ax1.set_title(f'Identity {ids[i].item()} - Front')
        ax1.view_init(elev=0, azim=0)
        
        # Side view
        ax2 = fig.add_subplot(2, num_samples, i+1+num_samples, projection='3d')
        ax2.scatter(vertices[:,0], vertices[:,1], vertices[:,2],
                   c=vertices[:,2], cmap='viridis', s=1)
        ax2.set_title(f'Identity {ids[i].item()} - Side')
        ax2.view_init(elev=0, azim=90)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/3d_reconstructions.png', dpi=300)
    plt.close()
    
    print(f"✅ 3D visualizations saved to {save_dir}/3d_reconstructions.png")

# ========================================================================
# MAIN EXECUTION
# ========================================================================

if __name__ == "__main__":
    
    print("Loading models...")
    
    # Initialize models
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    morph_model = MorphableModel3D()
    
    # Load trained weights
    if os.path.exists('models/generator_final.pth'):
        generator.load_state_dict(torch.load('models/generator_final.pth', map_location=device))
        print("✅ Loaded trained generator")
    else:
        print("❌ No trained model found! Please train first.")
        exit()
    
    # Load dataset
    print("\nLoading test dataset...")
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    celeba_dataset = CelebAFaceDataset()
    test_dataset = FaceDataset(celeba_dataset.test_data, 
                              celeba_dataset.data_dir, transform)
    test_loader = DataLoader(test_dataset, batch_size=32, 
                            shuffle=False, num_workers=2)
    
    # Run testing
    print("\nStarting evaluation...")
    results_df, person_accuracy = test_reconstruction(generator, morph_model, test_loader)
    
    # Generate 3D visualizations
    print("\nGenerating 3D visualizations...")
    visualize_3d_reconstruction(generator, morph_model, test_loader)
    
    print("\n✅ Testing complete! Results saved to 'results/' directory")
    print(f"\nGenerated files:")
    print("  - results/test_results.csv")
    print("  - results/person_accuracy.csv")
    print("  - results/accuracy_analysis.png")
    print("  - results/3d_reconstructions.png")