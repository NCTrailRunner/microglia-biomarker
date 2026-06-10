#!/usr/bin/env python3
"""
3. Label Transfer with DeepJDOT model
Modified for binary classification: Normal (cogdx 1) vs AD (cogdx 4-5)
With forced ordinal classification
"""
import os
import sys
import json
import argparse
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report

# Add parent directory to path for utility imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    seurat_to_anndata, Encoder, Classifier, OrdinalClassifier, RANDOM_SEED
)

# Helper function for safe tensor to numpy conversion
def safe_to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        if tensor.is_cuda:
            return tensor.detach().cpu().numpy()
        else:
            return tensor.detach().numpy()
    elif isinstance(tensor, np.ndarray):
        return tensor
    else:
        try:
            return np.array(tensor)
        except:
            return tensor

# Setup and argument parsing
p = argparse.ArgumentParser(description='Transfer binary labels (Normal vs AD) using DeepJDOT model')
p.add_argument('--objects_dir', required=True, help='Directory with Seurat objects')
p.add_argument('--panel_file', required=True, help='CSV file with gene panel')
p.add_argument('--params_file', required=True, help='JSON file with best parameters')
p.add_argument('--output_dir', required=True, help='Directory for outputs')
p.add_argument('--bulk_file', default='bulk_seurat.rds', help='Bulk Seurat RDS file')
p.add_argument('--mono_file', default='monocyte.bulk.rnaseq.rds', help='Monocyte Seurat RDS file')
p.add_argument('--pretrained_models', default=None, help='Directory with pretrained models')
p.add_argument('--binary_mode', action='store_true', default=True,
              help='Use binary classification (Normal vs AD)')
p.add_argument('--ordinal', action='store_true', help='Use ordinal regression for classification')
args = p.parse_args()

# Force binary mode and ordinal classification
args.binary_mode = True
args.ordinal = True

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(args.output_dir, 'label_transfer.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger()

# Force CPU-only operation
device = torch.device("cpu")
logger.info(f"Using device: {device}")

# Default parameters to use as a fallback
DEFAULT_PARAMS = {
    "hidden": 128, 
    "lr": 0.001, 
    "lambda_ot": 0.5, 
    "batch": 32, 
    "dropout": 0.3, 
    "blur": 0.1, 
    "scaling": 0.8, 
    "gamma": 2.0,
    "binary_mode": True,
    "ordinal": True
}

# Load best parameters
try:
    with open(args.params_file, 'r') as f:
        best = json.load(f)
    # Ensure binary_mode and ordinal flags are set
    best['binary_mode'] = True
    best['ordinal'] = True
    logger.info(f"Loaded parameters: {best}")
except Exception as e:
    logger.error(f"Error loading parameters: {e}")
    best = DEFAULT_PARAMS
    logger.info(f"Using default parameters: {best}")

# Function to convert cogdx to binary labels
def to_binary_labels(y):
    """Convert cogdx labels to binary: 1 as 0 (Normal), 4-5 as 1 (AD)"""
    return np.where(y == 1, 0, 1)  # Class 1 is Normal (0), Classes 4-5 are AD (1)

# Load and preprocess data
try:
    logger.info("Loading gene panel...")
    panel_df = pd.read_csv(args.panel_file)
    genes = panel_df['gene'].tolist()
    logger.info(f"Loaded gene panel with {len(genes)} genes")
    
    # Save the gene list used for later reference
    genes_used_df = pd.DataFrame({'gene': genes})
    genes_used_df.to_csv(os.path.join(args.output_dir, 'genes_used.csv'), index=False)
    
    logger.info("Loading bulk data...")
    bulk = seurat_to_anndata(os.path.join(args.objects_dir, args.bulk_file))
    
    # Filter to include only cogdx 1, 4, and 5
    bulk = bulk[bulk.obs['cogdx'].isin([1, 4, 5]), :].copy()
    logger.info(f"Filtered bulk data to cogdx 1, 4, 5: {bulk.shape[0]} samples")
    
    logger.info("Loading monocyte data...")
    mono = seurat_to_anndata(os.path.join(args.objects_dir, args.mono_file))
    logger.info(f"Loaded monocyte data: {mono.shape[0]} samples")
    
    # Find genes common to both datasets and the panel
    common_genes = list(set(bulk.var_names) & set(mono.var_names))
    panel_genes = [g for g in genes if g in common_genes]
    missing = len(genes) - len(panel_genes)
    if missing > 0:
        logger.warning(f"Missing {missing} genes from panel in datasets")
    
    # Subset both datasets to panel genes
    bulk = bulk[:, panel_genes].copy()
    mono = mono[:, panel_genes].copy()
    
    # Convert data matrices with proper types
    logger.info("Normalizing and preparing data matrices...")
    X = bulk.X.astype(np.float32)
    X = np.nan_to_num(X)  # Replace NaNs with zeros
    
    # Get cogdx labels from bulk data
    y_orig = bulk.obs['cogdx'].astype(int).values
    
    # Convert to binary labels: 0=Normal (cogdx 1), 1=AD (cogdx 4-5)
    y = to_binary_labels(y_orig)
    
    # Store original labels and binary mapping
    class_mapping = pd.DataFrame({
        'specimen_id': bulk.obs.index,
        'cogdx': y_orig,
        'binary_label': y,
        'class': np.where(y == 0, 'Normal', 'AD')
    })
    class_mapping.to_csv(os.path.join(args.output_dir, 'source_class_mapping.csv'), index=False)
    
    # Prepare monocyte data as tensor
    Xm = torch.from_numpy(mono.X.astype(np.float32))
    Xm = torch.nan_to_num(Xm)  # Replace NaNs with zeros
    
    # Log class distribution
    n_classes = 2  # Force binary classification
    y_counts = np.bincount(y, minlength=n_classes)
    logger.info(f"Source class distribution - Normal (0): {y_counts[0]}, AD (1): {y_counts[1]}")
    
except Exception as e:
    logger.error(f"Error during data preprocessing: {e}")
    sys.exit(1)

# Initialize models
try:
    logger.info("Initializing neural network models...")
    input_dim = X.shape[1]
    hidden_dim = int(best['hidden'])
    dropout_rate = float(best.get('dropout', 0.3))
    
    # Initialize models
    encoder = Encoder(input_dim, hidden_dim, dropout_rate).to(device)
    
    # Always use ordinal classifier for binary classification
    classifier = OrdinalClassifier(hidden_dim, n_classes, dropout_rate).to(device)
        
    logger.info(f"Models initialized with input_dim={input_dim}, hidden_dim={hidden_dim}")
    
except Exception as e:
    logger.error(f"Error initializing models: {e}")
    sys.exit(1)

# Load pre-trained models if specified
try:
    if args.pretrained_models:
        logger.info(f"Loading pre-trained models from {args.pretrained_models}")
        encoder.load_state_dict(torch.load(os.path.join(args.pretrained_models, 'best_encoder.pt'), map_location=device))
        classifier.load_state_dict(torch.load(os.path.join(args.pretrained_models, 'best_classifier.pt'), map_location=device))
    else:
        # If not specified, try to load from the params directory
        params_dir = os.path.dirname(args.params_file)
        encoder_path = os.path.join(params_dir, 'best_encoder.pt')
        classifier_path = os.path.join(params_dir, 'best_classifier.pt')
        
        if os.path.exists(encoder_path) and os.path.exists(classifier_path):
            logger.info(f"Loading models from parameter directory: {params_dir}")
            encoder.load_state_dict(torch.load(encoder_path, map_location=device))
            classifier.load_state_dict(torch.load(classifier_path, map_location=device))
        else:
            logger.error("No pre-trained models found. Cannot proceed with label transfer.")
            sys.exit(1)
    
except Exception as e:
    logger.error(f"Error loading pre-trained models: {e}")
    sys.exit(1)

# Generate predictions using ONLY DeepJDOT neural network
logger.info("Generating predictions with DeepJDOT neural network...")
encoder.eval()
classifier.eval()

try:
    with torch.no_grad():
        # Generate embeddings for bulk and monocyte
        bulk_tensor = torch.from_numpy(X.astype(np.float32)).to(device)
        bulk_embed = safe_to_numpy(encoder(bulk_tensor))
        mono_tensor = Xm.to(device)
        mono_embed = safe_to_numpy(encoder(mono_tensor))
        
        # Use DeepJDOT neural network for prediction
        mono_scores = classifier(encoder(mono_tensor))
        
        # Always use ordinal regression for binary classification
        mono_probs = safe_to_numpy(classifier.predict_proba(mono_scores))
        
        # Get predictions and confidence scores
        mono_preds = np.argmax(mono_probs, axis=1)
        mono_conf = np.max(mono_probs, axis=1)
        
        # For completeness, also generate predictions on source data
        bulk_scores = classifier(encoder(bulk_tensor))
        bulk_probs = safe_to_numpy(classifier.predict_proba(bulk_scores))
        bulk_preds = np.argmax(bulk_probs, axis=1)
        
        # Calculate accuracy on source data
        source_accuracy = np.mean(bulk_preds == y)
        logger.info(f"Source data accuracy: {source_accuracy:.4f}")
        
except Exception as e:
    logger.error(f"Error during prediction with DeepJDOT: {e}")
    logger.error("Cannot proceed without DeepJDOT predictions. Exiting.")
    sys.exit(1)

# Process and save results
try:
    logger.info("Processing and saving predictions...")
    
    # Convert binary predictions to cogdx format: 0->1 (Normal), 1->5 (AD)
    mono_cogdx = np.where(mono_preds == 0, 1, 5)
    
    # Create prediction dataframe
    pred_df = pd.DataFrame({
        'specimen_id': mono.obs.index,
        'cogdx_transferred': mono_cogdx,
        'binary_label': mono_preds,
        'class': np.where(mono_preds == 0, 'Normal', 'AD'),
        'confidence': mono_conf
    })
    
    # Add probabilities for each class
    for i in range(n_classes):
        class_name = 'Normal' if i == 0 else 'AD'
        pred_df[f'prob_{class_name}'] = mono_probs[:, i]
    
    # Save predictions
    pred_df.to_csv(os.path.join(args.output_dir, 'monocyte_predictions.csv'), index=False)
    
    # Summarize predictions
    pred_summary = pred_df.groupby('class').agg(
        count=('specimen_id', 'count'),
        avg_confidence=('confidence', 'mean')
    ).reset_index()
    pred_summary['percentage'] = pred_summary['count'] / len(pred_df) * 100
    
    # Save summary
    pred_summary.to_csv(os.path.join(args.output_dir, 'prediction_summary.csv'), index=False)
    logger.info(f"Prediction summary:\n{pred_summary}")
    
    # Create and update Seurat object with predictions
    logger.info("Updating Seurat object with transferred labels...")
    
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        
        # Activate pandas to R conversion
        pandas2ri.activate()
        
        # Save predictions to temporary CSV
        tmp_csv = os.path.join(args.output_dir, "_temp_preds.csv")
        pred_df.to_csv(tmp_csv, index=False)
        
        # R script to update Seurat object
        r_script = f"""
        library(Seurat)
        
        # Load monocyte data
        mono <- readRDS("{os.path.join(args.objects_dir, args.mono_file)}")
        
        # Load predictions
        preds <- read.csv("{tmp_csv}")
        
        # Ensure specimen_id is character for merging
        preds$specimen_id <- as.character(preds$specimen_id)
        
        # Add predicted labels to Seurat object
        meta_df <- mono@meta.data
        meta_df$specimen_id <- rownames(meta_df)
        
        # Merge predictions with metadata
        merged <- merge(meta_df, preds, by="specimen_id", all.x=TRUE)
        rownames(merged) <- merged$specimen_id
        
        # Update Seurat object metadata
        mono@meta.data <- merged
        
        # Save modified Seurat object
        saveRDS(mono, file="{os.path.join(args.output_dir, 'modified_monocyte_with_cogdx.rds')}")
        """
        
        # Execute R script
        ro.r(r_script)
        
        # Clean up temporary file
        if os.path.exists(tmp_csv):
            os.remove(tmp_csv)
            
        logger.info("Successfully updated Seurat object with transferred labels")
        
    except Exception as e:
        logger.error(f"Error updating Seurat object: {e}")
    
    # Visualize embeddings with predictions
    logger.info("Creating embedding visualizations...")
    
    # Compute t-SNE on combined embeddings
    try:
        combined_embed = np.vstack([bulk_embed, mono_embed])
        tsne = TSNE(n_components=2, random_state=RANDOM_SEED)
        combined_tsne = tsne.fit_transform(combined_embed)
        
        bulk_tsne = combined_tsne[:bulk_embed.shape[0]]
        mono_tsne = combined_tsne[bulk_embed.shape[0]:]
        
        # Plot bulk t-SNE colored by true labels
        plt.figure(figsize=(12, 10))
        
        # Plot bulk data
        plt.subplot(2, 2, 1)
        scatter = plt.scatter(bulk_tsne[:, 0], bulk_tsne[:, 1], c=y, cmap='coolwarm', alpha=0.7)
        plt.colorbar(scatter, label='True Label (0=Normal, 1=AD)')
        plt.title('Bulk RNA-seq Embeddings with True Labels')
        
        # Plot monocyte data
        plt.subplot(2, 2, 2)
        scatter = plt.scatter(mono_tsne[:, 0], mono_tsne[:, 1], c=mono_preds, cmap='coolwarm', alpha=0.7)
        plt.colorbar(scatter, label='Predicted Label (0=Normal, 1=AD)')
        plt.title('Monocyte RNA-seq Embeddings with Predicted Labels')
        
        # Plot combined visualization
        plt.subplot(2, 1, 2)
        # Create combined array of coordinates and colors
        all_coords = np.vstack([bulk_tsne, mono_tsne])
        all_colors = np.concatenate([y, mono_preds])
        # Create array to differentiate source vs target
        source_target = np.concatenate([np.zeros(len(y)), np.ones(len(mono_preds))])
        
        # Use different marker shapes for source and target
        for st, marker, label in zip([0, 1], ['o', '^'], ['Source (Bulk)', 'Target (Monocyte)']):
            mask = source_target == st
            plt.scatter(
                all_coords[mask, 0], 
                all_coords[mask, 1], 
                c=all_colors[mask], 
                cmap='coolwarm', 
                marker=marker, 
                alpha=0.7,
                label=label
            )
        
        plt.colorbar(label='Label (0=Normal, 1=AD)')
        plt.title('Combined Embeddings: Source and Target with Labels')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'embedding_visualization.png'), dpi=300)
        plt.close()
        
    except Exception as e:
        logger.warning(f"Error creating embedding visualization: {e}")
    
    # Create and save confusion matrix for source data predictions
    try:
        cm = confusion_matrix(y, bulk_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'AD'],
                    yticklabels=['Normal', 'AD'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - Source Data')
        plt.savefig(os.path.join(args.output_dir, 'source_confusion_matrix.png'), dpi=300)
        plt.close()
        
        # Save classification report
        cr = classification_report(y, bulk_preds, target_names=['Normal', 'AD'], output_dict=True)
        cr_df = pd.DataFrame(cr).transpose()
        cr_df.to_csv(os.path.join(args.output_dir, 'source_classification_report.csv'))
        
    except Exception as e:
        logger.warning(f"Error creating confusion matrix: {e}")
    
except Exception as e:
    logger.error(f"Error in post-processing: {e}")

logger.info("Label transfer completed successfully")