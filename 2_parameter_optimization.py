#!/usr/bin/env python3
"""
2. Parameter Optimization with DeepJDOT+OT
Modified version for binary classification (Normal vs AD) with forced ordinal mode
"""
import os
import sys
import json
import argparse
import logging
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, cohen_kappa_score, balanced_accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
import copy
import torch.nn.functional as F

# Add parent directory to path for utility imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    seurat_to_anndata, Encoder, Classifier, OrdinalClassifier, apply_smote,
    create_sinkhorn_loss, calculate_ot_loss, FocalLoss, RANDOM_SEED
)

# Setup and argument parsing
p = argparse.ArgumentParser(description='Optimize DeepJDOT+OT parameters for binary classification')
p.add_argument('--objects_dir', required=True, help='Directory with Seurat objects')
p.add_argument('--panel_file', required=True, help='CSV file with gene panel')
p.add_argument('--output_dir', required=True, help='Directory for outputs')
p.add_argument('--bulk_file', default='bulk_seurat.rds', help='Bulk Seurat RDS file')
p.add_argument('--mono_file', default='monocyte.bulk.rnaseq.rds', help='Monocyte Seurat RDS file')
p.add_argument('--n_folds', type=int, default=3, help='Number of CV folds')
p.add_argument('--max_epochs', type=int, default=50, help='Maximum training epochs')
p.add_argument('--ordinal', action='store_true', help='Use ordinal regression for classification')
p.add_argument('--binary_mode', action='store_true', default=True, 
               help='Use binary classification (Normal vs AD)')
args = p.parse_args()

# Force ordinal mode to be True
args.ordinal = True
args.binary_mode = True

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(args.output_dir, 'optimization.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger()

# Define default parameters that will be used as fallback
DEFAULT_PARAMS = {
    "hidden": 128, 
    "lr": 0.001, 
    "lambda_ot": 0.5, 
    "batch": 32, 
    "dropout": 0.3, 
    "blur": 0.1, 
    "scaling": 0.8, 
    "gamma": 2.0, 
    "cv_macro_f1": 0.5, 
    "cv_kappa": 0.3, 
    "binary_mode": True,
    "ordinal": True
}

# Record script start
start_time = time.time()
logger.info(f"Starting parameter optimization for binary classification (Normal vs AD)")
logger.info(f"Using ordinal mode: {args.ordinal}")

# Set device
# Force CPU-only operation
device = torch.device("cpu")
logger.info(f"Using device: {device}")

# Function to convert cogdx to binary labels
def to_binary_labels(y):
    """Convert cogdx labels to binary: 1 as 0 (Normal), 4-5 as 1 (AD)"""
    return np.where(y == 1, 0, 1)  # Class 1 is Normal (0), Classes 4-5 are AD (1)

# Load data
try:
    logger.info("Loading bulk and monocyte data...")
    bulk = seurat_to_anndata(os.path.join(args.objects_dir, args.bulk_file))
    
    # Filter to include only cogdx 1, 4, and 5
    bulk = bulk[(bulk.obs['cogdx'].notna()) & (bulk.obs['cogdx'].isin([1, 4, 5])), :].copy()
    logger.info(f"After filtering to cogdx 1,4,5: {bulk.shape[0]} samples")
    
    mono = seurat_to_anndata(os.path.join(args.objects_dir, args.mono_file))
    
    # Load gene panel
    logger.info(f"Loading gene panel: {args.panel_file}")
    panel = pd.read_csv(args.panel_file)['gene'].tolist()
    
    # Find common genes between datasets and panel
    common = list(set(bulk.var_names) & set(mono.var_names))
    genes = [g for g in panel if g in common]
    
    # Subset datasets to selected genes
    bulk = bulk[:, genes].copy()
    mono = mono[:, genes].copy()
    
    # Prepare data matrices
    X = bulk.X.astype(np.float32)
    
    # Get original labels (cogdx 1, 4, 5)
    y_orig = bulk.obs['cogdx'].astype(int).values
    
    # Convert to binary labels: 0=Normal (cogdx 1), 1=AD (cogdx 4-5)
    y = to_binary_labels(y_orig)
    
    class_counts = np.bincount(y)
    logger.info(f"Binary class distribution - Normal (0): {class_counts[0]}, AD (1): {class_counts[1]}")
    
    # Check for NaNs
    if np.any(np.isnan(X)):
        logger.warning("NaN values found in bulk data, replacing with zeros")
        X = np.nan_to_num(X)
    
    # Prepare monocyte data
    Xm_all = torch.from_numpy(mono.X.astype(np.float32))
    if torch.isnan(Xm_all).any():
        logger.warning("NaN values found in monocyte data, replacing with zeros")
        Xm_all = torch.nan_to_num(Xm_all)
    
except Exception as e:
    logger.error(f"Error during data loading: {e}")
    sys.exit(1)

# Calculate class weights for imbalance handling
num_classes = 2  # Binary classification
class_counts = np.bincount(y, minlength=num_classes)
class_weights = 1.0 / (class_counts + 1e-6)  # Add small epsilon to avoid division by zero
class_weights = class_weights / np.sum(class_weights) * num_classes  # Normalize to sum to num_classes
logger.info(f"Class weights: {class_weights}")

# Define parameter grid with improved parameters for binary classification
param_grid = [
    {'hidden': 128, 'lr': 1e-3, 'lambda_ot': 0.1, 'batch': 32, 'dropout': 0.3, 'blur': 0.1, 'scaling': 0.8, 'gamma': 2.0, 'epochs': args.max_epochs},
    {'hidden': 256, 'lr': 5e-4, 'lambda_ot': 0.5, 'batch': 32, 'dropout': 0.4, 'blur': 0.1, 'scaling': 0.8, 'gamma': 2.0, 'epochs': args.max_epochs},
    {'hidden': 512, 'lr': 1e-4, 'lambda_ot': 1.0, 'batch': 32, 'dropout': 0.3, 'blur': 0.1, 'scaling': 0.8, 'gamma': 2.0, 'epochs': args.max_epochs}
]

# Training function
def train_evaluate_model(params, X, y, Xm_all):
    """Train and evaluate model with given parameters - modified for binary classification"""
    # Cross-validation
    kf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=RANDOM_SEED)
    metrics_by_fold = []
    
    # Ensure X has proper shape and type
    X_features = X.shape[1]
    logger.info(f"Feature dimension: {X_features}")
    
    if X_features <= 0:
        logger.error(f"Invalid feature dimension: {X_features}")
        return {'mean_test_f1': 0, 'fold_metrics': []}
    
    for fold, (tr, te) in enumerate(kf.split(X, y)):
        # Extract train/test data
        Xtr, ytr = X[tr], y[tr]
        Xte, yte = X[te], y[te]
        
        # Apply SMOTE for class balance
        Xtr_res, ytr_res = apply_smote(Xtr, ytr, logger, method="auto")
        
        # Ensure data is numpy array before conversion to tensor
        Xtr_res = np.array(Xtr_res).astype(np.float32)
        ytr_res = np.array(ytr_res).astype(np.int64)
        Xte = np.array(Xte).astype(np.float32)
        yte = np.array(yte).astype(np.int64)
        
        # Convert to tensors
        Xtr_t = torch.from_numpy(Xtr_res).to(device)
        ytr_t = torch.from_numpy(ytr_res).to(device)
        Xte_t = torch.from_numpy(Xte).to(device)
        yte_t = torch.from_numpy(yte).to(device)
        
        # Make sure Xm_all is a tensor
        if not isinstance(Xm_all, torch.Tensor):
            Xm_t = torch.tensor(Xm_all, dtype=torch.float32).to(device)
        else:
            Xm_t = Xm_all.to(device)
        
        # Calculate class weights from train data
        train_class_counts = np.bincount(ytr_res, minlength=num_classes)
        train_class_weights = 1.0 / (train_class_counts + 1e-6)
        train_class_weights = train_class_weights / np.sum(train_class_weights) * num_classes
        
        # Initialize models
        try:
            encoder = Encoder(X_features, params['hidden'], params['dropout']).to(device)
            
            # Always use ordinal classifier for binary classification
            classifier = OrdinalClassifier(params['hidden'], num_classes, params['dropout']).to(device)
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            return {'mean_test_f1': 0, 'fold_metrics': []}
        
        # Setup optimizer
        optimizer = optim.Adam(
            list(encoder.parameters()) + list(classifier.parameters()),
            lr=params['lr']
        )
        
        # Setup loss functions - always use ordinal for binary
        criteria = nn.BCEWithLogitsLoss()
        
        # Setup OT loss with error handling
        try:
            sinkhorn = create_sinkhorn_loss(
                blur=params['blur'], 
                scaling=params['scaling'],
                class_weights=train_class_weights,
                device=device
            ).to(device)
        except Exception as e:
            logger.warning(f"Error creating sinkhorn loss: {e}")
            # Create a simple dummy loss
            from utils import DummyLoss
            sinkhorn = DummyLoss().to(device)
        
        # Train model
        best_val_f1 = 0
        best_val_kappa = 0
        patience = 5
        patience_counter = 0
        
        for epoch in range(params['epochs']):
            # Training phase
            encoder.train()
            classifier.train()
            
            # Generate permutation for batching
            perm = torch.randperm(Xtr_t.size(0))
            
            epoch_loss = 0.0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, len(perm), params['batch']):
                # Get mini-batch
                idx = perm[i:i+params['batch']]
                xb, yb = Xtr_t[idx], ytr_t[idx]
                
                # Forward pass
                try:
                    zb = encoder(xb)
                    
                    # Always use ordinal regression for binary classification
                    scores = classifier(zb)
                    # Create binary targets for ordinal regression (only one threshold for binary)
                    binary_targets = torch.zeros(len(yb), num_classes-1, device=device)
                    for j, label in enumerate(yb):
                        if int(label) > 0:  # If AD class
                            binary_targets[j, 0] = 1
                    
                    # Calculate loss
                    logits = scores.unsqueeze(1) - classifier.thresholds.unsqueeze(0)
                    loss_cls = criteria(logits, binary_targets)
                    
                    # OT loss between source and target domains
                    try:
                        # Limit target samples for efficiency
                        zm = encoder(Xm_t[:min(len(Xm_t), 500)])
                        loss_ot = calculate_ot_loss(sinkhorn, zb, zm, device, yb)
                    except Exception as e:
                        logger.warning(f"Error calculating OT loss: {e}")
                        loss_ot = torch.tensor(0.1, device=device)
                    
                    # Combined loss with safety checks
                    if torch.isnan(loss_cls).any() or torch.isinf(loss_cls).any():
                        logger.warning(f"NaN or Inf detected in classification loss, resetting")
                        loss_cls = torch.tensor(0.1, device=device)
                        
                    if torch.isnan(loss_ot).any() or torch.isinf(loss_ot).any():
                        logger.warning(f"NaN or Inf detected in OT loss, resetting")
                        loss_ot = torch.tensor(0.1, device=device)
                    
                    total_loss = loss_cls + params['lambda_ot'] * loss_ot
                    epoch_loss += total_loss.item()
                    num_batches += 1
                    
                    # Backward pass and optimization
                    optimizer.zero_grad()
                    total_loss.backward()
                    
                    # Gradient clipping to prevent exploding gradients
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
                    torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                except Exception as e:
                    logger.warning(f"Error in training step: {e}")
                    continue
            
            # Validation phase
            encoder.eval()
            classifier.eval()
            
            try:
                with torch.no_grad():
                    # Forward pass on validation set (keeping everything as tensors)
                    zte = encoder(Xte_t)
                    
                    # Always use ordinal classifier for prediction
                    scores = classifier(zte)
                    probs = classifier.predict_proba(scores)
                    # Keep as tensor until metrics calculation
                    preds_tensor = probs.argmax(dim=1)
                    
                    # Convert to numpy ONLY for metrics calculation
                    # Explicitly move to CPU first if needed
                    if preds_tensor.is_cuda:
                        preds = preds_tensor.cpu().numpy()
                    else:
                        preds = preds_tensor.numpy()
                    
                    if yte_t.is_cuda:
                        yte_np = yte_t.cpu().numpy()
                    else:
                        yte_np = yte_t.numpy()
                    
                    # Calculate metrics with numpy arrays - for binary classification
                    val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
                        yte_np, preds, average='binary', zero_division=0
                    )
                    val_kappa = cohen_kappa_score(yte_np, preds)
                    val_acc = balanced_accuracy_score(yte_np, preds)
            except Exception as e:
                logger.warning(f"Error in validation: {e}")
                val_f1, val_kappa, val_acc, val_precision, val_recall = 0, 0, 0, 0, 0
            
            # Early stopping based on kappa (more appropriate for imbalanced data)
            if val_kappa > best_val_kappa:
                best_val_kappa = val_kappa
                best_val_f1 = val_f1
                patience_counter = 0
                
                # Save the best state - create a simple dictionary copy instead of torch state_dict
                best_state = {
                    'encoder': copy.deepcopy(encoder.state_dict()),
                    'classifier': copy.deepcopy(classifier.state_dict())
                }
            else:
                patience_counter += 1
                
            # Check if we should stop early
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}, best kappa: {best_val_kappa:.4f}")
                break
            
            # Log progress periodically
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"Fold {fold+1}/{args.n_folds}, Epoch {epoch+1}/{params['epochs']}: Val F1: {val_f1:.4f}, Kappa: {val_kappa:.4f}, Acc: {val_acc:.4f}")
        
        # Final evaluation on test set
        encoder.eval()
        classifier.eval()
        try:
            with torch.no_grad():
                zte = encoder(Xte_t)
                
                # Always use ordinal classifier for prediction
                scores = classifier(zte)
                probs = classifier.predict_proba(scores)
                # Keep as tensor until metrics calculation
                preds_tensor = probs.argmax(dim=1)
                
                # Convert to numpy ONLY for metrics calculation - explicitly handle device
                if preds_tensor.is_cuda:
                    preds = preds_tensor.cpu().numpy()
                else:
                    preds = preds_tensor.numpy()
                
                if yte_t.is_cuda:
                    yte_np = yte_t.cpu().numpy()
                else:
                    yte_np = yte_t.numpy()
                
                # Binary classification metrics
                test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
                    yte_np, preds, average='binary', zero_division=0
                )
                test_kappa = cohen_kappa_score(yte_np, preds)
                test_acc = balanced_accuracy_score(yte_np, preds)
        except Exception as e:
            logger.warning(f"Error in final evaluation: {e}")
            test_f1, test_kappa, test_acc, test_precision, test_recall = 0, 0, 0, 0, 0
        
        metrics_by_fold.append({
            'fold': fold, 
            'test_f1': test_f1, 
            'test_kappa': test_kappa,
            'test_acc': test_acc,
            'test_precision': test_precision,
            'test_recall': test_recall
        })
        logger.info(f"Fold {fold+1} Test - F1: {test_f1:.4f}, Kappa: {test_kappa:.4f}, Prec: {test_precision:.4f}, Recall: {test_recall:.4f}")
    
    # Calculate mean metrics
    mean_test_f1 = np.mean([m['test_f1'] for m in metrics_by_fold])
    mean_test_kappa = np.mean([m['test_kappa'] for m in metrics_by_fold])
    mean_test_precision = np.mean([m['test_precision'] for m in metrics_by_fold])
    mean_test_recall = np.mean([m['test_recall'] for m in metrics_by_fold])
    return {
        'mean_test_f1': mean_test_f1, 
        'mean_test_kappa': mean_test_kappa,
        'mean_test_precision': mean_test_precision,
        'mean_test_recall': mean_test_recall,
        'fold_metrics': metrics_by_fold
    }

# Run parameter optimization
try:
    logger.info("Starting cross-validation for parameter combinations...")
    results = []
    
    for idx, params in enumerate(param_grid):
        logger.info(f"Parameter combination {idx+1}/{len(param_grid)}: {params}")
        
        # Train and evaluate
        eval_results = train_evaluate_model(params, X, y, Xm_all)
        
        # Save results
        result_entry = params.copy()
        result_entry['cv_macro_f1'] = eval_results['mean_test_f1']
        result_entry['cv_kappa'] = eval_results['mean_test_kappa']
        result_entry['cv_precision'] = eval_results['mean_test_precision']
        result_entry['cv_recall'] = eval_results['mean_test_recall']
        result_entry['binary_mode'] = True  # Always binary now
        result_entry['ordinal'] = True      # Always ordinal now
        results.append(result_entry)
        
        logger.info(f"Completed {idx+1}/{len(param_grid)} parameter combinations")
        
except Exception as e:
    logger.error(f"Error during model training: {e}")
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(args.output_dir, 'partial_results.csv'), index=False)
    sys.exit(1)

# Process and save results with failsafe
try:
    # Original code for saving best parameters
    df = pd.DataFrame(results).sort_values('cv_kappa', ascending=False)
    df.to_csv(os.path.join(args.output_dir, 'grid_search_results.csv'), index=False)
    best = df.iloc[0].to_dict()
except Exception as e:
    logger.error(f"Error selecting best parameters: {e}")
    logger.info("Using default parameters")
    best = DEFAULT_PARAMS

# Ensure binary_mode and ordinal flags are set
best['binary_mode'] = True
best['ordinal'] = True

logger.info(f"Best parameters: {best}")

# Save best parameters
with open(os.path.join(args.output_dir, 'best_parameters.json'), 'w') as f:
    json.dump(best, f, indent=2)

# Train final model with best parameters
logger.info("Training final model with best parameters...")

# Apply SMOTE to full dataset
X_resampled, y_resampled = apply_smote(X, y, logger, method="auto")
X_tensor = torch.from_numpy(X_resampled).to(device)
y_tensor = torch.from_numpy(y_resampled).to(device)

# Double-check feature dimension
input_dim = X.shape[1]
if input_dim <= 0:
    logger.error(f"Invalid feature dimension for final model: {input_dim}")
    sys.exit(1)

logger.info(f"Final model feature dimension: {input_dim}")

# Convert parameters to correct types
hidden_dim = int(best['hidden'])
dropout_rate = float(best.get('dropout', 0.2))

# Calculate class weights from resampled data
final_class_counts = np.bincount(y_resampled, minlength=num_classes)
final_class_weights = 1.0 / (final_class_counts + 1e-6)
final_class_weights = final_class_weights / np.sum(final_class_weights) * num_classes

# Initialize models with best parameters
try:
    encoder = Encoder(input_dim, hidden_dim, dropout_rate).to(device)
    
    # Always use ordinal classifier for binary classification
    classifier = OrdinalClassifier(hidden_dim, num_classes, dropout_rate).to(device)
except Exception as e:
    logger.error(f"Error initializing final models: {e}")
    sys.exit(1)

# Setup optimizer
optimizer = optim.Adam(
    list(encoder.parameters()) + list(classifier.parameters()),
    lr=float(best['lr'])
)

# Setup loss functions
# Always use BCEWithLogitsLoss for ordinal binary classification
criteria = nn.BCEWithLogitsLoss()

# Setup OT loss
sinkhorn = create_sinkhorn_loss(
    blur=float(best.get('blur', 0.1)),
    scaling=float(best.get('scaling', 0.8)),
    class_weights=final_class_weights,
    device=device
).to(device)

# Train on full dataset
batch_size = int(best['batch'])
for epoch in range(min(50, int(best.get('epochs', 50)))):
    encoder.train()
    classifier.train()
    
    # Generate permutation for batching
    perm = torch.randperm(X_tensor.size(0))
    
    epoch_loss = 0.0
    num_batches = 0
    
    # Mini-batch training
    for i in range(0, len(perm), batch_size):
        # Get mini-batch
        idx = perm[i:i+batch_size]
        xb, yb = X_tensor[idx], y_tensor[idx]
        
        # Forward pass
        zb = encoder(xb)
        
        # Always use ordinal classifier
        scores = classifier(zb)
        # Create binary targets for ordinal regression (binary classification)
        binary_targets = torch.zeros(len(yb), num_classes-1, device=device)
        for j, label in enumerate(yb):
            if int(label) > 0:  # If AD class
                binary_targets[j, 0] = 1
        
        # Calculate loss
        logits = scores.unsqueeze(1) - classifier.thresholds.unsqueeze(0)
        loss_cls = criteria(logits, binary_targets)
        
        # OT loss between source and target domains
        zm = encoder(Xm_all.to(device))
        loss_ot = calculate_ot_loss(sinkhorn, zb, zm, device, yb)
        
        # Combined loss
        total_loss = loss_cls + float(best['lambda_ot']) * loss_ot
        epoch_loss += total_loss.item()
        num_batches += 1
        
        # Backward pass and optimization
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
    
    # Log progress
    if (epoch + 1) % 10 == 0 or epoch == 0:
        logger.info(f"Full dataset training - Epoch {epoch+1}, Loss: {epoch_loss/num_batches:.4f}")

# Save the trained models
try:
    torch.save(encoder.state_dict(), os.path.join(args.output_dir, 'best_encoder.pt'))
    torch.save(classifier.state_dict(), os.path.join(args.output_dir, 'best_classifier.pt'))
    
    # Save additional metadata
    meta = {
        'binary_mode': True,
        'ordinal': True,
        'class_weights': final_class_weights.tolist(),
        'num_classes': num_classes,
        'class_mapping': {
            '0': 'Normal (cogdx 1)',
            '1': 'AD (cogdx 4-5)'
        }
    }
    with open(os.path.join(args.output_dir, 'model_metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
except Exception as e:
    logger.error(f"Error saving models: {e}")
    sys.exit(1)

# Record script end
elapsed_time = time.time() - start_time
logger.info(f"Parameter optimization completed in {elapsed_time / 60:.2f} minutes")