#!/usr/bin/env python3
"""
Shared utility functions for DeepJDOT + OT label transfer workflow.
Contains common functionality used across multiple scripts.
"""
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import anndata
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, numpy2ri
from rpy2.robjects.conversion import localconverter
from geomloss import SamplesLoss
from collections import Counter
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE

# Ensure deterministic behavior
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- Helper: Seurat → AnnData conversion ---
def seurat_to_anndata(path, normalize=True, min_genes=200, min_cells=3):
    """Convert Seurat object to AnnData with quality filtering"""
    # Initialize R interface
    pandas2ri.activate()
    numpy2ri.activate()
    ro.r(f'seurat <- readRDS("{path}")')
    
    # Get data
    ro.r('cts <- as.matrix(GetAssayData(seurat, layer="counts"))')
    ro.r('md <- seurat@meta.data')
    with localconverter(ro.default_converter + pandas2ri.converter):
        meta = ro.r('md')
    cells = list(ro.r('colnames(seurat)'))
    genes = list(ro.r('rownames(cts)'))
    counts = np.array(ro.r('cts'))
    
    # Create AnnData
    ad = anndata.AnnData(X=counts.T)
    meta.index = cells
    ad.obs = meta
    ad.var_names = genes
    
    # Filter low-quality cells and genes
    ad = ad[ad.X.sum(axis=1) > min_genes, :].copy()
    ad = ad[:, ad.X.sum(axis=0) > min_cells].copy()
    
    # Log-normalize if requested
    if normalize:
        # Normalize counts per cell to target_sum
        ad.X = ad.X.astype(np.float32)
        counts_per_cell = ad.X.sum(axis=1)
        ad.X = ad.X / counts_per_cell[:, np.newaxis] * 1e6
        # Logarithmize
        ad.X = np.log1p(ad.X)
    
    return ad

# --- Neural Network Models ---
class Encoder(nn.Module):
    """Encoder with batch normalization and dropout"""
    def __init__(self, input_dim, hidden_dim, dropout_rate=0.2):
        super().__init__()
        # Ensure proper types for dimensions
        input_dim = int(input_dim)
        hidden_dim = int(hidden_dim)
        
        # Validate dimensions
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError(f"Invalid dimensions: input_dim={input_dim}, hidden_dim={hidden_dim}")
        
        # More complex encoder architecture
        self.layer1 = nn.Linear(input_dim, hidden_dim * 2)
        self.bn1 = nn.BatchNorm1d(hidden_dim * 2)
        self.layer2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        # Handle potential NaN values
        x = torch.nan_to_num(x)
        
        # First layer
        out = self.layer1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        out = self.dropout(out)
        
        # Second layer
        out = self.layer2(out)
        out = self.bn2(out)
        out = torch.relu(out)
        out = self.dropout(out)
        
        return out

class Classifier(nn.Module):
    """Enhanced classifier with class weighting capability"""
    def __init__(self, hidden_dim, n_classes, dropout_rate=0.2):
        super().__init__()
        # Ensure proper types for dimensions
        hidden_dim = int(hidden_dim)
        n_classes = int(n_classes)
        
        # Validate dimensions
        if hidden_dim <= 0 or n_classes <= 0:
            raise ValueError(f"Invalid dimensions: hidden_dim={hidden_dim}, n_classes={n_classes}")
            
        # Hidden layer for better feature extraction
        self.hidden = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim // 2, n_classes)
        self.dropout2 = nn.Dropout(dropout_rate / 2)  # Less dropout at final layer
        
    def forward(self, z):
        z = torch.nan_to_num(z)  # Handle potential NaN values
        
        # Hidden layer
        z = self.hidden(z)
        z = self.bn(z)
        z = torch.relu(z)
        z = self.dropout1(z)
        
        # Output layer
        z = self.dropout2(z)
        return self.fc(z)

class OrdinalClassifier(nn.Module):
    """Ordinal classifier for naturally ordered categories, optimized for binary classification"""
    def __init__(self, hidden_dim, n_classes, dropout_rate=0.2):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        
        # Force n_classes to be 2 for binary classification
        self.n_classes = 2
        
        # Feature extractor
        self.hidden = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Score predictor
        self.fc = nn.Linear(hidden_dim // 2, 1)
        self.dropout2 = nn.Dropout(dropout_rate / 2)
        
        # One less threshold than the number of classes (just one threshold for binary)
        self.thresholds = nn.Parameter(torch.tensor([0.0]))  # Initialize at 0
        
    def forward(self, z):
        z = torch.nan_to_num(z)
        
        # Feature extraction
        z = self.hidden(z)
        z = self.bn(z)
        z = torch.relu(z)
        z = self.dropout1(z)
        
        # Score prediction
        z = self.dropout2(z)
        score = self.fc(z).squeeze(-1)
        return score
    
    def predict_proba(self, score):
        """Convert scores to probabilities using thresholds - optimized for binary"""
        # For binary, we just need one sigmoid
        class0_probs = torch.sigmoid(-score + self.thresholds[0])
        class1_probs = 1 - class0_probs
        
        return torch.stack([class0_probs, class1_probs], dim=1)
    
    def ordinal_loss(self, score, target):
        """Calculate ordinal regression loss - simplified for binary"""
        # Create binary targets for the single threshold
        batch_size = target.size(0)
        binary_targets = torch.zeros(batch_size, 1, device=target.device)
        
        # If target is 1 (AD), then the threshold should be crossed (1)
        # If target is 0 (Normal), then the threshold should not be crossed (0)
        binary_targets = target.float().unsqueeze(1)
        
        # Calculate binary cross entropy for the threshold
        logits = score.unsqueeze(1) - self.thresholds.unsqueeze(0)
        loss = F.binary_cross_entropy_with_logits(logits, binary_targets)
        return loss

# --- Enhanced Optimal Transport Loss ---
# In utils.py
class ClassWeightedOTLoss(nn.Module):
    """OT Loss with class weights - robust implementation"""
    def __init__(self, device, blur=0.1, scaling=0.8, class_weights=None):
        super().__init__()
        self.device = device
        # Standard SamplesLoss without weights parameter
        try:
            self.sinkhorn = SamplesLoss(
                "sinkhorn", p=2, blur=blur, scaling=scaling
            ).to(device)
        except Exception as e:
            logging.warning(f"Error creating SamplesLoss: {e}")
            # Fallback to simple parameters
            self.sinkhorn = SamplesLoss(
                "sinkhorn", p=2, blur=0.05, scaling=0.9
            ).to(device)
        
        # Store class weights as tensor if provided
        if class_weights is not None:
            try:
                if isinstance(class_weights, torch.Tensor):
                    self.class_weights = class_weights.to(device)
                else:
                    self.class_weights = torch.tensor(class_weights, 
                                                    dtype=torch.float32, 
                                                    device=device)
            except Exception as e:
                logging.warning(f"Error converting class weights to tensor: {e}")
                self.class_weights = None
        else:
            self.class_weights = None
    
    def forward(self, source_embed, target_embed, source_labels=None):
        try:
            # Safety check for NaN values
            source_embed = torch.nan_to_num(source_embed)
            target_embed = torch.nan_to_num(target_embed)
            
            # First compute the standard OT loss
            base_loss = self.sinkhorn(source_embed, target_embed)
            
            # Apply class weighting as a post-processing step
            if source_labels is not None and self.class_weights is not None:
                try:
                    # Get weight for each sample based on its class
                    # First ensure source_labels is a tensor on the correct device
                    if not isinstance(source_labels, torch.Tensor):
                        source_labels_tensor = torch.tensor(source_labels, 
                                                          device=self.device, 
                                                          dtype=torch.long)
                    elif source_labels.device != self.device:
                        source_labels_tensor = source_labels.to(self.device)
                    else:
                        source_labels_tensor = source_labels
                    
                    # Clamp indices to valid range (prevent index out of bounds)
                    source_labels_tensor = torch.clamp(
                        source_labels_tensor, 
                        0, 
                        len(self.class_weights) - 1
                    )
                    
                    # Get weights for each sample
                    weight_factors = self.class_weights[source_labels_tensor]
                    
                    # Scale the loss by the mean weight factor
                    return base_loss * weight_factors.mean()
                except Exception as e:
                    logging.warning(f"Error applying class weights: {e}")
                    return base_loss
            return base_loss
        except Exception as e:
            logging.warning(f"Forward pass error in ClassWeightedOTLoss: {e}")
            # Return a small constant tensor as fallback
            return torch.tensor(0.1, device=self.device)

# --- SMOTE for class balancing ---
def apply_smote(X, y, logger, method="auto"):
    """Apply SMOTE with error handling and multiple variants"""
    from collections import Counter
    import numpy as np
    
    # Ensure inputs are numpy arrays
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
        
    counts = Counter(y)
    valid_classes = [c for c in counts.keys() if counts[c] > 1]
    
    if len(valid_classes) < 2:
        logger.warning("Not enough valid classes for SMOTE, returning original data")
        return X, y
    
    # Calculate min samples and k neighbors
    min_samps = min(counts[c] for c in valid_classes)
    k_neigh = min(5, max(min_samps-1, 1))
    
    try:
        # Choose oversampling method based on input
        if method == "auto":
            # Choose based on class distribution
            if min_samps >= 5:
                method = "borderline"
            else:
                method = "regular"
        
        from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
        
        if method == "borderline" and min_samps >= 5:
            logger.info("Using BorderlineSMOTE for oversampling")
            oversample = BorderlineSMOTE(k_neighbors=k_neigh, random_state=42)
        elif method == "adasyn" and min_samps >= 5:
            logger.info("Using ADASYN for oversampling")
            oversample = ADASYN(n_neighbors=k_neigh, random_state=42)
        else:
            logger.info(f"Using regular SMOTE with k_neighbors={k_neigh}")
            oversample = SMOTE(k_neighbors=k_neigh, random_state=42)
            
        X_resampled, y_resampled = oversample.fit_resample(X, y)
        logger.info(f"Resampled class distribution: {Counter(y_resampled)}")
        
        # Ensure outputs are numpy arrays
        return np.array(X_resampled), np.array(y_resampled)
    except Exception as e:
        logger.warning(f"SMOTE failed: {e}, using original data")
        return X, y

# --- Optimal Transport utilities ---
def create_sinkhorn_loss(blur=0.1, scaling=0.8, class_weights=None, device=None):
    """Create Sinkhorn loss with error handling"""
    try:
        if class_weights is not None and device is not None:
            return ClassWeightedOTLoss(device, blur, scaling, class_weights)
        return SamplesLoss(
            "sinkhorn",
            p=2,
            blur=blur,
            scaling=scaling
        )
    except Exception as e:
        logging.warning(f"Error creating Sinkhorn loss: {e}")
        logging.warning("Falling back to default parameters")
        return SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.9)

def calculate_ot_loss(sinkhorn, zb, zm, device, labels=None):
    """Calculate OT loss with fallback"""
    try:
        # Ensure no NaN values
        zb = torch.nan_to_num(zb)
        zm = torch.nan_to_num(zm)
        
        if isinstance(sinkhorn, ClassWeightedOTLoss) and labels is not None:
            return sinkhorn(zb, zm, labels)
        else:
            return sinkhorn(zb, zm)
    except Exception as e:
        logging.warning(f"OT loss failed: {e}")
        # Fallback: use a simple SamplesLoss without weights
        try:
            simple_sinkhorn = SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.9).to(device)
            subset_size = min(zb.size(0), zm.size(0), 32)
            zb_subset = zb[:subset_size]
            zm_subset = zm[:subset_size]
            return simple_sinkhorn(zb_subset, zm_subset)
        except Exception as ex:
            logging.warning(f"OT fallback failed too: {ex}, returning zero loss")
            return torch.tensor(0.0, device=device)

# --- Focal Loss ---
class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        
    def forward(self, input, target):
        ce_loss = F.cross_entropy(input, target, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# --- Early stopping ---
class EarlyStopping:
    """Early stopping handler based on validation metrics"""
    def __init__(self, patience=5, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0
        self.best_state = None
    
    def __call__(self, score, state_dict=None, epoch=0):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            if state_dict is not None:
                # Properly handle the state dict - make a deep copy
                self.best_state = self._deep_copy_state_dict(state_dict)
            return False
        
        if self.mode == 'min':
            delta = self.best_score - score
            improved = score < self.best_score
        else:
            delta = score - self.best_score
            improved = score > self.best_score
            
        if improved and abs(delta) > self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            if state_dict is not None:
                # Properly handle the state dict - make a deep copy
                self.best_state = self._deep_copy_state_dict(state_dict)
            self.counter = 0
        else:
            self.counter += 1
            
        return self.counter >= self.patience
    
    def _deep_copy_state_dict(self, state_dict):
        """Safely deep-copy a state dict that might contain tensors or numpy arrays"""
        import torch
        import numpy as np
        import copy
        
        if not state_dict:
            return None
            
        result = {}
        
        for k, tensor_dict in state_dict.items():
            result[k] = {}
            for tensor_key, tensor_val in tensor_dict.items():
                if isinstance(tensor_val, torch.Tensor):
                    # Handle PyTorch tensors
                    result[k][tensor_key] = tensor_val.cpu().clone().detach()
                elif isinstance(tensor_val, np.ndarray):
                    # Handle NumPy arrays
                    result[k][tensor_key] = tensor_val.copy()
                else:
                    # Handle other types
                    result[k][tensor_key] = copy.deepcopy(tensor_val)
                    
        return result

        
# --- Ensemble Model ---
class EnsemblePredictor:
    """Combine multiple models for prediction"""
    def __init__(self, nn_model, sklearn_models=None):
        self.nn_model = nn_model
        self.sklearn_models = sklearn_models or []
        
    def predict_proba(self, x, embeddings=None):
        """Generate probabilities from multiple models"""
        # Neural network probabilities
        nn_probs = self.nn_model(torch.from_numpy(x).float()).softmax(dim=1).detach().numpy()
        
        all_probs = [nn_probs]
        
        # Add sklearn model probabilities
        if embeddings is not None and self.sklearn_models:
            for model in self.sklearn_models:
                sk_probs = model.predict_proba(embeddings)
                all_probs.append(sk_probs)
        
        # Average all probabilities
        avg_probs = np.mean(all_probs, axis=0)
        return avg_probs
    
    def predict(self, x, embeddings=None):
        """Generate class predictions"""
        probs = self.predict_proba(x, embeddings)
        return np.argmax(probs, axis=1)
        
class DummyLoss(nn.Module):
    """Fallback when all else fails"""
    def __init__(self):
        super().__init__()
    
    def forward(self, x, y):
        # Return a small constant tensor on the same device as input
        return torch.tensor(0.1, device=x.device if hasattr(x, 'device') else 'cpu')