#!/usr/bin/env python3
"""
5. Compare Panel Results
Modified for binary classification (Normal vs AD) with LASSO support
"""
import os
import sys
import re
import json
import argparse
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import glob
import warnings

# Suppress FutureWarnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Set up command-line arguments
parser = argparse.ArgumentParser(
    description='Compare binary label transfer results across gene panels'
)
parser.add_argument(
    '--metrics_files', required=True,
    help='Comma-separated list of transfer_metrics.json files'
)
parser.add_argument(
    '--output_dir', required=True,
    help='Directory to write comparison outputs'
)
parser.add_argument(
    '--panel_info', default=None,
    help='Path to panel_metadata.json with additional panel information (optional)'
)
parser.add_argument(
    '--binary_weights', default="0.15,0.35,0.5",
    help='Comma-separated weights for binary_accuracy,binary_f1,binary_kappa (default: 0.15,0.35,0.5)'
)
args = parser.parse_args()

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(args.output_dir, 'comparison.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger()

# Record start time
start_time = datetime.now()
logger.info(f"Starting panel comparison for binary classification: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

# Parse binary metric weights
try:
    binary_weights = [float(w) for w in args.binary_weights.split(',')]
    if len(binary_weights) != 3 or abs(sum(binary_weights) - 1.0) > 0.01:
        logger.warning("Binary weights should be 3 values that sum to 1.0, normalizing...")
        binary_weights = [w / sum(binary_weights) for w in binary_weights]
except Exception:
    binary_weights = [0.15, 0.35, 0.5]  # Default weights - prioritizing kappa
logger.info(f"Using binary metric weights: {binary_weights}")

# Gather file paths
files = [f.strip() for f in args.metrics_files.split(',') if f.strip()]
if not files:
    logger.error("No metrics files provided")
    sys.exit(1)

logger.info(f"Processing {len(files)} metrics files")

# Function to extract panel info from path
def extract_panel_info(filepath):
    """Extract panel size and method from filepath"""
    pattern1 = r"top_([0-9]+)_([a-zA-Z]+)"
    match1 = re.search(pattern1, filepath)
    
    pattern2 = r"panel_([0-9]+)"
    match2 = re.search(pattern2, filepath)
    
    pattern3 = r"\/([0-9]+)\/"
    match3 = re.search(pattern3, filepath)
    
    if match1:
        return int(match1.group(1)), match1.group(2)
    elif match2:
        return int(match2.group(1)), None
    elif match3:
        return int(match3.group(1)), None
    else:
        return None, None

# Get consistent color and marker for each method
def get_method_color_and_marker(method):
    """Get consistent color and marker for each method"""
    color_map = {
        'combined': 'steelblue',
        'limma': 'darkorange',
        'randomforest': 'forestgreen',
        'ttest': 'crimson',
        'variance': 'mediumpurple',
        'lasso': 'darkturquoise'  # Add LASSO with distinctive color
    }
    
    marker_map = {
        'combined': 'o',
        'limma': 's',
        'randomforest': '^',
        'ttest': 'D',
        'variance': 'v',
        'lasso': 'P'  # Pentagon marker for LASSO
    }
    
    return color_map.get(method, 'gray'), marker_map.get(method, 'o')

# Process metrics files
rows = []
for fn in files:
    if not os.path.exists(fn):
        logger.warning(f"File does not exist: {fn}")
        continue
        
    # Extract panel info from path
    panel_size, panel_method = extract_panel_info(fn)
    
    # Load metrics JSON
    try:
        with open(fn, 'r') as f:
            metrics_data = json.load(f)
    except Exception as e:
        logger.error(f"Error loading {fn}: {e}")
        continue
        
    # Use panel_size from JSON if not found in path
    if panel_size is None and 'panel_size' in metrics_data:
        panel_size = metrics_data.get('panel_size')
        
    # Skip if we still don't have panel size
    if panel_size is None:
        logger.warning(f"Could not determine panel size for {fn}")
        continue
    
    # Extract binary metrics
    binary_accuracy = metrics_data.get('binary_accuracy')
    binary_f1 = metrics_data.get('binary_f1')
    binary_kappa = metrics_data.get('binary_kappa')
    binary_precision = metrics_data.get('binary_precision')
    binary_recall = metrics_data.get('binary_recall')
    binary_auc = metrics_data.get('binary_auc')
    
    # Verify this is binary classification
    is_binary = True  # We're only expecting binary metrics now
    
    # Calculate weighted score for binary classification
    binary_weighted_score = 0
    if binary_accuracy is not None:
        binary_weighted_score = (
            binary_weights[0] * (binary_accuracy or 0) +
            binary_weights[1] * 100 * (binary_f1 or 0) +
            binary_weights[2] * 100 * (binary_kappa or 0)
        )
    
    # Build a row
    row = {
        'panel_size': panel_size,
        'panel_method': panel_method,
        'file_path': fn,
        'binary_mode': is_binary,
    }
    
    # Add binary metrics if available
    if binary_accuracy is not None:
        row['binary_accuracy'] = binary_accuracy
        row['binary_f1'] = binary_f1
        row['binary_kappa'] = binary_kappa
        row['binary_precision'] = binary_precision
        row['binary_recall'] = binary_recall
        row['binary_auc'] = binary_auc
        row['binary_weighted_score'] = binary_weighted_score
    
    rows.append(row)
    logger.info(f"Processed {fn}: panel_size={panel_size}, panel_method={panel_method}")

# Check if we got any valid data
if not rows:
    logger.error("No valid metrics data found in provided files")
    sys.exit(1)

# Create DataFrame
df = pd.DataFrame(rows)
logger.info(f"Created DataFrame with {len(df)} rows")

# Check if we have binary metrics available
has_binary_metrics = 'binary_accuracy' in df.columns and df['binary_accuracy'].notna().any()
logger.info(f"Binary metrics available: {has_binary_metrics}")

# Check if all panels have extremely low kappa scores (indicating issues)
if has_binary_metrics and df['binary_kappa'].max() < 0.1:
    logger.warning("All panels have very low kappa scores (<0.1). Possible issues with label transfer.")
    
    # Identify panels with best distribution
    pred_counts = []
    for idx, row in df.iterrows():
        transfer_dir = os.path.dirname(row['file_path'])
        summary_file = os.path.join(transfer_dir, 'binary_prediction_distribution.csv')
        
        if os.path.exists(summary_file):
            try:
                pred_df = pd.read_csv(summary_file)
                # Calculate entropy of distribution
                probs = pred_df['percentage'] / 100
                entropy = -np.sum(probs * np.log(probs + 1e-10)) / np.log(len(probs))
                pred_counts.append({
                    'panel_size': row['panel_size'],
                    'panel_method': row['panel_method'],
                    'entropy': entropy,
                    'class_count': len(pred_df),
                    'classes_with_samples': np.sum(pred_df['count'] > 0)
                })
            except Exception as e:
                logger.warning(f"Error processing {summary_file}: {e}")
    
    if pred_counts:
        pred_df = pd.DataFrame(pred_counts)
        logger.warning("Analyzing prediction distributions due to low kappa scores:")
        logger.warning("\n" + str(pred_df))
        
        # Add recommendation to use panels with better distribution
        pred_df_filtered = pred_df[pred_df['classes_with_samples'] > 1]
        if not pred_df_filtered.empty:
            best_dist = pred_df_filtered.sort_values('entropy', ascending=False).iloc[0]
            logger.warning(f"Recommended panel based on class distribution: {best_dist['panel_size']} genes, {best_dist['panel_method']} method")

# Rank by binary metrics if available
if has_binary_metrics:
    df_by_binary_kappa = df.sort_values('binary_kappa', ascending=False)
    df_by_binary_f1 = df.sort_values('binary_f1', ascending=False)
    df_by_binary_weighted = df.sort_values('binary_weighted_score', ascending=False)

# Sort by panel_size
df = df.sort_values(['panel_method', 'panel_size'])

# Save summary CSV for binary metrics
if has_binary_metrics:
    binary_cols = ['panel_size', 'panel_method', 'binary_accuracy', 'binary_precision', 
                  'binary_recall', 'binary_f1', 'binary_kappa', 'binary_auc', 
                  'binary_weighted_score']
    binary_cols = [col for col in binary_cols if col in df.columns]
    df[binary_cols].to_csv(os.path.join(args.output_dir, 'binary_metrics_summary.csv'), index=False)
    logger.info("Saved binary_metrics_summary.csv")

# Identify best panel configurations - binary
if has_binary_metrics:
    best_binary_idx = df['binary_weighted_score'].idxmax()
    best_binary = df.loc[best_binary_idx]
    
    best_binary_kappa_idx = df['binary_kappa'].idxmax()
    best_binary_kappa = df.loc[best_binary_kappa_idx]

# --- Visualizations ---
logger.info("Creating visualizations")

# Set plot style
try:
    # For newer seaborn versions (0.12.0+)
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        # For older seaborn versions
        plt.style.use('seaborn')
    except:
        # Fallback to default style
        pass

# --- Plot 1: Binary Performance Metrics by Panel Size ---
if has_binary_metrics:
    plt.figure(figsize=(12, 8))
    
    binary_metrics_to_plot = [
        ('binary_accuracy', 'Binary Accuracy (%)', 1.0),
        ('binary_precision', 'Binary Precision', 100),
        ('binary_recall', 'Binary Recall', 100),
        ('binary_f1', 'Binary F1 Score', 100)
    ]
    
    # Check if we have multiple methods
    has_multiple_methods = df['panel_method'].nunique() > 1
    
    for i, (metric, label, scale) in enumerate(binary_metrics_to_plot):
        plt.subplot(2, 2, i+1)
        
        if has_multiple_methods:
            for method in sorted(df['panel_method'].unique()):
                if method and not pd.isna(method):
                    method_df = df[df['panel_method'] == method]
                    if metric in method_df.columns:
                        # Get consistent color and marker for this method
                        color, marker = get_method_color_and_marker(method)
                        plt.plot(
                            method_df['panel_size'], 
                            method_df[metric] * scale, 
                            marker=marker,
                            color=color,
                            label=method,
                            alpha=0.8
                        )
        else:
            plt.plot(
                df['panel_size'], 
                df[metric] * scale, 
                marker='o', 
                color='steelblue',
                alpha=0.8
            )
        
        plt.xlabel('Panel Size (genes)')
        plt.ylabel(label)
        plt.title(f"{label} by Panel Size")
        
        if has_multiple_methods:
            plt.legend(title="Method", loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'binary_metrics_comparison.png'))
    
    # --- Plot 2: Binary Weighted Score and Kappa ---
    plt.figure(figsize=(12, 6))
    
    # Binary Kappa plot
    plt.subplot(1, 2, 1)
    if has_multiple_methods:
        for method in sorted(df['panel_method'].unique()):
            if method and not pd.isna(method):
                method_df = df[df['panel_method'] == method]
                # Get consistent color and marker for this method
                color, marker = get_method_color_and_marker(method)
                plt.plot(
                    method_df['panel_size'], 
                    method_df['binary_kappa'] * 100, 
                    marker=marker, 
                    color=color,
                    label=method,
                    alpha=0.8
                )
    else:
        plt.plot(
            df['panel_size'], 
            df['binary_kappa'] * 100, 
            marker='o', 
            color='steelblue',
            alpha=0.8
        )
    
    plt.xlabel('Panel Size (genes)')
    plt.ylabel("Binary Cohen's Kappa")
    plt.title("Binary Cohen's Kappa by Panel Size")
    
    if has_multiple_methods:
        plt.legend(title="Method", loc='best')
    
    # Binary Weighted Score plot
    plt.subplot(1, 2, 2)
    if has_multiple_methods:
        for method in sorted(df['panel_method'].unique()):
            if method and not pd.isna(method):
                method_df = df[df['panel_method'] == method]
                # Get consistent color and marker for this method
                color, marker = get_method_color_and_marker(method)
                plt.plot(
                    method_df['panel_size'], 
                    method_df['binary_weighted_score'], 
                    marker=marker,
                    color=color,
                    label=method,
                    alpha=0.8
                )
    else:
        plt.plot(
            df['panel_size'], 
            df['binary_weighted_score'], 
            marker='o', 
            color='steelblue',
            alpha=0.8
        )
    
    # Add best binary marker
    plt.scatter(
        best_binary['panel_size'], 
        best_binary['binary_weighted_score'],
        s=150, marker='*', color='red', 
        zorder=10, label=f"Best Binary ({int(best_binary['panel_size'])} genes)"
    )
    
    plt.xlabel('Panel Size (genes)')
    plt.ylabel('Binary Weighted Score')
    plt.title('Binary Weighted Score by Panel Size')
    
    if has_multiple_methods:
        plt.legend(title="Method", loc='best')
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'binary_weighted_comparison.png'))
    
    # --- Plot 3: ROC AUC Comparison ---
    if 'binary_auc' in df.columns and df['binary_auc'].notna().any():
        plt.figure(figsize=(10, 6))
        
        if has_multiple_methods:
            for method in sorted(df['panel_method'].unique()):
                if method and not pd.isna(method):
                    method_df = df[df['panel_method'] == method]
                    if 'binary_auc' in method_df.columns:
                        # Get consistent color and marker for this method
                        color, marker = get_method_color_and_marker(method)
                        plt.plot(
                            method_df['panel_size'], 
                            method_df['binary_auc'] * 100, 
                            marker=marker,
                            color=color,
                            label=method,
                            alpha=0.8
                        )
        else:
            plt.plot(
                df['panel_size'], 
                df['binary_auc'] * 100, 
                marker='o', 
                color='steelblue',
                alpha=0.8
            )
        
        plt.xlabel('Panel Size (genes)')
        plt.ylabel('ROC AUC (%)')
        plt.title('ROC AUC by Panel Size')
        
        if has_multiple_methods:
            plt.legend(title="Method", loc='best')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'binary_auc_comparison.png'))

# Write recommendation summary
logger.info("Creating recommendation summary")

with open(os.path.join(args.output_dir, 'panel_size_recommendation.txt'), 'w') as f:
    f.write('GENE PANEL SIZE RECOMMENDATION FOR BINARY CLASSIFICATION\n')
    f.write('===================================================\n\n')
    f.write(f'Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n')
    
    # Binary recommendation if available
    if has_binary_metrics:
        f.write(f'Best panel configuration for binary classification (Normal vs AD):\n')
        f.write(f'  - Size: {int(best_binary["panel_size"])} genes\n')
        if best_binary['panel_method'] and not pd.isna(best_binary['panel_method']):
            f.write(f'  - Method: {best_binary["panel_method"]}\n')
        f.write(f'  - Binary weighted score: {best_binary["binary_weighted_score"]:.2f}\n')
        f.write(f'  - Binary accuracy: {best_binary["binary_accuracy"]:.2f}%\n')
        f.write(f'  - Binary F1: {best_binary["binary_f1"]:.3f}\n')
        f.write(f'  - Binary Kappa: {best_binary["binary_kappa"]:.3f}\n')
        if 'binary_auc' in best_binary and not pd.isna(best_binary['binary_auc']):
            f.write(f'  - ROC AUC: {best_binary["binary_auc"]:.3f}\n')
        f.write('\n')
    
    if has_binary_metrics and best_binary_kappa_idx != best_binary_idx:
        f.write(f'Best panel for Binary Cohen\'s Kappa:\n')
        f.write(f'  - Size: {int(best_binary_kappa["panel_size"])} genes\n')
        if best_binary_kappa['panel_method'] and not pd.isna(best_binary_kappa['panel_method']):
            f.write(f'  - Method: {best_binary_kappa["panel_method"]}\n')
        f.write(f'  - Binary Cohen\'s Kappa: {best_binary_kappa["binary_kappa"]:.3f}\n')
        f.write(f'  - Binary F1: {best_binary_kappa["binary_f1"]:.3f}\n')
        f.write(f'  - Binary accuracy: {best_binary_kappa["binary_accuracy"]:.2f}%\n\n')
    
    # Recommendations
    f.write('\nRecommendation basis:\n')
    f.write(f'  Binary weighted performance score using:\n')
    f.write(f'  - Binary Accuracy: {binary_weights[0]*100:.0f}% weight\n')
    f.write(f'  - Binary F1 Score: {binary_weights[1]*100:.0f}% weight\n')
    f.write(f'  - Binary Cohen\'s Kappa: {binary_weights[2]*100:.0f}% weight\n\n')
    
    # Add extra notes if kappa scores are very low
    if has_binary_metrics and df['binary_kappa'].max() < 0.1:
        f.write('\nIMPORTANT NOTE:\n')
        f.write('  All panel configurations have very low kappa scores (<0.1), indicating\n')
        f.write('  potential issues with binary label transfer. Consider exploring different\n')
        f.write('  approaches or feature sets to improve classification performance.\n')
        
        if 'pred_df' in locals() and not pred_df.empty:
            best_dist = pred_df.sort_values('entropy', ascending=False).iloc[0]
            f.write(f'\n  Based on class distribution analysis, the panel with {int(best_dist["panel_size"])} genes\n')
            f.write(f'  using the {best_dist["panel_method"]} method has the most balanced class distribution,\n')
            f.write(f'  with {int(best_dist["classes_with_samples"])} classes having samples assigned.\n')

logger.info("Saved panel_size_recommendation.txt")

# Record end time and log completion
elapsed_time = (datetime.now() - start_time).total_seconds() / 60.0
logger.info(f"Panel comparison completed in {elapsed_time:.2f} minutes")
logger.info(f"All results saved to: {args.output_dir}")

print("\nGENE PANEL RECOMMENDATION SUMMARY")
print("=================================")
if has_binary_metrics:
    print(f"Best panel for binary classification: {int(best_binary['panel_size'])} genes")
    if best_binary['panel_method'] and not pd.isna(best_binary['panel_method']):
        print(f"Best method: {best_binary['panel_method']}")
    print(f"Binary weighted score: {best_binary['binary_weighted_score']:.2f}")
    print(f"Binary Cohen's Kappa: {best_binary['binary_kappa']:.3f}")
else:
    print("No binary metrics available for comparison")
    
print(f"Results saved to: {args.output_dir}")
print("=================================\n")