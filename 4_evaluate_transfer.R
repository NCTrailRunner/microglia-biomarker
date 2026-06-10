#!/usr/bin/env Rscript
#
# 4. Evaluate Transfer
# Modified for binary classification: Normal (cogdx 1) vs AD (cogdx 4-5)

# Parse arguments
args <- commandArgs(trailingOnly=TRUE)
if(length(args)<2) {
  cat("Usage: Rscript 4_evaluate_transfer.R <seurat_file> <output_dir>\n")
  quit(status=1)
}
seurat_file <- args[1]
output_dir  <- args[2]

# Create output directory
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)

# Configure logging
log_file <- file.path(output_dir, "evaluation.log")
log <- function(msg, error=FALSE) {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  msg_with_time <- paste0("[", timestamp, "] ", msg)
  cat(msg_with_time, "\n")
  cat(msg_with_time, "\n", file=log_file, append=file.exists(log_file))
  if(error) {
    cat("ERROR: ", msg, "\n")
    cat("ERROR: ", msg, "\n", file=log_file, append=TRUE)
  }
}

# Load required packages
required_packages <- c("Seurat", "dplyr", "ggplot2", "irr", "pROC")
for(pkg in required_packages) {
  if(!requireNamespace(pkg, quietly=TRUE)) {
    log(paste("WARNING: Package", pkg, "is not installed, some functionality may be limited"))
  }
}

suppressPackageStartupMessages({
  library(Seurat)
  library(dplyr)
  library(ggplot2)
  if(requireNamespace("irr", quietly=TRUE)) library(irr)  # For Cohen's kappa
  if(requireNamespace("pROC", quietly=TRUE)) library(pROC) # For ROC curves
})

# Set random seed
set.seed(42)

# Record start time
start_time <- Sys.time()
log(paste("Evaluation started at", format(start_time)))

# Load Seurat object
log(paste("Loading Seurat object:", seurat_file))
tryCatch({
  mono <- readRDS(seurat_file)
  if(!inherits(mono, "Seurat")) {
    stop("File does not contain a Seurat object")
  }
}, error = function(e) {
  log(paste("Error loading Seurat object:", e$message), error=TRUE)
  quit(status=1)
})

create_binary_label <- function(cogdx) {
  if(is.na(cogdx)) return(NA)
  if(cogdx == 1) return(0)  # Normal
  if(cogdx %in% c(4, 5)) return(1)  # AD
  return(NA)  # Exclude cogdx 2,3,6
}
# Extract metadata
metadata <- mono@meta.data

# Check required columns
required_cols <- c("cogdx_transferred")
missing_cols <- required_cols[!required_cols %in% colnames(metadata)]
if(length(missing_cols) > 0) {
  log(paste("Missing required columns in metadata:", paste(missing_cols, collapse=", ")), error=TRUE)
  quit(status=1)
}

# Create binary ground truth
# Convert cogdx to binary: 1->0 (Normal), 4-5->1 (AD)
log("Creating binary classification labels")

create_binary_label <- function(cogdx) {
  if(is.na(cogdx)) return(NA)
  if(cogdx == 1) return(0)  # Normal
  if(cogdx %in% c(4, 5)) return(1)  # AD
  return(NA)  # Exclude cogdx 2,3,6
}

# Convert transferred cogdx to binary
create_binary_transferred <- function(cogdx) {
  if(is.na(cogdx)) return(NA)
  if(cogdx == 1) return(0)  # Normal
  if(cogdx %in% c(4, 5)) return(1)  # AD
  return(NA)  # Shouldn't happen, but just in case
}

# Fill missing cogdx with dcfdx_lv if available
if("dcfdx_lv" %in% colnames(metadata)) {
  log("Using dcfdx_lv to fill missing cogdx values")
  metadata$cogdx_combined <- metadata$cogdx
  missing <- is.na(metadata$cogdx)
  metadata$cogdx_combined[missing] <- metadata$dcfdx_lv[missing]
} else if("cogdx" %in% colnames(metadata)) {
  metadata$cogdx_combined <- metadata$cogdx
} else {
  log("No ground truth cogdx column found. Evaluation will be limited.", error=TRUE)
  metadata$cogdx_combined <- NA
}

# Create binary labels
metadata$binary_truth <- sapply(metadata$cogdx_combined, create_binary_label)
metadata$binary_pred <- sapply(metadata$cogdx_transferred, create_binary_transferred)

# Filter to keep only valid binary classes (0,1)
metadata <- metadata %>% 
  filter(!is.na(binary_pred))

# Add text labels for clarity
metadata$binary_truth_label <- ifelse(is.na(metadata$binary_truth), "Unknown", 
                                     ifelse(metadata$binary_truth == 0, "Normal", "AD"))
metadata$binary_pred_label <- ifelse(metadata$binary_pred == 0, "Normal", "AD")

log(paste("Working with", nrow(metadata), "samples after filtering"))

# --- Binary Classification Analysis ---
has_ground_truth <- sum(!is.na(metadata$binary_truth)) > 0

# Initialize metrics variables to prevent missing object errors
binary_precision <- NA
binary_recall <- NA
binary_f1 <- NA
binary_specificity <- NA
binary_auc <- NA
binary_kappa <- NA
binary_accuracy <- NA
bin_conf_mat <- NULL
bin_conf_mat_labeled <- NULL

if(has_ground_truth) {
  log("Calculating binary classification metrics")
  
  # Subset to samples with ground truth
  eval_meta <- metadata %>% filter(!is.na(binary_truth))
  
  # Check if we have both classes present in predictions and ground truth
  truth_classes <- unique(eval_meta$binary_truth)
  pred_classes <- unique(eval_meta$binary_pred)
  
  # If we don't have both classes in either truth or predictions, 
  # we can't create a proper confusion matrix
  if(length(truth_classes) < 2 || length(pred_classes) < 2) {
    log("WARNING: Not enough classes represented in predictions or ground truth for confusion matrix")
    # Create a dummy confusion matrix with zeros
    bin_conf_mat <- matrix(0, nrow=2, ncol=2)
    colnames(bin_conf_mat) <- c("0", "1")
    rownames(bin_conf_mat) <- c("0", "1")
    bin_conf_mat <- as.table(bin_conf_mat)
    
    # And a labeled version
    bin_conf_mat_labeled <- matrix(0, nrow=2, ncol=2)
    colnames(bin_conf_mat_labeled) <- c("Normal", "AD")
    rownames(bin_conf_mat_labeled) <- c("Normal", "AD")
    bin_conf_mat_labeled <- as.table(bin_conf_mat_labeled)
    
    binary_accuracy <- NA
    binary_precision <- NA
    binary_recall <- NA
    binary_f1 <- NA
    binary_specificity <- NA
  } else {
    # Binary confusion matrix
    tryCatch({
      bin_conf_mat <- table(
        Original    = eval_meta$binary_truth,
        Transferred = eval_meta$binary_pred
      )
      
      # Ensure the confusion matrix has all classes
      if(nrow(bin_conf_mat) == 1 || ncol(bin_conf_mat) == 1) {
        # Expand to include missing classes
        expanded_mat <- matrix(0, nrow=2, ncol=2)
        rownames(expanded_mat) <- c("0", "1")
        colnames(expanded_mat) <- c("0", "1")
        
        # Fill in the values we have
        for(r in rownames(bin_conf_mat)) {
          for(c in colnames(bin_conf_mat)) {
            expanded_mat[r, c] <- bin_conf_mat[r, c]
          }
        }
        bin_conf_mat <- as.table(expanded_mat)
      }
      
      # Save binary confusion matrix
      write.csv(as.data.frame(bin_conf_mat),
                file.path(output_dir, "binary_confusion_matrix.csv"),
                row.names=TRUE)
      
      # Save binary confusion matrix with labels
      bin_conf_mat_labeled <- table(
        Original    = eval_meta$binary_truth_label,
        Transferred = eval_meta$binary_pred_label
      )
      
      # Ensure the labeled matrix has all classes
      if(nrow(bin_conf_mat_labeled) == 1 || ncol(bin_conf_mat_labeled) == 1) {
        # Expand to include missing classes
        expanded_mat <- matrix(0, nrow=2, ncol=2)
        rownames(expanded_mat) <- c("Normal", "AD")
        colnames(expanded_mat) <- c("Normal", "AD")
        
        # Fill in the values we have
        for(r in rownames(bin_conf_mat_labeled)) {
          for(c in colnames(bin_conf_mat_labeled)) {
            expanded_mat[r, c] <- bin_conf_mat_labeled[r, c]
          }
        }
        bin_conf_mat_labeled <- as.table(expanded_mat)
      }
      
      write.csv(as.data.frame(bin_conf_mat_labeled),
                file.path(output_dir, "binary_confusion_matrix_labeled.csv"),
                row.names=TRUE)
    }, error = function(e) {
      log(paste("Error creating confusion matrix:", e$message))
      # Create dummy confusion matrices with zeros
      bin_conf_mat <- matrix(0, nrow=2, ncol=2)
      colnames(bin_conf_mat) <- c("0", "1")
      rownames(bin_conf_mat) <- c("0", "1")
      bin_conf_mat <- as.table(bin_conf_mat)
      
      bin_conf_mat_labeled <- matrix(0, nrow=2, ncol=2)
      colnames(bin_conf_mat_labeled) <- c("Normal", "AD")
      rownames(bin_conf_mat_labeled) <- c("Normal", "AD")
      bin_conf_mat_labeled <- as.table(bin_conf_mat_labeled)
    })
  
    # --- Binary Performance metrics ---
    # Binary accuracy
    tryCatch({
      binary_accuracy <- sum(diag(bin_conf_mat)) / sum(bin_conf_mat) * 100
      
      # Binary metrics with safeguards
      if(nrow(bin_conf_mat) == 2 && ncol(bin_conf_mat) == 2) {
        # Safe extraction of confusion matrix elements
        bin_tp <- bin_conf_mat["1", "1"]
        bin_tn <- bin_conf_mat["0", "0"]
        bin_fp <- bin_conf_mat["0", "1"]
        bin_fn <- bin_conf_mat["1", "0"]
        
        # Check for zero denominators
        if((bin_tp + bin_fp) > 0) {
          binary_precision <- bin_tp / (bin_tp + bin_fp)
        } else {
          binary_precision <- NA
        }
        
        if((bin_tp + bin_fn) > 0) {
          binary_recall <- bin_tp / (bin_tp + bin_fn)
        } else {
          binary_recall <- NA
        }
        
        if(!is.na(binary_precision) && !is.na(binary_recall) && 
           (binary_precision + binary_recall) > 0) {
          binary_f1 <- 2 * binary_precision * binary_recall / (binary_precision + binary_recall)
        } else {
          binary_f1 <- NA
        }
        
        if((bin_tn + bin_fp) > 0) {
          binary_specificity <- bin_tn / (bin_tn + bin_fp)
        } else {
          binary_specificity <- NA
        }
        
        # Save binary metrics to CSV for easier access
        binary_metrics_df <- data.frame(
          metric = c("Accuracy", "Precision", "Recall", "F1", "Specificity"),
          value = c(binary_accuracy, binary_precision, binary_recall, binary_f1, binary_specificity)
        )
        write.csv(binary_metrics_df,
                  file.path(output_dir, "binary_metrics.csv"),
                  row.names=FALSE)
        
        # ROC curve for binary classification - with error handling
        if(requireNamespace("pROC", quietly=TRUE)) {
          tryCatch({
            # Use confidence values if available, otherwise use binary predictions
            if("confidence" %in% colnames(metadata)) {
              # For AD class, confidence is direct; for Normal class, use 1-confidence
              ad_confidence <- ifelse(eval_meta$binary_pred == 1, 
                                     eval_meta$confidence, 
                                     1 - eval_meta$confidence)
              roc_values <- ad_confidence
            } else {
              roc_values <- eval_meta$binary_pred
            }
            
            # Create ROC curve with error handling
            tryCatch({
              # Ensure we have both positive and negative cases
              if(length(unique(eval_meta$binary_truth)) == 2) {
                roc_obj <- pROC::roc(eval_meta$binary_truth, roc_values)
                binary_auc <- pROC::auc(roc_obj)
                
                # Save ROC data points for external plotting
                roc_df <- data.frame(
                  fpr = 1 - roc_obj$specificities,
                  tpr = roc_obj$sensitivities,
                  threshold = roc_obj$thresholds
                )
                write.csv(roc_df, file.path(output_dir, "binary_roc_data.csv"), row.names=FALSE)
                
                # Plot ROC curve
                pdf(file.path(output_dir, "binary_roc_curve.pdf"), width=8, height=8)
                plot(roc_obj, main="ROC Curve for AD Classification", 
                     col="blue", lwd=2, print.auc=TRUE)
                dev.off()
              } else {
                log("Cannot create ROC curve: need both positive and negative cases")
                binary_auc <- NA
              }
            }, error = function(e) {
              log(paste("Error creating ROC object:", e$message))
              binary_auc <- NA
            })
          }, error = function(e) {
            log(paste("Error calculating ROC curve:", e$message))
            binary_auc <- NA
          })
        }
      } else {
        log("Confusion matrix does not have exactly 2 rows and 2 columns")
        binary_precision <- NA
        binary_recall <- NA
        binary_f1 <- NA
        binary_specificity <- NA
        binary_auc <- NA
      }
    }, error = function(e) {
      log(paste("Error calculating binary metrics:", e$message))
      # Ensure all binary metrics are defined even on error
      binary_accuracy <- NA
      binary_precision <- NA
      binary_recall <- NA 
      binary_f1 <- NA
      binary_specificity <- NA
      binary_auc <- NA
    })
  }
  
  # Binary kappa - with better error handling
  # Binary kappa - simplified with better error handling
	binary_kappa <- NA  # Default value
	log("Calculating binary Cohen's kappa (if possible)")

	tryCatch({
	  # Only attempt kappa if we have valid binary ratings
	  if (sum(valid_idx) > 0) {
		# Get truth and predictions as numeric
		truth_numeric <- as.numeric(as.character(eval_meta$binary_truth))
		pred_numeric <- as.numeric(as.character(eval_meta$binary_pred))
		
		# Check if we have at least two classes in both vectors
		truth_classes <- unique(truth_numeric)
		pred_classes <- unique(pred_numeric)
		
		if (length(truth_classes) > 1 && length(pred_classes) > 1 && 
			requireNamespace("irr", quietly=TRUE)) {
		  # We have multiple classes, can calculate kappa normally
		  binary_ratings <- data.frame(truth_numeric, pred_numeric)
		  result <- irr::kappa2(binary_ratings)
		  binary_kappa <- result$value
		  log(paste("Kappa successfully calculated:", round(binary_kappa, 3)))
		} else {
		  # Not enough classes for kappa calculation
		  log("Cannot calculate kappa: not enough distinct classes in predictions or ground truth")
		  binary_kappa <- NA
		}
	  } else {
		log("Cannot calculate kappa: no valid samples with both truth and predictions")
		binary_kappa <- NA
	  }
	}, error = function(e) {
	  log(paste("Error calculating Cohen's kappa:", e$message))
	  binary_kappa <- NA
	})
  
  # --- Visualizations ---
  log("Creating visualizations")
  
  # Binary confusion matrix visualization - with better error handling
  if(exists("bin_conf_mat_labeled") && !is.null(bin_conf_mat_labeled) && 
     nrow(bin_conf_mat_labeled) == 2 && ncol(bin_conf_mat_labeled) == 2) {
    tryCatch({
      pdf(file.path(output_dir, "binary_confusion_matrix.pdf"), width=10, height=8)
      
      # Prepare data for binary heatmap
      bin_conf_df <- as.data.frame(as.table(bin_conf_mat_labeled))
      colnames(bin_conf_df) <- c("Original", "Transferred", "Count")
      
      # Calculate percentages
      bin_conf_df$Percentage <- 0
      for(i in 1:nrow(bin_conf_df)) {
        row_sum <- sum(bin_conf_df$Count[bin_conf_df$Original == bin_conf_df$Original[i]])
        if(row_sum > 0) {
          bin_conf_df$Percentage[i] <- bin_conf_df$Count[i] / row_sum * 100
        }
      }
      
      # Highlight diagonal cells
      bin_conf_df$is_diagonal <- as.character(bin_conf_df$Original) == as.character(bin_conf_df$Transferred)
      
      # Create binary heatmap
      subtitle_text <- "Binary Classification Metrics"
      
      # Only add these metrics if they exist and aren't NA
      if(!is.na(binary_accuracy)) {
        subtitle_text <- paste0("Accuracy: ", round(binary_accuracy, 1), "%")
      }
      
      if(!is.na(binary_f1)) {
        subtitle_text <- paste0(subtitle_text, ", F1: ", round(binary_f1, 3))
      }
      
      if(!is.na(binary_kappa)) {
        subtitle_text <- paste0(subtitle_text, ", κ: ", round(binary_kappa, 3))
      }
      
      if(!is.na(binary_auc)) {
        subtitle_text <- paste0(subtitle_text, ", AUC: ", round(binary_auc, 3))
      }
      
      p <- ggplot(bin_conf_df, aes(x=Transferred, y=Original, fill=Percentage)) +
        geom_tile(color="white", aes(alpha=is_diagonal)) +
        geom_text(aes(label=sprintf("%d\n(%.1f%%)", Count, Percentage)), 
                  color=ifelse(bin_conf_df$Percentage > 50, "white", "black")) +
        scale_fill_gradient(low="white", high="steelblue") +
        scale_alpha_manual(values=c(0.7, 1), guide="none") +
        labs(
          title="Binary Confusion Matrix (Normal vs AD)",
          subtitle=subtitle_text,
          x="Predicted Label (Transferred)",
          y="True Label (Original)",
          fill="Percentage (%)"
        ) +
        theme_minimal() +
        theme(panel.grid=element_blank())
      
      print(p)
      dev.off()
      
      # Also save plot as PNG for easier viewing
      png(file.path(output_dir, "binary_confusion_matrix.png"), width=800, height=600)
      print(p)
      dev.off()
      
    }, error = function(e) {
      log(paste("Error creating binary confusion matrix visualization:", e$message))
    })
  }
}

# Prediction distribution analysis
log("Analyzing prediction distribution")

# Create summary of binary predictions
pred_summary <- metadata %>%
  group_by(binary_pred_label) %>%
  summarize(
    count = n(),
    percentage = n() / nrow(metadata) * 100,
    avg_confidence = ifelse(
      "confidence" %in% colnames(metadata),
      mean(confidence, na.rm=TRUE),
      NA
    )
  )

# Save prediction summary
write.csv(pred_summary, file.path(output_dir, "binary_prediction_distribution.csv"), row.names=FALSE)

# Plot binary distribution
pdf(file.path(output_dir, "binary_prediction_distribution.pdf"), width=8, height=6)
ggplot(pred_summary, aes(x=binary_pred_label, y=count)) +
  geom_bar(stat="identity", fill="steelblue") +
  geom_text(aes(label=paste0(count, "\n(", round(percentage, 1), "%)")), 
            vjust=-0.5, color="black", size=3.5) +
  labs(
    title="Distribution of Binary Predictions (Normal vs AD)", 
    x="Prediction", 
    y="Count"
  ) +
  theme_minimal() +
  ylim(0, max(pred_summary$count) * 1.15)
dev.off()

# Also save as PNG for easier viewing
png(file.path(output_dir, "binary_prediction_distribution.png"), width=800, height=600)
ggplot(pred_summary, aes(x=binary_pred_label, y=count)) +
  geom_bar(stat="identity", fill="steelblue") +
  geom_text(aes(label=paste0(count, "\n(", round(percentage, 1), "%)")), 
            vjust=-0.5, color="black", size=3.5) +
  labs(
    title="Distribution of Binary Predictions (Normal vs AD)", 
    x="Prediction", 
    y="Count"
  ) +
  theme_minimal() +
  ylim(0, max(pred_summary$count) * 1.15)
dev.off()

# Confidence analysis if available
if("confidence" %in% colnames(metadata)) {
  log("Analyzing relationship between confidence scores and accuracy")
  
  if(has_ground_truth) {
    # Subset to samples with ground truth
    eval_meta <- metadata %>% filter(!is.na(binary_truth))
    
    # Correct predictions
    eval_meta$binary_correct <- eval_meta$binary_truth == eval_meta$binary_pred
    
    # Check if all confidence values are identical or if we don't have enough values
    if(length(unique(eval_meta$confidence)) <= 1) {
      log("WARNING: All confidence values are identical, using fixed bins")
      # Just use a single group
      eval_meta$conf_quintile <- "All"
      
      # Create a single-row summary
      acc_by_conf <- eval_meta %>%
        summarize(
          conf_quintile = "All",
          count = n(),
          binary_accuracy = mean(binary_correct, na.rm=TRUE) * 100
        )
    } else {
      # Try to create meaningful bins - with robust error handling
      tryCatch({
        # Get unique quantile values (ensures no duplicates)
        quant_breaks <- unique(quantile(eval_meta$confidence, probs=seq(0, 1, 0.2)))
        
        # If we have fewer than 5 unique breaks, use simpler approach
        if(length(quant_breaks) < 6) {
          # Use min/max approach with unique values
          min_conf <- min(eval_meta$confidence)
          max_conf <- max(eval_meta$confidence)
          
          # Ensure we have a range
          if(abs(max_conf - min_conf) < 1e-10) {
            # Single value
            eval_meta$conf_quintile <- "All"
            bin_labels <- "All"
          } else {
            # Create evenly spaced breaks
            breaks <- seq(min_conf, max_conf, length.out=min(6, length(unique(eval_meta$confidence))+1))
            # Ensure unique breaks
            breaks <- unique(breaks)
            # If too few unique breaks, just use simple bins
            if(length(breaks) < 3) {
              eval_meta$conf_quintile <- cut(
                eval_meta$confidence,
                breaks=c(min_conf-0.001, (min_conf+max_conf)/2, max_conf+0.001),
                labels=c("Low", "High"),
                include.lowest=TRUE
              )
              bin_labels <- c("Low", "High")
            } else {
              # Generate bin labels based on number of breaks
              bin_labels <- paste0("Q", 1:(length(breaks)-1))
              eval_meta$conf_quintile <- cut(
                eval_meta$confidence,
                breaks=breaks,
                labels=bin_labels,
                include.lowest=TRUE
              )
            }
          }
        } else {
          # We have enough unique quantiles - use standard approach
          bin_labels <- paste0("Q", 1:5)
          eval_meta$conf_quintile <- cut(
            eval_meta$confidence, 
            breaks=quant_breaks,
            labels=bin_labels,
            include.lowest=TRUE
          )
        }
        
        # Check if any bins are empty after cutting (rare but possible)
        empty_bins <- sapply(levels(eval_meta$conf_quintile), function(l) sum(eval_meta$conf_quintile == l) == 0)
        if(any(empty_bins)) {
          log(paste("Warning: Some confidence bins are empty:", 
                   paste(levels(eval_meta$conf_quintile)[empty_bins], collapse=", ")))
        }
        
      }, error = function(e) {
        log(paste("Error in confidence binning:", e$message))
        # Fallback to a single bin
        eval_meta$conf_quintile <- "All"
        bin_labels <- "All"
      })
      
      # Accuracy by confidence bin - with error handling
      tryCatch({
        acc_by_conf <- eval_meta %>%
          group_by(conf_quintile) %>%
          summarize(
            count = n(),
            binary_accuracy = mean(binary_correct, na.rm=TRUE) * 100
          )
      }, error = function(e) {
        log(paste("Error in calculating accuracy by confidence:", e$message))
        acc_by_conf <- data.frame(
          conf_quintile = "All",
          count = nrow(eval_meta),
          binary_accuracy = mean(eval_meta$binary_correct, na.rm=TRUE) * 100
        )
      })
    }
    
    # Save accuracy by confidence data
    write.csv(acc_by_conf, file.path(output_dir, "accuracy_by_confidence.csv"), row.names=FALSE)
    
    # Plot accuracy vs. confidence
    tryCatch({
      pdf(file.path(output_dir, "accuracy_vs_confidence.pdf"), width=10, height=6)
      
      # Binary accuracy
      p <- ggplot(acc_by_conf, aes(x=conf_quintile, y=binary_accuracy)) +
        geom_bar(stat="identity", fill="steelblue") +
        geom_text(aes(label=paste0(round(binary_accuracy, 1), "%\n(n=", count, ")")), 
                  vjust=-0.5, color="black", size=3.5) +
        labs(x="Confidence bin", y="Accuracy (%)", 
             title="Binary Accuracy by Confidence Bin") +
        theme_minimal() +
        ylim(0, max(acc_by_conf$binary_accuracy) * 1.15)
      
      print(p)
      dev.off()
      
      # Also save as PNG
      png(file.path(output_dir, "accuracy_vs_confidence.png"), width=800, height=600)
      print(p)
      dev.off()
    }, error = function(e) {
      log(paste("Error creating accuracy vs confidence plot:", e$message))
    })
    
  } else {
    # Just plot confidence distribution without accuracy analysis
    tryCatch({
      pdf(file.path(output_dir, "confidence_distribution.pdf"), width=10, height=6)
      ggplot(metadata, aes(x=confidence)) +
        geom_histogram(bins=20, fill="steelblue", color="white") +
        labs(title="Distribution of Prediction Confidence", 
             x="Confidence Score", y="Count") +
        theme_minimal()
      dev.off()
    }, error = function(e) {
      log(paste("Error creating confidence distribution plot:", e$message))
    })
  }
}

# --- Save all metrics to JSON ---
log("Saving metrics to JSON file")

# Get panel size from path if available
panel_size <- NA
match_result <- regexpr("top_([0-9]+)_", basename(dirname(seurat_file)))
if(match_result > 0) {
  panel_size <- as.numeric(gsub("top_([0-9]+)_.*", "\\1", basename(dirname(seurat_file))))
}

# Create metrics object - with safer handling of potentially missing metrics
metrics <- list(
  panel_size = panel_size,
  total_samples = nrow(metadata),
  binary_mode = TRUE,
  classification = "Binary (Normal vs AD)",
  class_mapping = "Normal: cogdx=1, AD: cogdx=4,5"
)

# Add prediction distribution info
metrics$binary_prediction_distribution <- as.list(table(metadata$binary_pred_label))

if(has_ground_truth) {
  # Add ground truth distribution
  metrics$binary_ground_truth_distribution <- as.list(table(metadata$binary_truth_label))
  
  # Add binary metrics if they're available
  if(exists("binary_accuracy") && !is.na(binary_accuracy)) {
    metrics$binary_accuracy <- binary_accuracy
    
    if(exists("binary_precision") && !is.na(binary_precision)) 
      metrics$binary_precision <- binary_precision
      
    if(exists("binary_recall") && !is.na(binary_recall)) 
      metrics$binary_recall <- binary_recall
      
    if(exists("binary_f1") && !is.na(binary_f1)) 
      metrics$binary_f1 <- binary_f1
      
    if(exists("binary_kappa") && !is.na(binary_kappa)) 
      metrics$binary_kappa <- binary_kappa
      
    if(exists("binary_auc") && !is.na(binary_auc)) 
      metrics$binary_auc <- binary_auc
      
    # Add confusion matrix counts for binary classification if available
    if(exists("bin_conf_mat") && !is.null(bin_conf_mat) &&
       nrow(bin_conf_mat) == 2 && ncol(bin_conf_mat) == 2) {
      tryCatch({
        metrics$binary_confusion <- list(
          tn = as.numeric(bin_conf_mat["0", "0"]),
          fp = as.numeric(bin_conf_mat["0", "1"]),
          fn = as.numeric(bin_conf_mat["1", "0"]),
          tp = as.numeric(bin_conf_mat["1", "1"])
        )
      }, error = function(e) {
        log(paste("Error adding confusion matrix to metrics:", e$message))
        metrics$binary_confusion <- list(tn = 0, fp = 0, fn = 0, tp = 0)
      })
    }
  }
}

# Save as JSON - use tryCatch to prevent errors
tryCatch({
  if(requireNamespace("jsonlite", quietly=TRUE)) {
    jsonlite::write_json(metrics, 
                       file.path(output_dir, "transfer_metrics.json"),
                       pretty=TRUE, auto_unbox=TRUE)
  } else {
    log("Package 'jsonlite' not available, using simple file output")
    # Simple key-value output as fallback
    sink(file.path(output_dir, "transfer_metrics.txt"))
    for(key in names(metrics)) {
      if(!is.list(metrics[[key]])) {
        cat(key, ": ", metrics[[key]], "\n")
      }
    }
    sink()
  }
}, error = function(e) {
  log(paste("Error saving metrics JSON:", e$message))
})

# Create executive summary
log("Creating executive summary")

sink(file.path(output_dir, "executive_summary.txt"))
cat("LABEL TRANSFER EVALUATION - EXECUTIVE SUMMARY\n")
cat("==============================================\n\n")
cat(paste0("Date: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n"))
cat(paste0("Panel Size: ", if(is.na(panel_size)) "Unknown" else panel_size, "\n"))
cat(paste0("Total Samples: ", nrow(metadata), "\n"))
cat(paste0("Mode: Binary (Normal vs AD)", "\n"))
cat(paste0("Class Mapping: Normal (cogdx 1), AD (cogdx 4,5)", "\n\n"))

cat("BINARY PREDICTION DISTRIBUTION:\n")
for(i in 1:nrow(pred_summary)) {
  cat(paste0("- ", pred_summary$binary_pred_label[i], ": ", 
             pred_summary$count[i], " samples (", 
             round(pred_summary$percentage[i], 1), "%)\n"))
}
cat("\n")

if(has_ground_truth) {
  cat("KEY METRICS:\n")
  
  # Binary metrics
  if(exists("binary_accuracy") && !is.na(binary_accuracy)) {
    cat("Binary Classification (Normal vs AD):\n")
    cat(paste0("- Accuracy: ", round(binary_accuracy, 1), "%\n"))
    
    if(exists("binary_precision") && !is.na(binary_precision))
      cat(paste0("- Precision: ", round(binary_precision, 3), "\n"))
      
    if(exists("binary_recall") && !is.na(binary_recall))
      cat(paste0("- Recall: ", round(binary_recall, 3), "\n"))
      
    if(exists("binary_f1") && !is.na(binary_f1))
      cat(paste0("- F1 Score: ", round(binary_f1, 3), "\n"))
    
    if(exists("binary_kappa") && !is.na(binary_kappa))
      cat(paste0("- Cohen's Kappa: ", round(binary_kappa, 3), "\n"))
    
    if(exists("binary_auc") && !is.na(binary_auc))
      cat(paste0("- AUC: ", round(binary_auc, 3), "\n"))
      
    cat("\n")
  }
}

sink()

# Record end time and log completion
end_time <- Sys.time()
elapsed <- difftime(end_time, start_time, units="mins")
log(paste("Evaluation completed in", round(elapsed, 2), "minutes"))
log(paste("All results saved to:", output_dir))

# Return success code
quit(status=0)