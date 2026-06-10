#!/usr/bin/env Rscript
#
# Modified Ground Truth vs Transferred Label Comparison Loop
# Processes all transfer directories and organizes results in summary folder
# Modified for binary classification (Normal vs AD) with LASSO support
#

# Parse arguments
args <- commandArgs(trailingOnly=TRUE)
if(length(args) > 0) {
  base_dir <- args[1]
} else {
  base_dir <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/DeepJDOT_binary_AD_20250513_124139"
}

# 1. Set main directories
summary_dir <- file.path(base_dir, "summary")

# Create summary directory if it doesn't exist
if (!dir.exists(summary_dir)) {
  dir.create(summary_dir, recursive=TRUE)
  message("Created summary directory: ", summary_dir)
}

# 2. Load libraries
.libPaths(c(.libPaths(),
            '/hpc/group/adrc/zm77/r_packages',
            '/hpc/group/adrc/zm77/software/conda_envs'))
suppressPackageStartupMessages({
  library(Seurat)
  library(ggplot2)
  library(dplyr)
  library(pheatmap)
  library(RColorBrewer)
  library(gridExtra)
  library(tidyr)
  library(irr)
  library(tools) # for file_path_sans_ext
})

# Set working directory
setwd(base_dir)

# 3. Get all transfer directories - improved pattern matching with LASSO support
transfer_dirs <- list.dirs(base_dir, full.names = TRUE, recursive = FALSE)
transfer_dirs <- transfer_dirs[grepl("transfer_top_", basename(transfer_dirs))]

# Print found directories for debugging
message(paste("Found", length(transfer_dirs), "transfer directories"))
if (length(transfer_dirs) == 0) {
  stop("No transfer directories found. Check the pattern 'transfer_top_'")
}

# 4. Define consistent helper functions
extract_info <- function(dir_name) {
  # Pattern: transfer_top_<size>_<method>_genes
  parts <- strsplit(basename(dir_name), "_")[[1]]
  # Handle potential variations in directory naming
  if (length(parts) >= 4) {
    size <- parts[3]
    method <- parts[4]
  } else {
    size <- "unknown"
    method <- "unknown"
  }
  return(list(size = size, method = method))
}

# Define consistent method colors for all plots
get_method_color <- function(method) {
  color_map <- c(
    "combined" = "#4682B4",  # steelblue
    "limma" = "#FF8C00",     # darkorange
    "randomforest" = "#228B22", # forestgreen
    "ttest" = "#DC143C",     # crimson
    "variance" = "#9370DB",  # mediumpurple
    "lasso" = "#00CED1"      # darkturquoise
  )
  
  # Return color or default gray if method not found
  return(ifelse(method %in% names(color_map), 
                color_map[method], 
                "#888888"))  # Default gray
}

# Consistent binary class mapping function
create_binary_label <- function(cogdx) {
  if(is.na(cogdx)) return(NA)
  if(cogdx == 1) return(0)  # Normal
  if(cogdx %in% c(4, 5)) return(1)  # AD
  return(NA)  # Exclude cogdx 2,3,6
}

# 5. Create a consolidated gene list dataframe to collect all panel genes
all_genes_df <- data.frame()

# 6. Process each transfer directory
for (transfer_dir in transfer_dirs) {
  # Extract info from directory name
  dir_info <- extract_info(transfer_dir)
  size <- dir_info$size
  method <- dir_info$method
  
  message("\n========================================================")
  message("Processing: ", basename(transfer_dir))
  message("Size: ", size, ", Method: ", method)
  
  # Create a results directory for this transfer in the summary directory
  results_dir_name <- paste0("results_", size, "_", method)
  results_dir <- file.path(summary_dir, results_dir_name)
  
  if (!dir.exists(results_dir)) {
    dir.create(results_dir, recursive=TRUE)
    message("Created results directory: ", results_dir)
  }
  
  # Copy and process genes_used.csv if it exists
  genes_csv_path <- file.path(transfer_dir, "genes_used.csv")
  if (file.exists(genes_csv_path)) {
    new_genes_csv_name <- paste0("genes_used_", size, "_", method, ".csv")
    file.copy(
      genes_csv_path, 
      file.path(results_dir, new_genes_csv_name),
      overwrite = TRUE
    )
    message("Copied genes_used.csv as ", new_genes_csv_name)
    
    # Read gene list and add to consolidated dataframe
    tryCatch({
      panel_genes <- read.csv(genes_csv_path)
      panel_genes$panel_size <- size
      panel_genes$method <- method
      all_genes_df <- rbind(all_genes_df, panel_genes)
    }, error = function(e) {
      warning("Could not process genes list: ", e$message)
    })
  } else {
    warning("genes_used.csv not found in ", transfer_dir)
  }
  
  # Check if Seurat object exists
  monocyte_path <- file.path(transfer_dir, "modified_monocyte_with_cogdx.rds")
  if (!file.exists(monocyte_path)) {
    warning("modified_monocyte_with_cogdx.rds not found in ", transfer_dir)
    next
  }
  
  # Run analysis on this transfer directory
  tryCatch({
    # Set input and output directories for the analysis
    in.dir <- transfer_dir
    out.dir <- results_dir
    
    # Load Seurat object & metadata
    mono <- readRDS(file.path(in.dir, 'modified_monocyte_with_cogdx.rds'))
    metadata <- mono@meta.data
    
    # 4. Fill NA cogdx from dcfdx_lv and create binary
    metadata$cogdx_combined <- metadata$cogdx
    if ("dcfdx_lv" %in% colnames(metadata)) {
      metadata$cogdx_combined[is.na(metadata$cogdx)] <- metadata$dcfdx_lv[is.na(metadata$cogdx)]
    }
    
    # Create binary labels for ground truth and predictions
    metadata$binary_truth <- sapply(metadata$cogdx_combined, create_binary_label)
    metadata$binary_pred <- sapply(metadata$cogdx_transferred, create_binary_label)
    
    # Add text labels
    metadata$binary_truth_label <- ifelse(is.na(metadata$binary_truth), "Unknown", 
                                         ifelse(metadata$binary_truth == 0, "Normal", "AD"))
    metadata$binary_pred_label <- ifelse(is.na(metadata$binary_pred), "Unknown",
                                        ifelse(metadata$binary_pred == 0, "Normal", "AD"))
    
    na_before <- sum(is.na(metadata$cogdx))
    na_after  <- sum(is.na(metadata$cogdx_combined))
    na_filled <- na_before - na_after
    
    # 5. Binary Contingency table
    binary_table <- table(
      Truth   = metadata$binary_truth_label,
      Predicted = metadata$binary_pred_label,
      useNA="no"
    )
    write.csv(as.data.frame(binary_table),
              file.path(out.dir, "binary_classification_table.csv"),
              row.names=FALSE)
    
    # 6. Bar Chart: Count Comparison - with consistent colors
    diagnosis_counts <- data.frame(
      Truth    = as.integer(table(metadata$binary_truth_label)),
      Predicted = as.integer(table(metadata$binary_pred_label))
    )
    diagnosis_counts$Label <- rownames(diagnosis_counts)
    diagnosis_long <- pivot_longer(
      diagnosis_counts,
      cols=c("Truth","Predicted"),
      names_to="Type",
      values_to="Count"
    )
    
    p1 <- ggplot(diagnosis_long, aes(x=Label,y=Count,fill=Type)) +
      geom_bar(stat="identity", position=position_dodge()) +
      theme_minimal() +
      theme(axis.text.x=element_text(angle=45,hjust=1)) +
      labs(
        title=paste0("Comparison of True and Predicted Labels (", size, " ", method, ")"),
        subtitle="Binary Classification: Normal vs AD",
        x="Label", y="Number of Samples", fill="Source"
      ) +
      scale_fill_brewer(palette="Set1")
    
    png(file.path(out.dir, "label_distribution_comparison.png"), width=1000, height=600)
    print(p1)
    dev.off()
    
    # Also save to summary directory for quick comparison
    png(file.path(summary_dir, paste0("label_distribution_", size, "_", method, ".png")), 
        width=1000, height=600)
    print(p1)
    dev.off()
    
    # 7. Bar Chart: Percentage Comparison
    df_predicted <- metadata %>%
      filter(!is.na(binary_pred)) %>%
      group_by(binary_pred_label) %>%
      summarise(count=n()) %>%
      mutate(
        percentage=100*count/sum(count),
        dataset="Predicted (Monocyte)"
      )
    
    df_truth <- metadata %>%
      filter(!is.na(binary_truth)) %>%
      group_by(binary_truth_label) %>%
      summarise(count=n()) %>%
      mutate(
        percentage=100*count/sum(count),
        dataset="Truth (Combined)"
      )
    
    df_comparison <- bind_rows(
      df_truth %>% rename(value=binary_truth_label),
      df_predicted %>% rename(value=binary_pred_label)
    )
    
    p2 <- ggplot(df_comparison, aes(x=value, y=percentage, fill=dataset)) +
      geom_bar(stat="identity", position="dodge") +
      theme_minimal() +
      labs(
        title=paste0("Comparison of True and Predicted Labels (", size, " ", method, ")"),
        subtitle="Binary Classification: Normal vs AD",
        x="Label", y="Percentage of Samples", fill="Source"
      )
    
    png(file.path(out.dir, "comparison_label_percentage.png"), width=1000, height=600)
    print(p2)
    dev.off()
    
    # 8. Heatmap of Agreement
    valid_idx <- !is.na(metadata$binary_truth) & !is.na(metadata$binary_pred)
    if(sum(valid_idx) > 0) {
      agreement_matrix <- table(
        Truth = metadata$binary_truth_label[valid_idx],
        Predicted = metadata$binary_pred_label[valid_idx]
      )
      agreement_pct <- prop.table(agreement_matrix, margin=1)*100
      
      png(file.path(out.dir, "binary_agreement_heatmap.png"), width=900, height=700)
      pheatmap(
        agreement_pct,
        cluster_rows=FALSE, cluster_cols=FALSE,
        display_numbers=TRUE, number_format="%.1f",
        main=paste0("Agreement: Truth vs Predicted (", size, " ", method, ")"),
        color=colorRampPalette(c("blue","white","red"))(50)
      )
      dev.off()
      
      # 9. Overall Agreement & Kappa
      agreement_rate <- sum(diag(agreement_matrix))/sum(agreement_matrix)*100
      
      # Convert to numeric for kappa
      truth_numeric <- as.numeric(metadata$binary_truth[valid_idx])
      pred_numeric <- as.numeric(metadata$binary_pred[valid_idx])
      
      kappa_res <- tryCatch({
        kappa2(
          cbind(
            truth_numeric,
            pred_numeric
          )
        )
      }, error = function(e) {
        warning("Error calculating kappa: ", e$message)
        return(list(value = NA))
      })
      
      # 10. Confusion Matrix and Metrics
      # Ensure binary values are 0 and 1 for confusion matrix calculations
      cm <- table(
        Truth = truth_numeric,
        Predicted = pred_numeric
      )
      
      # Calculate metrics if confusion matrix has both classes
      if(nrow(cm) == 2 && ncol(cm) == 2) {
        TP <- cm[2, 2]
        TN <- cm[1, 1]
        FP <- cm[1, 2]
        FN <- cm[2, 1]
        
        sensitivity <- TP / (TP + FN)
        specificity <- TN / (TN + FP)
        precision <- TP / (TP + FP)
        f1_score <- 2 * precision * sensitivity / (precision + sensitivity)
        accuracy <- (TP + TN) / sum(cm)
        
        # Create confusion matrix visualization
        cm_df <- as.data.frame(as.table(cm))
        names(cm_df) <- c("Truth", "Predicted", "Count")
        cm_df$Percentage <- 0
        for(i in 1:nrow(cm_df)) {
          row_sum <- sum(cm_df$Count[cm_df$Truth == cm_df$Truth[i]])
          cm_df$Percentage[i] <- cm_df$Count[i] / row_sum * 100
        }
        
        # Change to labels for plot
        cm_df$Truth <- ifelse(cm_df$Truth == 0, "Normal", "AD")
        cm_df$Predicted <- ifelse(cm_df$Predicted == 0, "Normal", "AD")
        
        p4 <- ggplot(cm_df, aes(x=Predicted, y=Truth, fill=Percentage)) +
          geom_tile() +
          geom_text(aes(label=sprintf("%d\n(%.1f%%)", Count, Percentage)), 
                    color="white", size=4) +
          scale_fill_gradient(low="#67a9cf", high="#ef8a62") +
          theme_minimal() +
          labs(
            title=sprintf("Confusion Matrix: Normal vs AD (%s %s)\nAcc: %.1f%%, Sens: %.1f%%, Spec: %.1f%%",
                        size, method, accuracy*100, sensitivity*100, specificity*100),
            x="Predicted", y="Truth"
          )
        
        png(file.path(out.dir, "confusion_matrix.png"), width=800, height=600)
        print(p4)
        dev.off()
        
        # Also save to summary directory
        png(file.path(summary_dir, paste0("confusion_matrix_", size, "_", method, ".png")), 
            width=800, height=600)
        print(p4)
        dev.off()
      } else {
        # Missing some classes in confusion matrix
        sensitivity <- NA
        specificity <- NA
        precision <- NA
        f1_score <- NA
        accuracy <- NA
      }
    } else {
      # No valid ground truth
      agreement_rate <- NA
      kappa_res <- list(value = NA)
      sensitivity <- NA
      specificity <- NA
      precision <- NA
      f1_score <- NA
      accuracy <- NA
    }
    
    # 11. Accuracy by Confidence Level
    if("confidence" %in% colnames(metadata) && sum(valid_idx) > 0) {
      # Ensure we have enough confidence values for binning
      conf_values <- metadata$confidence[valid_idx]
      if (length(unique(conf_values)) > 2) {
        # Use custom breaks for better distribution
        conf_breaks <- c(0, 0.6, 0.7, 0.8, 0.9, 1.0)
        conf_labels <- c("0.0-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0")
      } else {
        # Fallback for limited unique values
        conf_breaks <- c(0, 0.5, 1.0)
        conf_labels <- c("0.0-0.5", "0.5-1.0")
      }
      
      metadata$confidence_bin <- cut(
        metadata$confidence,
        breaks=conf_breaks,
        labels=conf_labels,
        include.lowest=TRUE
      )
      
      acc_conf <- metadata %>%
        filter(valid_idx & !is.na(confidence_bin)) %>%
        group_by(confidence_bin) %>%
        summarise(
          Total    = n(),
          Correct  = sum(binary_truth == binary_pred, na.rm=TRUE),
          Accuracy = 100*Correct/Total
        )
    
      p5 <- ggplot(acc_conf, aes(x=confidence_bin, y=Accuracy, fill=confidence_bin)) +
        geom_bar(stat="identity") +
        geom_text(aes(label=sprintf("%.1f%%\n(n=%d)", Accuracy, Total)),
                  position=position_stack(vjust=0.5), color="black") +
        theme_minimal() +
        labs(
          title=paste0("Binary Classification Accuracy by Confidence (", size, " ", method, ")"),
          x="Confidence bin", y="Accuracy (%)", fill="Confidence"
        ) +
        scale_fill_brewer(palette="YlGnBu")
    
      png(file.path(out.dir, "accuracy_by_confidence.png"), width=900, height=600)
      print(p5)
      dev.off()
    }
    
    # 12. Summary CSV & TXT
    summary_stats <- data.frame(
      Metric=c(
        "Size",
        "Method",
        "Total samples",
        "Original cogdx NA",
        "Filled from dcfdx_lv",
        "Binary accuracy (%)",
        "Cohen's Kappa",
        "Sensitivity (AD recall) (%)",
        "Specificity (Normal recall) (%)",
        "Precision (AD) (%)",
        "F1 score"
      ),
      Value=c(
        size,
        method,
        nrow(metadata),
        na_before,
        na_filled,
        round(accuracy*100, 2),
        round(kappa_res$value, 3),
        round(sensitivity*100, 2),
        round(specificity*100, 2),
        round(precision*100, 2),
        round(f1_score, 3)
      )
    )
    write.csv(summary_stats, file.path(out.dir, "binary_transfer_summary_stats.csv"), row.names=FALSE)
    
    # Also save to a consolidated summary file for all runs
    write.csv(
      summary_stats, 
      file.path(summary_dir, paste0("summary_", size, "_", method, ".csv")), 
      row.names=FALSE
    )
    
    sink(file.path(out.dir, "binary_transfer_summary.txt"))
    cat(paste0("BINARY CLASSIFICATION: TRUTH VS PREDICTED COMPARISON (", size, " ", method, ")\n"))
    cat("===========================================\n\n")
    apply(summary_stats, 1, function(r) cat(r[1],": ",r[2],"\n",sep=""))
    cat("\nBinary Contingency Table:\n"); print(binary_table)
    if(exists("cm")) cat("\nConfusion Matrix:\n"); print(cm)
    sink()
    
    message("Completed analysis for ", basename(transfer_dir))
    
  }, error = function(e) {
    warning("Error processing ", basename(transfer_dir), ": ", e$message)
  })
}

# 7. Save the consolidated gene list
if (nrow(all_genes_df) > 0) {
  message("Saving consolidated gene list with metrics")
  write.csv(all_genes_df, file.path(summary_dir, "all_panel_genes.csv"), row.names=FALSE)
}

# 8. Create a consolidated summary file
summary_files <- list.files(
  summary_dir, 
  pattern = "^summary_.*\\.csv$", 
  full.names = TRUE
)

if (length(summary_files) > 0) {
  all_summaries <- lapply(summary_files, function(f) {
    tryCatch(read.csv(f), error = function(e) NULL)
  })
  all_summaries <- all_summaries[!sapply(all_summaries, is.null)]
  
  if (length(all_summaries) > 0) {
    combined_summary <- do.call(rbind, all_summaries)
    
    # Reorder columns to put Size and Method first
    col_order <- c("Size", "Method", setdiff(colnames(combined_summary), c("Size", "Method")))
    combined_summary <- combined_summary[, col_order]
    
    write.csv(
      combined_summary, 
      file.path(summary_dir, "consolidated_results.csv"), 
      row.names = FALSE
    )
    
    # Create a plot comparing performance across different gene panels
    combined_summary$panel_name <- paste0(combined_summary$Size, "_", combined_summary$Method)
    
    # Filter out rows with invalid metrics
    valid_metrics <- !is.na(combined_summary$`Binary accuracy (%)`)
    if (sum(valid_metrics) == 0) {
      warning("No valid metrics found in summary data")
    } else {
      filtered_summary <- combined_summary[valid_metrics, ]
    
      # Add method colors - using the new consistent color function
      filtered_summary$method_color <- sapply(filtered_summary$Method, get_method_color)
      
      # Plot Binary accuracy with consistent colors
      p_acc <- ggplot(filtered_summary, aes(x=reorder(panel_name, -`Binary accuracy (%)`), 
                                           y=`Binary accuracy (%)`, 
                                           fill=Method)) +
        geom_bar(stat="identity") +
        geom_text(aes(label=sprintf("%.1f%%", `Binary accuracy (%)`)), 
                  vjust=-0.5, color="black", size=3) +
        theme_minimal() +
        theme(axis.text.x=element_text(angle=45, hjust=1)) +
        labs(title="Binary Classification Accuracy Across Gene Panels",
             x="Gene Panel", y="Accuracy (%)") +
        scale_fill_manual(values=setNames(
          filtered_summary$method_color, 
          filtered_summary$Method
        ))
      
      png(file.path(summary_dir, "binary_accuracy_comparison.png"), width=1200, height=800)
      print(p_acc)
      dev.off()
      
      # Plot Cohen's Kappa with consistent colors
      p_kappa <- ggplot(filtered_summary, aes(x=reorder(panel_name, -`Cohen's Kappa`), 
                                            y=`Cohen's Kappa`, 
                                            fill=Method)) +
        geom_bar(stat="identity") +
        geom_text(aes(label=sprintf("%.3f", `Cohen's Kappa`)), 
                  vjust=-0.5, color="black", size=3) +
        theme_minimal() +
        theme(axis.text.x=element_text(angle=45, hjust=1)) +
        labs(title="Cohen's Kappa Across Gene Panels",
             x="Gene Panel", y="Cohen's Kappa") +
        scale_fill_manual(values=setNames(
          filtered_summary$method_color, 
          filtered_summary$Method
        ))
      
      png(file.path(summary_dir, "binary_kappa_comparison.png"), width=1200, height=800)
      print(p_kappa)
      dev.off()
      
      # Plot F1 score with consistent colors
      p_f1 <- ggplot(filtered_summary, aes(x=reorder(panel_name, -`F1 score`), 
                                          y=`F1 score`, 
                                          fill=Method)) +
        geom_bar(stat="identity") +
        geom_text(aes(label=sprintf("%.3f", `F1 score`)), 
                  vjust=-0.5, color="black", size=3) +
        theme_minimal() +
        theme(axis.text.x=element_text(angle=45, hjust=1)) +
        labs(title="F1 Score Across Gene Panels",
             x="Gene Panel", y="F1 Score") +
        scale_fill_manual(values=setNames(
          filtered_summary$method_color, 
          filtered_summary$Method
        ))
      
      png(file.path(summary_dir, "binary_f1_comparison.png"), width=1200, height=800)
      print(p_f1)
      dev.off()
      
      # Create a multi-metric comparison plot with all methods
      long_df <- pivot_longer(
        filtered_summary,
        cols=c("Binary accuracy (%)", "Cohen's Kappa", "F1 score"),
        names_to="Metric",
        values_to="Value"
      )
      
      # Scale metrics for compatibility (kappa and f1 to 0-100 range)
      long_df$Scaled_Value <- ifelse(
        long_df$Metric == "Binary accuracy (%)",
        long_df$Value,
        long_df$Value * 100
      )
      
      # Create a combined metrics comparison plot
      p_combined <- ggplot(long_df, aes(x=Size, y=Scaled_Value, color=Method, shape=Metric, group=interaction(Method, Metric))) +
        geom_line(aes(linetype=Metric), alpha=0.7) +
        geom_point(size=3) +
        theme_minimal() +
        labs(
          title="Performance Metrics by Gene Panel Size and Method",
          x="Gene Panel Size",
          y="Metric Value (Scaled to 0-100)"
        ) +
        scale_color_manual(values=setNames(
          unique(filtered_summary$method_color),
          unique(filtered_summary$Method)
        )) +
        theme(legend.position="right")
      
      png(file.path(summary_dir, "combined_metrics_comparison.png"), width=1400, height=900)
      print(p_combined)
      dev.off()
    }
    
    message("Created consolidated summary at: ", file.path(summary_dir, "consolidated_results.csv"))
  } else {
    warning("No valid summary files could be read")
  }
} else {
  warning("No summary files found")
}

message("\nAll analyses complete. Results are in: ", summary_dir)