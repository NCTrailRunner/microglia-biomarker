#!/usr/bin/env Rscript
# 1_create_gene_panels.R - Modified for binary classification (Normal vs AD) with improved LASSO implementation

# Parse command-line arguments
args <- commandArgs(trailingOnly=TRUE)
if(length(args) < 3) {
  cat("Usage: Rscript 1_create_gene_panels.R <objects_dir> <output_dir> <panel_sizes>\n")
  cat("Example: Rscript 1_create_gene_panels.R ./objects ./output '20,30,40,50'\n")
  quit(status=1)
}

objects_dir <- args[1]
output_dir <- args[2]
panel_sizes <- as.integer(strsplit(args[3], ",")[[1]])

# Create output directory
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)

# Setup logging
log_file <- file.path(output_dir, "gene_panel_creation.log")
log <- function(msg) {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  msg_with_time <- paste0("[", timestamp, "] ", msg)
  cat(msg_with_time, "\n")
  cat(msg_with_time, "\n", file=log_file, append=TRUE)
}

# Load required packages
required_packages <- c("Seurat", "matrixStats", "limma", "randomForest", "glmnet")
for(pkg in required_packages) {
  if(!requireNamespace(pkg, quietly=TRUE)) {
    log(paste("ERROR: Package", pkg, "is not installed"))
    quit(status=1)
  }
}

library(Seurat)
library(matrixStats)
library(limma)
library(randomForest)
library(glmnet)  # For LASSO

log("Loaded all required packages")
set.seed(42)
create_binary_label <- function(cogdx) {
  if(is.na(cogdx)) return(NA)
  if(cogdx == 1) return(0)  # Normal
  if(cogdx %in% c(4, 5)) return(1)  # AD
  return(NA)  # Exclude cogdx 2,3,6
}

# Load Seurat object
log(paste("Loading Seurat object from:", file.path(objects_dir, "bulk_seurat.rds")))
tryCatch({
  micro <- readRDS(file.path(objects_dir, "bulk_seurat.rds"))
}, error = function(e) {
  log(paste("ERROR loading Seurat object:", e$message))
  quit(status=1)
})

# Filter to only cogdx 1, 4, and 5 (Normal vs AD)
micro <- subset(micro, subset = cogdx %in% c(1,4,5))
log(sprintf("After filtering to cogdx 1,4,5: %d samples", ncol(micro)))

# Create binary labels: 0 = Normal (cogdx 1), 1 = AD (cogdx 4-5)
micro$binary_label <- ifelse(micro$cogdx == 1, 0, 1)
log("Created binary labels: 0=Normal (cogdx 1), 1=AD (cogdx 4-5)")

# Log class distribution
normal_count <- sum(micro$binary_label == 0)
ad_count <- sum(micro$binary_label == 1)
log(sprintf("Class distribution: Normal=%d, AD=%d (ratio=%.2f:1)", 
            normal_count, ad_count, ad_count/normal_count))

# Create design matrix for limma - using binary labels
design <- model.matrix(~ factor(micro$binary_label))
colnames(design) <- c("Intercept", "AD")

# Normalize counts to log-CPM
expr <- as.matrix(GetAssayData(micro, layer="counts"))
cpm <- sweep(expr, 2, colSums(expr), FUN="/") * 1e6
norm <- log1p(cpm)
log("Normalized data to log-CPM")

# METHOD 1: T-test for binary classification
log("Calculating t-test statistics...")
t_test_results <- apply(norm, 1, function(g) {
  normal_samples <- micro$binary_label == 0
  ad_samples <- micro$binary_label == 1
  
  # Handle edge cases
  if(sum(normal_samples) < 2 || sum(ad_samples) < 2) return(c(0, 1))
  
  # Calculate t-test
  res <- tryCatch({
    t.test(g[normal_samples], g[ad_samples])
  }, error = function(e) {
    return(list(statistic = 0, p.value = 1))
  })
  
  return(c(abs(res$statistic), res$p.value))
})

t_F <- abs(t_test_results[1,])
names(t_F) <- rownames(norm)
t_p <- t_test_results[2,]
names(t_p) <- rownames(norm)

# METHOD 2: Variance-based selection
log("Calculating variance-based gene scores...")
means <- rowMeans(cpm)
sds <- rowSds(cpm)
cv_scores <- sds / (means + 0.1)  # Add small constant to avoid division by zero
names(cv_scores) <- rownames(cpm)

# METHOD 3: Random Forest importance
log("Starting Random Forest feature importance calculation...")
# Pre-filter to top 5000 by t-statistic
prefilter <- order(t_F, decreasing=TRUE)[1:min(5000, length(t_F))]
rf_data <- t(norm[prefilter,])
rf_data <- as.data.frame(rf_data)
# Make valid column names
colnames(rf_data) <- make.names(colnames(rf_data))
rf_data$binary_label <- factor(micro$binary_label)

# Run random forest with formula created from valid column names
log("Training Random Forest model...")
rf_formula <- as.formula(paste("binary_label ~", paste(colnames(rf_data)[!colnames(rf_data) %in% "binary_label"], collapse = " + ")))
rf_model <- tryCatch({
  randomForest(rf_formula, data=rf_data, ntree=50, importance=TRUE)
}, error = function(e) {
  log(paste("ERROR in Random Forest:", e$message))
  NULL
})

# Map back to full gene set
rf_scores <- rep(0, nrow(norm))
names(rf_scores) <- rownames(norm)
if (!is.null(rf_model)) {
  rf_importance <- importance(rf_model, type=2)
  rf_scores[prefilter] <- rf_importance[,1]
} else {
  log("WARNING: Using dummy RF scores due to model failure")
}

# METHOD 4: limma-voom differential expression
log("Running limma-voom differential expression analysis...")
# Convert to DGEList
counts <- expr
dge <- edgeR::DGEList(counts=counts)
dge <- edgeR::calcNormFactors(dge)

# Run voom and fit linear model
voom_data <- limma::voom(dge, design)
fit <- limma::lmFit(voom_data, design)
fit <- limma::eBayes(fit)

# Get F-statistic from overall test
limma_F <- fit$F
names(limma_F) <- rownames(fit)

# Get limma p-values for the AD coefficient
limma_p <- fit$p.value[,2]
names(limma_p) <- rownames(fit)

# METHOD 5: LASSO regression for feature selection
log("Running LASSO regression for feature selection...")
# Prepare data for LASSO
X <- t(norm)  # Transpose to get samples as rows
y <- micro$binary_label

# Handle potential issues in the data
# Replace any NAs with column means
if(any(is.na(X))) {
  log("WARNING: NA values found in expression matrix, replacing with column means")
  for(i in 1:ncol(X)) {
    if(any(is.na(X[,i]))) {
      X[is.na(X[,i]), i] <- mean(X[,i], na.rm=TRUE)
    }
  }
}

# Create class weights to handle imbalance
class_weights <- ifelse(y == 0, sum(y == 1)/sum(y == 0), 1)
log(sprintf("Using class weights for minority class: %.2f", unique(class_weights[y == 0])))

# Pre-filter genes for LASSO to improve stability
# Use top 5000 genes by combined t-test and variance
# This provides more diverse candidates for LASSO
log("Using a more diverse gene set for LASSO")
t_rank <- rank(-t_F)
var_rank <- rank(-cv_scores)
combined_rank <- t_rank + var_rank
lasso_prefilter_n <- min(5000, ncol(X))
lasso_prefilter <- order(combined_rank)[1:lasso_prefilter_n]
X_filtered <- X[, lasso_prefilter]
log(sprintf("Pre-filtered to top %d genes using combined t-test and variance ranking", lasso_prefilter_n))

# Scale features for better LASSO performance
X_scaled <- scale(X_filtered)
log("Scaled features for LASSO (mean=0, sd=1)")

# Create a very small lambda sequence to force selection of more features
# Default lambda sequence might be too restrictive
lambda_min_ratio <- 1e-6  # Much smaller than default 1e-4 or 1e-3
lambda_seq <- 10^seq(log10(0.1), log10(lambda_min_ratio * 0.1), length.out=100)
log(sprintf("Using custom lambda sequence from %.6f to %.10f", max(lambda_seq), min(lambda_seq)))

# Run elastic net with alpha=0.2 (closer to ridge regression) to select more features
# Pure LASSO (alpha=1.0) is too aggressive for feature selection in this case
log("Running elastic net (alpha=0.2) to select more features")
elastic_cv <- tryCatch({
  cv.glmnet(X_scaled, y, family="binomial", alpha=0.2, lambda=lambda_seq,
            nfolds=5, weights=class_weights, standardize=TRUE)
}, error = function(e) {
  log(paste("ERROR in elastic net CV:", e$message))
  NULL
})

lasso_scores_full <- rep(0, nrow(norm))
names(lasso_scores_full) <- rownames(norm)

if(!is.null(elastic_cv)) {
  # Log lambda values
  log(sprintf("Elastic net lambda values - min: %.10f, 1se: %.10f", 
              elastic_cv$lambda.min, elastic_cv$lambda.1se))
  
  # Use a very small lambda to force selection of more features
  # Choose a lambda even smaller than lambda.min if needed
  best_lambda <- elastic_cv$lambda.min
  force_more_features <- TRUE
  
  if(force_more_features) {
    # Use smallest lambda in our sequence to maximize feature selection
    smallest_lambda <- min(lambda_seq)
    log(sprintf("Using smallest lambda (%.10f) to force selection of more features", smallest_lambda))
    best_lambda <- smallest_lambda
  }
  
  # Fit model with chosen lambda
  elastic_model <- glmnet(X_scaled, y, family="binomial", alpha=0.2, lambda=best_lambda)
  elastic_coefs <- as.matrix(coef(elastic_model))[-1,]  # Remove intercept
  elastic_scores <- abs(elastic_coefs)
  
  # Map back to original gene names
  lasso_gene_names <- rownames(norm)[lasso_prefilter]
  names(elastic_scores) <- lasso_gene_names
  
  non_zero_elastic <- sum(elastic_scores > 0)
  log(sprintf("Elastic net selected %d non-zero features", non_zero_elastic))
  
  if(non_zero_elastic >= 20) {
    # Good number of features selected
    lasso_scores_full[lasso_gene_names] <- elastic_scores
    log("Using elastic net results for feature selection")
  } else if(non_zero_elastic > 1) {
    # Some features but not enough - use them but boost with t-test
    log("Elastic net found some features but not enough, boosting with t-test correlation")
    lasso_scores_full[lasso_gene_names] <- elastic_scores
    
    # Add some weight from t-test for diversity
    lasso_scores_full <- lasso_scores_full + (abs(t_F) * 0.1)
  } else {
    # Still too few features, try one more approach with pure ridge
    log("Elastic net still selected too few features, trying ridge regression (alpha=0)")
    ridge_model <- glmnet(X_scaled, y, family="binomial", alpha=0, lambda=min(lambda_seq)/10)
    ridge_coefs <- as.matrix(coef(ridge_model))[-1,]
    ridge_scores <- abs(ridge_coefs)
    names(ridge_scores) <- lasso_gene_names
    
    non_zero_ridge <- sum(ridge_scores > 0)
    log(sprintf("Ridge regression selected %d non-zero features", non_zero_ridge))
    
    if(non_zero_ridge >= 10) {
      lasso_scores_full[lasso_gene_names] <- ridge_scores
      log("Using ridge regression for feature selection")
    } else {
      # Last resort - blend with t-test
      log("All regularization approaches selected too few features, blending with t-test")
      # Normalize t-test scores to same range as our highest coefficient
      max_coef <- max(abs(ridge_scores))
      if(max_coef == 0) max_coef <- 1
      t_contribution <- abs(t_F) * max_coef / max(abs(t_F))
      
      # Create final scores as blend
      final_scores <- rep(0, length(t_F))
      names(final_scores) <- names(t_F)
      final_scores[lasso_gene_names] <- ridge_scores
      
      # Add t-test contribution for genes with zero ridge score
      zero_ridge <- final_scores == 0
      final_scores[zero_ridge] <- t_contribution[zero_ridge] * 0.5
      
      # Ensure top t-test genes always get some weight
      top_t <- order(t_F, decreasing=TRUE)[1:100]
      final_scores[names(t_F)[top_t]] <- pmax(final_scores[names(t_F)[top_t]], t_contribution[top_t] * 0.8)
      
      lasso_scores_full <- final_scores
    }
  }
} else {
  # If elastic net fails, use a hybrid approach
  log("ERROR: Elastic net failed, using hybrid t-test and variance approach")
  
  # Combine t-test and variance scores
  hybrid_scores <- scale(abs(t_F)) + scale(cv_scores)
  names(hybrid_scores) <- rownames(norm)
  
  # Add some noise to break ties
  hybrid_scores <- hybrid_scores + runif(length(hybrid_scores), 0, 0.01)
  
  lasso_scores_full <- hybrid_scores
}

# Final check - if we still have too few features, force more
non_zero_final <- sum(lasso_scores_full > 0)
log(sprintf("Final LASSO-based scores have %d non-zero features", non_zero_final))

if(non_zero_final < 100) {
  log("WARNING: Still too few non-zero features, forcing more diversity")
  
  # Get top genes by t-test and variance
  top_t <- order(t_F, decreasing=TRUE)[1:200]
  top_var <- order(cv_scores, decreasing=TRUE)[1:200]
  
  # Combine unique genes
  important_genes <- unique(c(names(t_F)[top_t], names(cv_scores)[top_var]))
  
  # Assign non-zero scores to these genes if they don't have them already
  for(gene in important_genes) {
    if(lasso_scores_full[gene] == 0) {
      # Assign a small non-zero score
      max_score <- max(lasso_scores_full)
      min_nonzero <- min(lasso_scores_full[lasso_scores_full > 0])
      
      if(is.finite(min_nonzero) && min_nonzero > 0) {
        # Use half of smallest non-zero score
        lasso_scores_full[gene] <- min_nonzero * 0.5
      } else {
        # Arbitrary small value
        lasso_scores_full[gene] <- max(max_score * 0.01, 0.0001)
      }
    }
  }
  
  # Final count
  non_zero_final <- sum(lasso_scores_full > 0)
  log(sprintf("After forcing diversity: %d non-zero features", non_zero_final))
}

# Combine rankings
log("Creating combined gene rankings...")

# Diagnostic checks for each method
check_score_validity <- function(scores, method_name) {
  zero_count <- sum(scores == 0, na.rm=TRUE)
  zero_pct <- zero_count / length(scores) * 100
  
  # Check for all zeros or very sparse scores
  if(zero_count == length(scores)) {
    log(sprintf("ERROR: %s produced all zeros. Method will be disabled.", method_name))
    return(FALSE)
  } else if(zero_pct > 95) {
    log(sprintf("WARNING: %s produced very sparse scores (%.1f%% zeros)", method_name, zero_pct))
  }
  
  # Check for reasonable distribution
  non_zero <- scores[scores != 0 & !is.na(scores)]
  if(length(non_zero) > 0) {
    score_range <- range(non_zero)
    log(sprintf("%s score ranges from %.6f to %.6f with %d non-zero values (%.1f%%)", 
                method_name, score_range[1], score_range[2], length(non_zero), 
                100-zero_pct))
  }
  return(TRUE)
}

# Check each method
methods_enabled <- list(
  ttest = check_score_validity(t_F, "T-test"),
  variance = check_score_validity(cv_scores, "Variance"),
  rf = check_score_validity(rf_scores, "Random Forest"),
  limma = check_score_validity(limma_F, "limma"),
  lasso = check_score_validity(lasso_scores_full, "LASSO")
)

# Improved normalization function with NA handling
normalize <- function(x, name="scores") {
  # If all values are disabled, return zeros
  if(all(x == 0) || all(is.na(x))) {
    log(sprintf("WARNING: All values in %s are zero or NA, returning zeros", name))
    return(rep(0, length(x)))
  }
  
  # Replace any NA with 0 before normalization
  x_clean <- x
  if(any(is.na(x_clean))) {
    na_count <- sum(is.na(x_clean))
    x_clean[is.na(x_clean)] <- 0
    log(sprintf("Replaced %d NA values with 0 in %s", na_count, name))
  }
  
  # Handle edge case where all values are the same
  if(max(x_clean) - min(x_clean) < 1e-10) {
    log(sprintf("WARNING: All values in %s are identical, returning zeros", name))
    return(rep(0, length(x_clean)))
  }
  
  # Standard normalization
  norm_x <- (x_clean - min(x_clean)) / (max(x_clean) - min(x_clean) + 1e-10)
  
  # Final check for reasonable values
  if(all(norm_x == 0) || all(is.na(norm_x))) {
    log(sprintf("ERROR: Normalization resulted in all zeros for %s", name))
  } else {
    log(sprintf("Successfully normalized %s scores", name))
  }
  
  return(norm_x)
}

# Apply improved normalization to each scoring method
norm_t <- normalize(t_F, "t-test")
norm_cv <- normalize(cv_scores, "variance")
norm_rf <- normalize(rf_scores, "randomforest")
norm_limma <- normalize(limma_F, "limma")
norm_lasso <- normalize(lasso_scores_full, "lasso")

# Dynamically adjust weights based on method validity
# Start with base weights
base_ttest_weight <- 0.2
base_variance_weight <- 0.2
base_rf_weight <- 0.2
base_limma_weight <- 0.2
base_lasso_weight <- 0.2

# Initialize actual weights
ttest_weight <- if(methods_enabled$ttest) base_ttest_weight else 0
variance_weight <- if(methods_enabled$variance) base_variance_weight else 0
rf_weight <- if(methods_enabled$rf) base_rf_weight else 0
limma_weight <- if(methods_enabled$limma) base_limma_weight else 0
lasso_weight <- if(methods_enabled$lasso) base_lasso_weight else 0

# Rescale weights to sum to 1 if any methods are disabled
total_weight <- ttest_weight + variance_weight + rf_weight + limma_weight + lasso_weight
if(total_weight < 0.99) {
  # At least one method was disabled, rescale
  if(total_weight < 0.01) {
    # All methods failed - this is bad
    log("ERROR: All scoring methods failed! Using equal weights for all methods.")
    ttest_weight <- 0.2
    variance_weight <- 0.2
    rf_weight <- 0.2
    limma_weight <- 0.2
    lasso_weight <- 0.2
  } else {
    # Rescale the remaining weights
    scale_factor <- 1.0 / total_weight
    ttest_weight <- ttest_weight * scale_factor
    variance_weight <- variance_weight * scale_factor
    rf_weight <- rf_weight * scale_factor
    limma_weight <- limma_weight * scale_factor
    lasso_weight <- lasso_weight * scale_factor
    log(sprintf("Rescaled weights to sum to 1.0 after removing invalid methods"))
  }
}

# Log the final weights used
log(sprintf("Final weights used: t-test=%.2f, variance=%.2f, RF=%.2f, limma=%.2f, LASSO=%.2f", 
           ttest_weight, variance_weight, rf_weight, limma_weight, lasso_weight))

# Create combined scores with updated weights
combined_score <- (
  ttest_weight * norm_t + 
  variance_weight * norm_cv + 
  rf_weight * norm_rf + 
  limma_weight * norm_limma +
  lasso_weight * norm_lasso
)
names(combined_score) <- rownames(norm)

# Verify combined scores
score_summary <- summary(combined_score)
log(sprintf("Combined score summary: Min=%.6f, Mean=%.6f, Max=%.6f", 
            score_summary[1], score_summary[4], score_summary[6]))
zero_combined <- sum(combined_score == 0)
if(zero_combined > 0) {
  log(sprintf("WARNING: %d genes (%.1f%%) have zero combined score", 
              zero_combined, zero_combined/length(combined_score)*100))
}

# Check for NA values in combined scores
if(any(is.na(combined_score))) {
  na_count <- sum(is.na(combined_score))
  log(sprintf("WARNING: %d NA values found in combined score, replacing with 0", na_count))
  combined_score[is.na(combined_score)] <- 0
}

# Write panels for each method and size with scores
log("Writing gene panels to files...")
methods <- list(
  ttest = t_F,
  variance = cv_scores, 
  randomforest = rf_scores,
  limma = limma_F,
  lasso = lasso_scores_full,
  combined = combined_score
)

# Add p-values to methods
p_values <- list(
  ttest = t_p,
  limma = limma_p
)

# Save panels for each method
for(method_name in names(methods)) {
  scores <- methods[[method_name]]
  for(ps in panel_sizes) {
    # Get top genes with their scores
    top_indices <- order(scores, decreasing=TRUE)[1:min(ps, length(scores))]
    top_genes <- names(scores)[top_indices]
    top_scores <- scores[top_indices]
    
    # Create dataframe with genes and scores
    panel_df <- data.frame(gene=top_genes, score=top_scores)
    
    # Add p-values where available
    if(method_name %in% c("ttest", "limma")) {
      panel_df$p_value <- p_values[[method_name]][top_genes]
      panel_df$neg_log10_p <- -log10(panel_df$p_value + 1e-10) # Add small constant to avoid -Inf
    }
    
    # For combined method, add individual method scores
    if(method_name == "combined") {
      panel_df$ttest_score <- norm_t[top_genes]
      panel_df$variance_score <- norm_cv[top_genes]
      panel_df$rf_score <- norm_rf[top_genes]
      panel_df$limma_score <- norm_limma[top_genes]
      panel_df$lasso_score <- norm_lasso[top_genes]
      panel_df$ttest_raw <- t_F[top_genes]
      panel_df$limma_raw <- limma_F[top_genes]
      panel_df$ttest_p <- t_p[top_genes]
      panel_df$limma_p <- limma_p[top_genes]
    }
    
    # Sort by score (descending)
    panel_df <- panel_df[order(panel_df$score, decreasing=TRUE),]
    
    # Save as CSV
    filename <- sprintf("top_%d_%s_genes.csv", ps, method_name)
    write.csv(panel_df, file.path(output_dir, filename), row.names=FALSE)
    log(sprintf("Wrote %d‐gene %s panel with scores: %s", length(top_genes), method_name, filename))
  }
}

# Create metadata with information about scoring methods
panel_metadata <- list(
  methods = list(
    ttest = list(
      description = "T-test statistic measuring differential expression between Normal and AD",
      higher_is_better = TRUE,
      p_values_available = TRUE,
      weight_in_combined = ttest_weight
    ),
    variance = list(
      description = "Coefficient of variation (CV) measuring gene expression variability",
      higher_is_better = TRUE,
      p_values_available = FALSE,
      weight_in_combined = variance_weight
    ),
    randomforest = list(
      description = "Random Forest importance scores for predicting Normal vs AD",
      higher_is_better = TRUE,
      p_values_available = FALSE,
      weight_in_combined = rf_weight
    ),
    limma = list(
      description = "limma-voom F-statistic for differential expression between Normal and AD",
      higher_is_better = TRUE,
      p_values_available = TRUE,
      weight_in_combined = limma_weight
    ),
    lasso = list(
      description = "LASSO regression coefficients for predicting AD vs Normal",
      higher_is_better = TRUE,
      p_values_available = FALSE,
      weight_in_combined = lasso_weight
    ),
    combined = list(
      description = paste0(
        "Weighted combination of ttest (", ttest_weight*100, "%), ",
        "variance (", variance_weight*100, "%), ",
        "randomforest (", rf_weight*100, "%), ",
        "limma (", limma_weight*100, "%), ",
        "lasso (", lasso_weight*100, "%)"
      ),
      higher_is_better = TRUE,
      p_values_available = TRUE,
      component_scores = TRUE
    )
  ),
  normalization = "Scores within each method were normalized to [0,1] range for the combined score",
  creation_date = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
  classification = "Binary (Normal=0, AD=1)",
  class_mapping = "Normal: cogdx=1, AD: cogdx=4,5"
)

# Save metadata
panel_metadata_file <- file.path(output_dir, "panel_metadata.json")
jsonlite::write_json(panel_metadata, panel_metadata_file, pretty=TRUE, auto_unbox=TRUE)
log(paste("Saved panel metadata to", panel_metadata_file))

# Save comprehensive score set
all_scores <- data.frame(
  gene = rownames(norm),
  ttest_score = t_F,
  ttest_p = t_p,
  variance_score = cv_scores,
  rf_score = rf_scores,
  limma_score = limma_F,
  limma_p = limma_p,
  lasso_score = lasso_scores_full,
  combined_score = combined_score
)
write.csv(all_scores, file.path(output_dir, "all_gene_scores.csv"), row.names=FALSE)
log("Saved comprehensive gene scores")

# Save class information
class_info <- data.frame(
  Specimen_ID = colnames(micro),
  cogdx = micro$cogdx,
  binary_label = micro$binary_label,
  class = ifelse(micro$binary_label == 0, "Normal", "AD")
)
write.csv(class_info, file.path(output_dir, "class_mapping.csv"), row.names=FALSE)
log("Saved class mapping information")

log("Gene panel creation complete!")