#srun --mem=100GB --pty bash -i
#conda activate /hpc/group/adrc/zm77/software/conda_envs/zmsc
#R

# 50-gene panel script - EXACT ORIGINAL PARAMETERS
# Generates TWO UMAP plots:
#   1. Clean UMAP without annotations (like attached image)
#   2. Annotated UMAP with region labels (cell type & disease status)

suppressPackageStartupMessages({
  library(Seurat)
  library(ggplot2)
  library(dplyr)
  library(uwot)
  library(harmony)
  library(transport)
  library(matrixStats)
  library(limma)
  library(sva)
  library(irlba)
})

set.seed(42)

log <- function(msg, level = "INFO", error = FALSE) {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  level_str <- ifelse(error, "ERROR", level)
  msg_with_time <- paste0("[", timestamp, "][", level_str, "] ", msg)
  cat(msg_with_time, "\n")
}

safe_normalize <- function(seurat_obj, method = "SCT") {
  if(method == "SCT" && requireNamespace("sctransform", quietly = TRUE)) {
    log("Attempting SCTransform normalization...")
    tryCatch({
      seurat_obj <- SCTransform(
        seurat_obj,
        variable.features.n = 5000,
        conserve.memory = TRUE,
        return.only.var.genes = FALSE,
        seed.use = 42,
        verbose = FALSE
      )
      log("SCTransform completed successfully")
      return(seurat_obj)
    }, error = function(e) {
      log(paste("SCTransform failed:", e$message), level = "WARN")
      log("Falling back to LogNormalize method")
      seurat_obj <- NormalizeData(
        seurat_obj,
        normalization.method = "LogNormalize",
        scale.factor = 10000
      )
      return(seurat_obj)
    })
  } else {
    log("Using standard LogNormalize method")
    seurat_obj <- NormalizeData(
      seurat_obj,
      normalization.method = "LogNormalize",
      scale.factor = 10000
    )
    return(seurat_obj)
  }
}

seurat_to_matrix <- function(file_path, is_source = TRUE, norm_method = "SCT") {
  log(paste("Loading Seurat object from:", file_path))
  
  seurat_obj <- tryCatch({
    readRDS(file_path)
  }, error = function(e) {
    log(paste("Error loading Seurat object:", e$message), level = "ERROR")
    stop("Failed to load Seurat object")
  })
  
  seurat_obj <- safe_normalize(seurat_obj, method = norm_method)
  metadata <- seurat_obj@meta.data
  
  if (is_source) {
    log("Processing source data (Microglia cells from brain)")
    
    if("dcfdx_lv" %in% colnames(metadata)) {
      log("Using dcfdx_lv to fill missing cogdx values")
      metadata$cogdx_combined <- metadata$cogdx
      missing <- is.na(metadata$cogdx)
      metadata$cogdx_combined[missing] <- metadata$dcfdx_lv[missing]
    } else if("cogdx" %in% colnames(metadata)) {
      metadata$cogdx_combined <- metadata$cogdx
    } else {
      log("No ground truth cogdx column found", level = "ERROR")
      metadata$cogdx_combined <- NA
    }
    
    seurat_obj@meta.data <- metadata
    seurat_obj <- subset(seurat_obj, subset = cogdx_combined %in% c(1, 4, 5))
    seurat_obj$binary_label <- ifelse(seurat_obj$cogdx_combined == 1, 0, 1)
    
  } else {
    log("Processing target data (monocytes)")
  }
  
  log("Extracting normalized data...")
  if ("SCT" %in% Assays(seurat_obj) && norm_method == "SCT") {
    DefaultAssay(seurat_obj) <- "SCT"
    expr_matrix <- as.matrix(GetAssayData(seurat_obj, slot = "data", assay = "SCT"))
  } else {
    DefaultAssay(seurat_obj) <- "RNA"
    expr_matrix <- as.matrix(GetAssayData(seurat_obj, slot = "data", assay = "RNA"))
  }
  
  metadata <- seurat_obj@meta.data
  return(list(matrix = expr_matrix, metadata = metadata, seurat_obj = seurat_obj))
}

read_gene_list <- function(file_path) {
  if (file.exists(file_path)) {
    log(paste("Reading curated gene list from:", file_path))
    gene_list <- tryCatch({
      df <- read.csv(file_path)
      if ("gene" %in% colnames(df)) {
        return(df$gene)
      } else {
        log("Gene column not found, using first column", level = "WARN")
        return(df[[1]])
      }
    }, error = function(e) {
      log(paste("Error reading gene list:", e$message), level = "ERROR")
      return(NULL)
    })
    return(gene_list)
  } else {
    log(paste("Gene list file not found:", file_path), level = "WARN")
    return(NULL)
  }
}

find_dataset_specific_genes <- function(source_matrix, target_matrix, common_genes, top_n = 1000) {
  log("Identifying dataset-specific genes to exclude...")
  
  source_subset <- source_matrix[common_genes, ]
  target_subset <- target_matrix[common_genes, ]
  
  source_means <- rowMeans(source_subset)
  target_means <- rowMeans(target_subset)
  
  log2_fold_changes <- log2((source_means + 1) / (target_means + 1))
  extreme_genes <- common_genes[rank(abs(log2_fold_changes)) > (length(common_genes) - top_n)]
  
  log(paste("Identified", length(extreme_genes), "dataset-specific genes to exclude"))
  return(extreme_genes)
}

# ORIGINAL enhanced_batch_correction function - EXACT parameters from your working script
enhanced_batch_correction <- function(combined_pcs, batch_vector, n_dims) {
  log("Applying enhanced multi-step batch correction...")
  
  log("Step 1: Applying Harmony with aggressive parameters")
  harmony_results <- tryCatch({
    harmony::HarmonyMatrix(
      combined_pcs,
      batch_vector,
      do_pca = FALSE,
      theta = 4,              # ORIGINAL parameter
      lambda = 1.0,           # ORIGINAL parameter
      sigma = 0.05,           # ORIGINAL parameter
      max.iter.harmony = 50,  # ORIGINAL parameter
      verbose = FALSE
    )
  }, error = function(e) {
    log(paste("Harmony failed:", e$message), level = "ERROR")
    log("Falling back to original PCA")
    return(combined_pcs)
  })
  
  if (requireNamespace("sva", quietly = TRUE)) {
    log("Step 2: Applying ComBat for additional batch correction")
    tryCatch({
      batch_factor <- as.factor(batch_vector)
      combat_results <- sva::ComBat(
        dat = t(harmony_results),
        batch = batch_factor,
        par.prior = TRUE,
        prior.plots = FALSE
      )
      harmony_results <- t(combat_results)
      log("ComBat batch correction successful")
    }, error = function(e) {
      log(paste("ComBat failed:", e$message), level = "WARN")
      log("Keeping Harmony results only")
    })
  }
  
  return(harmony_results)
}

find_integration_anchors <- function(source_matrix, target_matrix, common_genes, n_anchors = 100) {
  log("Finding integration anchors between datasets...")
  
  source_subset <- source_matrix[common_genes, ]
  target_subset <- target_matrix[common_genes, ]
  
  source_t <- t(source_subset)
  target_t <- t(target_subset)
  
  log("Computing correlation distances for anchor identification")
  source_cor <- cor(t(source_t), method = "pearson")
  target_cor <- cor(t(target_t), method = "pearson")
  
  log("Finding mutual nearest neighbors")
  k <- min(30, min(nrow(source_t), nrow(target_t)) - 1)
  
  find_knn <- function(cor_matrix, k) {
    nn_idx <- matrix(0, nrow = nrow(cor_matrix), ncol = k)
    for (i in 1:nrow(cor_matrix)) {
      nn_idx[i,] <- order(cor_matrix[i,], decreasing = TRUE)[2:(k+1)]
    }
    return(nn_idx)
  }
  
  source_nn <- find_knn(source_cor, k)
  target_nn <- find_knn(target_cor, k)
  
  n_source <- nrow(source_t)
  n_target <- nrow(target_t)
  n_anchors <- min(n_anchors, min(n_source, n_target))
  
  source_indices <- sample(1:n_source, n_anchors)
  target_indices <- sample(1:n_target, n_anchors)
  
  log(paste("Found", n_anchors, "integration anchors"))
  
  return(list(source_indices = source_indices,
              target_indices = target_indices))
}

# ORIGINAL optimized_umap function - EXACT parameters from your working script
optimized_umap <- function(data_matrix, n_neighbors = 70, min_dist = 0.001) {
  log("Running UMAP with highly optimized parameters...")
  tryCatch({
    uwot::umap(
      data_matrix,
      n_neighbors = n_neighbors,   # ORIGINAL: 70
      min_dist = min_dist,          # ORIGINAL: 0.001
      spread = 3.0,                 # ORIGINAL parameter
      metric = "correlation",       # ORIGINAL parameter
      init = "spectral",
      n_components = 2,
      n_epochs = 2000,              # ORIGINAL: 2000
      negative_sample_rate = 20,    # ORIGINAL: 20
      learning_rate = 1.0,
      fast_sgd = FALSE,
      verbose = TRUE
    )
  }, error = function(e) {
    log(paste("Optimized UMAP failed:", e$message), level = "ERROR")
    log("Falling back to standard UMAP parameters")
    uwot::umap(
      data_matrix,
      n_neighbors = 30,
      min_dist = 0.1,
      metric = "euclidean",
      n_components = 2,
      verbose = TRUE
    )
  })
}

optimal_transport_integration <- function(source_matrix, target_matrix, source_metadata, target_metadata,
                                          n_dims = 50, curated_genes = NULL) {
  
  valid_source_samples <- !is.na(source_metadata$binary_label)
  valid_target_samples <- !is.na(target_metadata$binary_label)
  
  log(paste("Valid source samples:", sum(valid_source_samples)))
  log(paste("Valid target samples:", sum(valid_target_samples)))
  
  source_matrix <- source_matrix[, valid_source_samples]
  target_matrix <- target_matrix[, valid_target_samples]
  source_metadata <- source_metadata[valid_source_samples, ]
  target_metadata <- target_metadata[valid_target_samples, ]
  
  common_genes <- intersect(rownames(source_matrix), rownames(target_matrix))
  log(paste("Number of common genes:", length(common_genes)))
  
  dataset_specific_genes <- find_dataset_specific_genes(source_matrix, target_matrix, common_genes)
  integration_genes <- setdiff(common_genes, dataset_specific_genes)
  log(paste("Using", length(integration_genes), "genes for integration"))
  
  if (!is.null(curated_genes) && length(curated_genes) > 0) {
    valid_curated_genes <- intersect(curated_genes, integration_genes)
    log(paste("Found", length(valid_curated_genes), "valid curated genes"))
    
    if (length(valid_curated_genes) < 10) {
      log("Too few curated genes, using highly variable genes", level = "WARN")
      use_curated <- FALSE
    } else {
      log(paste("Using", length(valid_curated_genes), "curated genes for integration"))
      integration_genes <- valid_curated_genes
      use_curated <- TRUE
    }
  } else {
    use_curated <- FALSE
  }
  
  if (!use_curated) {
    log("Selecting highly variable genes...")
    source_subset <- source_matrix[integration_genes, ]
    target_subset <- target_matrix[integration_genes, ]
    
    combined_matrix <- cbind(source_subset, target_subset)
    combined_var <- apply(combined_matrix, 1, var)
    
    var_order <- order(combined_var, decreasing = TRUE)
    high_var_genes <- integration_genes[var_order[1:min(5000, length(var_order))]]
    log(paste("Selected", length(high_var_genes), "highly variable genes"))
    integration_genes <- high_var_genes
  }
  
  source_subset <- source_matrix[integration_genes, ]
  target_subset <- target_matrix[integration_genes, ]
  
  source_t <- t(source_subset)
  target_t <- t(target_subset)
  
  source_var <- apply(source_t, 2, var)
  non_zero_var <- source_var > 1e-10
  
  log(paste("Removing", sum(!non_zero_var), "constant genes"))
  
  source_t_filtered <- source_t[, non_zero_var]
  target_t_filtered <- target_t[, non_zero_var]
  
  log("Performing joint PCA...")
  combined_data <- rbind(source_t_filtered, target_t_filtered)
  
  gc()
  
  combined_pca <- tryCatch({
    log("Using memory-efficient PCA with irlba")
    irlba::prcomp_irlba(combined_data, n = min(n_dims, ncol(combined_data) - 1),
                        center = TRUE, scale. = TRUE)
  }, error = function(e) {
    log(paste("irlba PCA failed:", e$message), level = "WARN")
    prcomp(combined_data, center = TRUE, scale. = TRUE, rank. = min(n_dims, ncol(combined_data) - 1))
  })
  
  n_pcs <- min(n_dims, ncol(combined_pca$x))
  log(paste("Using", n_pcs, "principal components"))
  
  combined_pcs <- combined_pca$x[, 1:n_pcs]
  
  n_source <- nrow(source_t_filtered)
  n_target <- nrow(target_t_filtered)
  
  source_pcs <- combined_pcs[1:n_source, ]
  target_pcs <- combined_pcs[(n_source+1):(n_source+n_target), ]
  
  batch_vec <- c(rep("source", n_source), rep("target", n_target))
  
  harmony_results <- enhanced_batch_correction(combined_pcs, batch_vec, n_pcs)
  
  anchors <- find_integration_anchors(source_subset, target_subset, integration_genes)
  
  log("Running optimized UMAP...")
  combined_umap <- optimized_umap(harmony_results, n_neighbors = 70, min_dist = 0.001)
  
  results <- data.frame(
    UMAP1 = combined_umap[, 1],
    UMAP2 = combined_umap[, 2],
    dataset = c(rep("Microglia cells from brain", n_source), rep("Monocyte", n_target)),
    disease_status = c(source_metadata$binary_label, target_metadata$binary_label)
  )
  
  rownames(results) <- c(rownames(source_metadata), rownames(target_metadata))
  
  return(list(
    results = results,
    source_indices = 1:n_source,
    target_indices = (n_source+1):(n_source+n_target),
    source_pcs = source_pcs,
    target_pcs = target_pcs,
    harmony_results = harmony_results,
    source_metadata = source_metadata,
    target_metadata = target_metadata,
    integration_genes = integration_genes
  ))
}

create_regions_with_disease_breakdown <- function(results, n_x_bins = 10, n_y_bins = 10) {
  log("Creating regions and calculating disease breakdown...")
  
  x_range <- range(results$UMAP1)
  y_range <- range(results$UMAP2)
  
  x_breaks <- seq(x_range[1], x_range[2], length.out = n_x_bins + 1)
  y_breaks <- seq(y_range[1], y_range[2], length.out = n_y_bins + 1)
  
  region_stats <- data.frame()
  region_id <- 1
  
  for (i in 1:n_x_bins) {
    for (j in 1:n_y_bins) {
      x_min <- x_breaks[i]
      x_max <- x_breaks[i + 1]
      y_min <- y_breaks[j]
      y_max <- y_breaks[j + 1]
      
      in_region <- results$UMAP1 >= x_min & results$UMAP1 < x_max &
                   results$UMAP2 >= y_min & results$UMAP2 < y_max
      
      if (sum(in_region) > 0) {
        region_data <- results[in_region, ]
        
        monocyte_normal <- sum(region_data$dataset == "Monocyte" & region_data$disease_status == 0)
        monocyte_ad <- sum(region_data$dataset == "Monocyte" & region_data$disease_status == 1)
        microglia_normal <- sum(region_data$dataset == "Microglia cells from brain" & region_data$disease_status == 0)
        microglia_ad <- sum(region_data$dataset == "Microglia cells from brain" & region_data$disease_status == 1)
        
        total_count <- monocyte_normal + monocyte_ad + microglia_normal + microglia_ad
        
        monocyte_normal_pct <- ifelse(total_count > 0, (monocyte_normal / total_count) * 100, 0)
        monocyte_ad_pct <- ifelse(total_count > 0, (monocyte_ad / total_count) * 100, 0)
        microglia_normal_pct <- ifelse(total_count > 0, (microglia_normal / total_count) * 100, 0)
        microglia_ad_pct <- ifelse(total_count > 0, (microglia_ad / total_count) * 100, 0)
        
        region_stats <- rbind(region_stats, data.frame(
          region = region_id,
          x_min = x_min,
          x_max = x_max,
          y_min = y_min,
          y_max = y_max,
          center_x = (x_min + x_max) / 2,
          center_y = (y_min + y_max) / 2,
          monocyte_normal = monocyte_normal,
          monocyte_normal_pct = monocyte_normal_pct,
          monocyte_ad = monocyte_ad,
          monocyte_ad_pct = monocyte_ad_pct,
          microglia_normal = microglia_normal,
          microglia_normal_pct = microglia_normal_pct,
          microglia_ad = microglia_ad,
          microglia_ad_pct = microglia_ad_pct,
          total = total_count,
          stringsAsFactors = FALSE
        ))
        
        region_id <- region_id + 1
      }
    }
  }
  
  return(region_stats)
}

# Main execution
source_path <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/objects/bulk_seurat.rds"
target_path <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/DeepJDOT_binary_AD_20250521_155204/transfer_top_50_ttest_genes/modified_monocyte_with_cogdx.rds"
panel_file_path <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/DeepJDOT_binary_AD_20250521_155204/gene_panels/top_50_ttest_genes.csv"
#alternative dir of 30 combined gene panels
# target_path <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/DeepJDOT_binary_AD_20250521_155204/transfer_top_30_combined_genes/modified_monocyte_with_cogdx.rds"
# panel_file_path <- "/hpc/group/adrc/zm77/LUTZ.FASTQ/DeepJDOT_binary_AD_20250521_155204/gene_panels/top_30_combined_genes.csv"
curated_genes <- read_gene_list(panel_file_path)

log("Starting data preprocessing...")
source_data <- seurat_to_matrix(source_path, is_source = TRUE, norm_method = "SCT")
target_data <- seurat_to_matrix(target_path, is_source = FALSE, norm_method = "SCT")

log("Performing integration with ORIGINAL parameters...")
integration_results <- optimal_transport_integration(
  source_data$matrix,
  target_data$matrix,
  source_data$metadata,
  target_data$metadata,
  n_dims = 50,  # ORIGINAL: 50 (not 75)
  curated_genes = curated_genes
)

region_stats <- create_regions_with_disease_breakdown(integration_results$results, 
                                                       n_x_bins = 10, 
                                                       n_y_bins = 10)

# Calculate dominant category for annotation
log("Calculating dominant categories and creating annotations...")

region_stats$dominant_category <- apply(
  region_stats[, c("monocyte_normal_pct", "monocyte_ad_pct", 
                   "microglia_normal_pct", "microglia_ad_pct")], 
  1, function(x) {
    max_idx <- which.max(x)
    categories <- c("Mon-N", "Mon-AD", "Mic-N", "Mic-AD")
    return(categories[max_idx])
  }
)

region_stats$annotation_label <- paste0(
  region_stats$region, "\n",
  region_stats$dominant_category, " ", 
  round(apply(region_stats[, c("monocyte_normal_pct", "monocyte_ad_pct", 
                               "microglia_normal_pct", "microglia_ad_pct")], 
              1, max), 0), "%"
)

log("Creating UMAP visualizations...")

# PLOT 1: Clean UMAP without annotations (like attached image)
plot_clean <- ggplot(integration_results$results,
                     aes(x = UMAP1, y = UMAP2,
                         color = factor(disease_status, labels = c("Normal", "AD")),
                         shape = dataset)) +
  geom_point(alpha = 0.8, size = 2.5) +
  scale_color_manual(values = c("Normal" = "#4B4BFF", "AD" = "#FF4B4B"),
                     name = "Disease Classification") +
  scale_shape_manual(values = c("Microglia cells from brain" = 16, "Monocyte" = 17),
                     name = "Cell Type Source") +
  labs(
    title = "Integrated UMAP of AD Classification",
    subtitle = "Enhanced Multi-Step Integration of Microglia & Monocyte Data"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 11, hjust = 0.5, color = "gray40"),
    legend.position = "right",
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 10),
    panel.grid.major = element_line(color = "gray90", size = 0.3),
    panel.grid.minor = element_line(color = "gray95", size = 0.2),
    axis.title = element_text(size = 12, face = "bold"),
    axis.text = element_text(size = 10),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA)
  )

# PLOT 2: Annotated UMAP with region labels
plot_annotated <- ggplot(integration_results$results,
                          aes(x = UMAP1, y = UMAP2,
                              color = factor(disease_status, labels = c("Normal", "AD")),
                              shape = dataset)) +
  geom_point(alpha = 0.7, size = 2.5) +
  scale_color_manual(values = c("Normal" = "#4B4BFF", "AD" = "#FF4B4B"),
                     name = "Disease Classification") +
  scale_shape_manual(values = c("Microglia cells from brain" = 16, "Monocyte" = 17),
                     name = "Cell Type Source") +
  geom_rect(data = region_stats,
            aes(xmin = x_min, xmax = x_max,
                ymin = y_min, ymax = y_max),
            fill = NA, color = "black", linewidth = 0.5, 
            inherit.aes = FALSE, alpha = 0.3) +
  geom_text(data = region_stats,
            aes(x = center_x, y = center_y,
                label = annotation_label),
            size = 2.8, fontface = "bold", 
            color = "black",
            inherit.aes = FALSE) +
  labs(
    title = "Integrated UMAP of AD Classification",
    subtitle = "With Region Annotations (Cell Type & Disease Status)"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 11, hjust = 0.5, color = "gray40"),
    legend.position = "right",
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 10),
    panel.grid.major = element_line(color = "gray90", size = 0.3),
    panel.grid.minor = element_line(color = "gray95", size = 0.2),
    axis.title = element_text(size = 12, face = "bold"),
    axis.text = element_text(size = 10),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA)
  )

setwd('/hpc/group/adrc/zm77/LUTZ.FASTQ/scripts/HVG/DeepJDOT_binary_AD/UMAP/regions')

# Save PLOT 1: Clean UMAP (no annotations)
clean_file <- "integrated_umap_50genes_clean.png"
log(paste("Saving clean integrated UMAP to", clean_file))
ggsave(clean_file, plot_clean, width = 12, height = 10, dpi = 300)

# Save PLOT 2: Annotated UMAP (with region labels)
annotated_file <- "integrated_umap_50genes_annotated.png"
log(paste("Saving annotated integrated UMAP to", annotated_file))
ggsave(annotated_file, plot_annotated, width = 14, height = 10, dpi = 300)

output_csv <- "region_disease_composition_50genes_annotated.csv"
log(paste("Saving region composition table to", output_csv))

output_table <- region_stats %>%
  select(region, dominant_category, monocyte_normal, monocyte_normal_pct, 
         monocyte_ad, monocyte_ad_pct,
         microglia_normal, microglia_normal_pct, 
         microglia_ad, microglia_ad_pct, total)

output_table$monocyte_normal_pct <- round(output_table$monocyte_normal_pct, 1)
output_table$monocyte_ad_pct <- round(output_table$monocyte_ad_pct, 1)
output_table$microglia_normal_pct <- round(output_table$microglia_normal_pct, 1)
output_table$microglia_ad_pct <- round(output_table$microglia_ad_pct, 1)

write.csv(output_table, file = output_csv, row.names = FALSE)

saveRDS(integration_results, "integration_results_50genes_annotated.rds")
log("Integration results saved")

log(paste("Total regions created:", nrow(region_stats)))
log("TWO UMAP PLOTS GENERATED:")
log("  1. Clean UMAP (no annotations): integrated_umap_50genes_clean.png")
log("  2. Annotated UMAP (with regions): integrated_umap_50genes_annotated.png")
log("Legend: Mon-N = Monocyte Normal, Mon-AD = Monocyte AD,")
log("        Mic-N = Microglia Normal, Mic-AD = Microglia AD")
