library(dplyr)
library(ggplot2)
library(randomForest)
library(pROC)

# Load data
bdc_data <- read.csv("data/multi_bdc_data.csv")

# ============================================================================
# FEATURE ENGINEERING (WITH SECTOR FIX)
# ============================================================================

bdc_data <- bdc_data %>%
  mutate(
    # Time-based
    years_since_entry = 2025 - Entry_Year,
    
    # Clean sectors (combine rare ones)
    Sector_clean = case_when(
      Sector %in% c("Software", "Healthcare", "Consumer", "Financial Svcs",
                    "Business Svcs", "Retail", "Energy", "Industrials",
                    "Insurance", "Media", "Telecom", "Pharma", "Tech",
                    "Cybersecurity", "Healthcare Tech", "EdTech") ~ as.character(Sector),
      TRUE ~ "Other"
    ),
    
    # Deal size categories
    deal_size_category = case_when(
      Entry_Cost_MM >= 300 ~ "Large",
      Entry_Cost_MM >= 100 ~ "Mid",
      Entry_Cost_MM >= 50 ~ "Small",
      TRUE ~ "Micro"
    ),
    
    # Rate buckets
    rate_bucket = case_when(
      Interest_Rate_Pct >= 12 ~ "High",
      Interest_Rate_Pct >= 10 ~ "Medium",
      Interest_Rate_Pct >= 8 ~ "Low",
      TRUE ~ "Very Low"
    ),
    
    # Binary outcomes
    is_performing = ifelse(Status == "Performing", 1, 0),
    is_distressed = ifelse(Status %in% c("Distressed", "Bankruptcy", 
                                         "Write-off", "Restructuring", 
                                         "Restructured", "Liquidation"), 1, 0),
    achieved_return = ifelse(Implied_MOIC > 1.0, 1, 0),
    
    # Convert to factors
    Sector_clean = as.factor(Sector_clean),
    Lender = as.factor(Lender),
    Status = as.factor(Status),
    deal_size_category = as.factor(deal_size_category),
    rate_bucket = as.factor(rate_bucket)
  )

# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================

set.seed(123)
train_index <- sample(1:nrow(bdc_data), 0.8 * nrow(bdc_data))
train_data <- bdc_data[train_index, ]
test_data <- bdc_data[-train_index, ]

cat("Training:", nrow(train_data), "| Test:", nrow(test_data), "\n")

# ============================================================================
# MODEL 1: LINEAR REGRESSION
# ============================================================================

lm_model <- lm(Implied_MOIC ~ Sector_clean + Interest_Rate_Pct + 
                 Entry_Cost_MM + years_since_entry,
               data = train_data)

# Predictions
test_data$pred_moic_lm <- predict(lm_model, test_data)

# Metrics
lm_rmse <- sqrt(mean((test_data$Implied_MOIC - test_data$pred_moic_lm)^2))
lm_r2 <- cor(test_data$Implied_MOIC, test_data$pred_moic_lm)^2

cat("\n=== LINEAR REGRESSION ===\n")
cat("R²:", round(lm_r2, 3), "\n")
cat("RMSE:", round(lm_rmse, 3), "\n")

# ============================================================================
# MODEL 2: RANDOM FOREST
# ============================================================================

rf_model <- randomForest(
  Implied_MOIC ~ Sector_clean + Interest_Rate_Pct + Entry_Cost_MM + years_since_entry,
  data = train_data,
  ntree = 500,
  importance = TRUE
)

# Predictions
test_data$pred_moic_rf <- predict(rf_model, test_data)

# Metrics
rf_rmse <- sqrt(mean((test_data$Implied_MOIC - test_data$pred_moic_rf)^2))
rf_r2 <- cor(test_data$Implied_MOIC, test_data$pred_moic_rf)^2

cat("\n=== RANDOM FOREST ===\n")
cat("R²:", round(rf_r2, 3), "\n")
cat("RMSE:", round(rf_rmse, 3), "\n")

# Feature importance
importance(rf_model)
varImpPlot(rf_model, main = "Feature Importance")

# ============================================================================
# MODEL 3: DISTRESS CLASSIFICATION
# ============================================================================

logit_model <- glm(is_distressed ~ Sector_clean + Interest_Rate_Pct + 
                     Entry_Cost_MM + years_since_entry,
                   family = binomial,
                   data = train_data)

# Predictions
test_data$pred_distress_prob <- predict(logit_model, test_data, type = "response")
test_data$pred_distressed <- ifelse(test_data$pred_distress_prob > 0.5, 1, 0)

# Confusion matrix
conf_matrix <- table(Predicted = test_data$pred_distressed, 
                     Actual = test_data$is_distressed)
print(conf_matrix)

accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)

# ROC
roc_obj <- roc(test_data$is_distressed, test_data$pred_distress_prob)
plot(roc_obj, main = "ROC Curve - Distress Prediction")

cat("\n=== DISTRESS CLASSIFIER ===\n")
cat("Accuracy:", round(accuracy, 3), "\n")
cat("AUC:", round(auc(roc_obj), 3), "\n")

# ============================================================================
# MODEL 4: CLUSTERING
# ============================================================================

cluster_data <- bdc_data %>%
  select(Interest_Rate_Pct, Entry_Cost_MM, Implied_MOIC, years_since_entry) %>%
  na.omit() %>%
  scale()

set.seed(123)
kmeans_model <- kmeans(cluster_data, centers = 4, nstart = 25)

bdc_data$cluster <- NA
bdc_data$cluster[as.numeric(rownames(cluster_data))] <- kmeans_model$cluster

# Profile clusters
cluster_summary <- bdc_data %>%
  filter(!is.na(cluster)) %>%
  group_by(cluster) %>%
  summarise(
    count = n(),
    avg_moic = round(mean(Implied_MOIC), 2),
    avg_interest = round(mean(Interest_Rate_Pct), 2),
    avg_size = round(mean(Entry_Cost_MM), 1),
    pct_distressed = round(mean(is_distressed) * 100, 1)
  )

cat("\n=== CLUSTERING ===\n")
print(cluster_summary)

# ============================================================================
# FINAL SUMMARY
# ============================================================================

cat("============================================================\n")
cat("         MODELING COMPLETE - RESULTS SUMMARY\n")
cat("============================================================\n\n")

cat("Dataset: 760 deals\n")
cat("Training: 608 | Testing: 152\n\n")

cat("LINEAR REGRESSION (MOIC Prediction):\n")
cat("  R²:", round(lm_r2, 3), "\n")
cat("  RMSE:", round(lm_rmse, 3), "\n\n")

cat("RANDOM FOREST (MOIC Prediction):\n")
cat("  R²:", round(rf_r2, 3), "\n")
cat("  RMSE:", round(rf_rmse, 3), "\n\n")

cat("DISTRESS CLASSIFIER:\n")
cat("  Accuracy:", round(accuracy * 100, 1), "%\n")
cat("  AUC:", round(auc(roc_obj), 3), "\n\n")

cat("CLUSTERING: 4 distinct deal archetypes identified\n\n")

cat("✅ ALL MODELS BUILT SUCCESSFULLY!\n")
cat("✅ Ready for dashboard integration!\n")

# Save everything
save(lm_model, rf_model, logit_model, kmeans_model, 
     bdc_data, test_data, train_data,
     file = "bdc_complete_analysis.RData")

cat("\n✅ Analysis saved to: bdc_complete_analysis.RData\n")