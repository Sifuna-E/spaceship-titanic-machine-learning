# Validation Analysis

## 1. Original validation approach

The initial model evaluation used a stratified 80/20 train-validation split with random state 42. Stratification preserved the approximate target-class distribution in both partitions.

All preprocessing transformations were fitted using training data only and subsequently applied to the validation data.

## 2. Repeated stratified cross-validation

Repeated stratified cross-validation was conducted to examine whether model performance was stable across different data partitions.

The analysis reports mean accuracy and standard deviation across the validation folds.

## 3. Group-aware validation

Group-aware cross-validation was conducted to investigate whether passenger-related features resulted in overly optimistic performance when related passengers appeared in both training and validation partitions.

Passenger groups were kept together during splitting.

## 4. Results and interpretation

[Insert the actual validation results here.]

Discuss whether group-aware validation produced lower or more variable performance and what this indicates about generalisation.

## 5. Limitations

The different validation approaches represent different prediction scenarios. The random stratified split evaluates performance under a random passenger-level split, whereas group-aware validation evaluates generalisation to unseen passenger groups.

The results should therefore be interpreted in relation to the competition's prediction setting rather than assuming one validation approach is universally superior.
