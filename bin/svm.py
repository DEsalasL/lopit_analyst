import sys
import random
import numpy as np
import pandas as pd
from sklearn import svm
import overfitting as of
from sklearn.pipeline import Pipeline as mp
import calibration_selection as cal_sel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from lopit_utils import parameters_of_interest

seed=79
np.random.seed(seed)
random.seed(seed)

"""
Support Vector Machine hyperparameter tuning and calibration for protein localization.

This module implements SVM (Support Vector Classifier) training with comprehensive
hyperparameter optimization using GridSearchCV. Supports both RBF and linear kernels
with optional probability calibration for subcellular localization predictions.

Key Features:
- Grid search over kernel types (RBF, linear), C values, and gamma parameters
- 5-fold stratified cross-validation
- Automatic overfitting detection via performance gap analysis
- Optional probability calibration for improved confidence estimates
- Decision function score extraction for downstream analysis
- Reproducible results via fixed random seed
"""

def svm_hyperparams(X_train, y_train, X_val, y_val, n_jobs, calibration,
                    params, random_seed=seed):
    """
    Perform SVM hyperparameter optimization with optional calibration.

    Conducts exhaustive grid search over SVM hyperparameters using 5-fold
    stratified cross-validation. Optimizes for negative log loss while tracking
    accuracy. Optionally calibrates probability predictions using a separate
    validation set.

    Hyperparameters searched:
        - C: [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 20]
        - gamma: ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10, 100]
        - kernel: ['rbf', 'linear']
        - class_weight: ['balanced']
        - decision_function_shape: ['ovr'] (one-vs-rest)
        - probability: [True]

    Args:
        X_train (array-like): Training features (n_samples, n_features)
        y_train (array-like): Training labels (n_samples,)
        X_val (array-like): Validation features for calibration (n_samples, n_features)
        y_val (array-like): Validation labels for calibration (n_samples,)
        n_jobs (int): Number of parallel jobs for GridSearchCV
        calibration (bool): If True, calibrate probabilities on validation set
        random_seed (int): Random seed for reproducibility (default: 79)

    Returns:
        tuple: (model, best_params_df, x_val_proba, stats)
            - model: Fitted SVC (calibrated if calibration=True)
            - best_params_df (DataFrame): Best hyperparameters with columns
              ['Value', 'Classifier']
            - x_val_proba (array or None): Validation set predicted probabilities
              if calibration=True, else None
            - stats (dict): Performance statistics including:
                * 'accuracy_train': Mean CV training accuracy
                * 'train_std': Std dev of CV training accuracy
                * 'accuracy_val': Mean CV validation accuracy (if calibration=True)
                * 'val_std': Std dev of CV validation accuracy (if calibration=True)
        - Prints hyperparameter tuning progress and results
        - Writes 'SVM_cv_results.tsv' with full grid search results
        - Prints overfitting diagnostic (train/val performance gap)
        - Prints CV accuracy statistics

    Raises:
        SystemExit: If calibration=True and any class in y_val has ≤3 samples
            (insufficient for CV in calibration)

    Notes:
        - Grid search uses 'neg_log_loss' as a refit metric
        - Probability estimation enabled for all models (required for calibration)
        - Overfitting assessed by comparing train vs validation metrics
        - Calibration uses isotonic regression with imbalance handling
        - All random operations use specified seed for reproducibility
    """
    print(f'{'='*60}\nHyperparameter tuning for SVM ...\n{'='*60}')

    base_svm = svm.SVC()
    # pipeline
    pipeline = mp([('classifier', base_svm)])


    cv_strategy = StratifiedKFold(n_splits=5,
                                  shuffle=True,
                                  random_state=random_seed)

    # params = {'classifier__C': [0.0625, 0.125, 0.25, 0.5,
    #                            1, 2, 4, 8, 16, 20],
    #          'classifier__gamma': ['scale', 'auto', 0.001,
    #                                0.01, 0.1, 1, 10, 100],
    #          'classifier__kernel': ['rbf', 'linear'],
    #          'classifier__class_weight': ['balanced'],
    #          'classifier__decision_function_shape': ['ovr'],
    #          'classifier__probability': [True]}#,
    #          # 'classifier__max_iter': [100]


    grid = GridSearchCV(pipeline,
                        param_grid=params,
                        cv=cv_strategy,
                        scoring=['neg_log_loss', 'accuracy'],
                        refit='neg_log_loss',
                        n_jobs=n_jobs,
                        pre_dispatch='2*n_jobs',
                        verbose=1,
                        return_train_score=True)

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # check for possible overfitting
    _ = of.possible_overfitting(grid=grid, model_name='SVM')

    # best parameters
    best_params = parameters_of_interest(searched_parameters=params,
                                         estimated_parameters=grid)

    best_params_df = pd.DataFrame.from_dict(best_params,
                                            orient='index',
                                            columns=['Value'])
    best_params_df.index.name = 'Parameter'
    best_params_df['Classifier'] = 'SVM'

    # Get cross-validation training accuracy
    cv_results = pd.DataFrame(grid.cv_results_)
    best_index = grid.best_index_
    train_accuracy = cv_results.loc[best_index, 'mean_train_accuracy']

    if calibration:
        unique_classes, class_counts = np.unique(y_val, return_counts=True)
        min_class_size = min(class_counts)

        if min_class_size <= 3:
            print(f'Calibration set has classes with <= 3 samples and CV can not proceed. '
                  f'Minimum class size: {min_class_size}.\n'
                  f'Exiting program.')
            sys.exit(1)

        # calibrate the classifier
        calibrated_model, x_val_proba  = cal_sel.calibrated_classifier(
                                                        best_model=best_model,
                                                        X_val=X_val,
                                                        y_val=y_val,
                                                        handle_imbalance=True,
                                                        random_seed=random_seed)
        # validation accuracy for comparison
        val_accuracy = cv_results.loc[best_index, 'mean_test_accuracy']
        # Create stats dictionary
        stats = {'accuracy_train': train_accuracy,
                 'accuracy_val': val_accuracy,
                 'train_std': cv_results.loc[best_index, 'std_train_accuracy'],
                 'val_std': cv_results.loc[best_index, 'std_test_accuracy']}
        print(f'CV Training Accuracy: {train_accuracy:.4f} ± {stats['train_std']:.4f}')
        print(f'CV Validation Accuracy: {val_accuracy:.4f} ± {stats['val_std']:.4f}')
        return calibrated_model, best_params_df, x_val_proba, stats
    else:
        x_val_proba = None
        # Create stats dictionary
        stats = {'accuracy_train': train_accuracy,
                 'train_std': cv_results.loc[best_index, 'std_train_accuracy']}
        print(f'CV Training Accuracy: {train_accuracy:.4f} ± {stats['train_std']:.4f}')
        return best_model, best_params_df, x_val_proba, stats

