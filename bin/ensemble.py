import sys
import random
import warnings
import pandas as pd
import numpy as np
import overfitting as of
from sklearn.svm import SVC
import calibration_selection as cal_sel
from lopit_utils import parameters_of_interest
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

seed=79
np.random.seed(seed)
random.seed(seed)

warnings.filterwarnings('ignore')

"""
Stacking ensemble classifier for protein subcellular localization prediction.

This module implements a stacking ensemble that combines SVM and Random Forest
base estimators with a meta-classifier (Random Forest). The stacking approach
leverages strengths of multiple algorithms for improved prediction accuracy and
robustness in LOPIT protein localization tasks.

Key Features:
- Stacking architecture: SVM base estimator with RF meta-learner
- Nested cross-validation for base estimator predictions
- Independent hyperparameter tuning for meta-classifier
- Optional probability calibration for the final ensemble
- Automatic overfitting detection
- Reproducible results via fixed random seed

Architecture:
    Base Layer: SVM (with pre-tuned hyperparameters)
    Meta Layer: Random Forest (hyperparameter tuned via grid search)
    Stacking CV: 5-fold stratified for generating meta-features
"""


meta_params = {
    'RF': {'final_estimator__n_estimators': [50, 75, 100, 125, 150,
                                              175, 200],
           'final_estimator__max_depth': [None, 10, 20, 30, 40, 50],
           'final_estimator__min_samples_split': [2, 3, 5],
           'final_estimator__min_samples_leaf': [1, 2, 3, 4, 6, 8],
           'final_estimator__max_features': ['log2', 'sqrt', 0.3, 0.5],
           'final_estimator__class_weight': ['balanced'],
           'final_estimator__bootstrap': [True]}}


def get_best_params(params, X_train, y_train, n_jobs, splits=5,
                    random_seed=seed):
    """
    Perform hyperparameter grid search for base estimators (SVM and RF).

    Conducts independent grid searches for SVM and Random Forest classifiers
    to identify optimal hyperparameters before building the stacking ensemble.
    Uses stratified K-fold cross-validation and optimizes for negative log loss.

    Args:
        params (dict): Nested dictionary of hyperparameter grids
            {classifier_name: {param_name: [values]}}
            Example: {'SVM': {'C': [1, 10], 'gamma': ['scale']},
                     'RF': {'n_estimators': [50, 100]}}
        X_train (array-like): Training features (n_samples, n_features)
        y_train (array-like): Training labels (n_samples,)
        n_jobs (int): Number of parallel jobs for GridSearchCV
        splits (int): Number of CV folds (default: 5)
        random_seed (int): Random seed for reproducibility (default: 79)

    Returns:
        dict: Best hyperparameters per classifier
            {classifier_name: {param_name: best_value}}
        - Prints grid search progress for each classifier
        - Might take significant time for large parameter grids

    Notes:
        - Uses stratified K-fold to maintain class proportions
        - Optimizes for 'neg_log_loss' metric
        - Also tracks 'accuracy' but doesn't use for model selection
    """

    base_model = {'SVM':SVC(random_state=random_seed),
                  'RF':RandomForestClassifier(random_state=random_seed)}
    best_params_by_model = {}

    for classifier, params in params.items():
        model = base_model[classifier]
        cv_strategy = StratifiedKFold(n_splits=splits,
                                      shuffle=True,
                                      random_state=random_seed)
        grid = GridSearchCV(model,
                            param_grid=params,
                            cv=cv_strategy,
                            scoring=['neg_log_loss', 'accuracy'],
                            refit='neg_log_loss',
                            n_jobs=n_jobs,
                            pre_dispatch='2*n_jobs',
                            verbose=1,
                            return_train_score=True)

        grid.fit(X_train, y_train)
        best_params_by_model[classifier] = grid.best_params_

    return best_params_by_model


def create_ensemble(X_train, y_train, X_val, y_val, metaclassifier,
                    n_jobs, calibration, params=None, random_seed=seed):
    """
    Create and train the stacked ensemble with optional calibration.

    Builds a two-layer stacking classifier using SVM as base estimator and
    Random Forest as meta-learner. The base estimator predictions (from nested
    CV) become features for the meta-classifier. Conducts grid search to
    optimize meta-classifier hyperparameters.

    Stacking Process:
        1. SVM base model generates CV predictions on training data
        2. Meta-classifier (RF) trains on SVM predictions plus original features
        3. Grid search optimizes meta-classifier hyperparameters
        4. Optional: Calibrate final ensemble probabilities on the validation set

    Args:
        X_train (array-like): Training features (n_samples, n_features)
        y_train (array-like): Training labels (n_samples,)
        X_val (array-like): Validation features for calibration (n_samples, n_features)
        y_val (array-like): Validation labels for calibration (n_samples,)
        metaclassifier (str): Meta-classifier type ('RF' for Random Forest)
        n_jobs (int): Number of parallel jobs for GridSearchCV
        calibration (bool): If True, calibrate probabilities on validation set
        params (dict or None): Pre-tuned hyperparameters for base estimators
            {classifier_name: {param_name: value}}. If None, performs grid
            search (default: None)
        random_seed (int): Random seed for reproducibility (default: 79)

    Returns:
        tuple: (stacking_model, best_params_df, x_val_proba, stats)
            - stacking_model: Fitted StackingClassifier (calibrated if calibration=True)
            - best_params_df (DataFrame): Best meta-classifier hyperparameters
              with columns ['Value', 'Classifier']
            - x_val_proba (array or None): Validation set predicted probabilities
              if calibration=True, else None
            - stats (dict): Performance statistics including:
                * 'accuracy_train': Mean CV training accuracy
                * 'train_std': Std dev of CV training accuracy
                * 'accuracy_val': Mean CV validation accuracy (if calibration=True)
                * 'val_std': Std dev of CV validation accuracy (if calibration=True)
        - Prints ensemble creation progress and architecture details
        - Prints parameter information
        - Writes 'StackClassifier_cv_results.tsv' with grid search results
        - Prints overfitting diagnostic (train/val performance gap)
        - Prints CV accuracy statistics

    Raises:
        SystemExit: If calibration=True and any class in y_val has ≤3 samples
            (insufficient for CV in calibration)

    Notes:
        - Stacking uses 5-fold stratified CV for base estimator predictions
        - Meta-classifier grid search uses separate 5-fold CV (different seed)
        - Grid search optimizes for 'neg_log_loss' metric
        - Calibration does NOT handle imbalance (handle_imbalance=False)
        - All random operations use specified seed for reproducibility
        - Currently only supports SVM as base estimator
    """

    # initialize the classifiers using the best parameters from gridsearch
    if params is None: # grid search done in the main function
        params = get_best_params(params, X_train, y_train, n_jobs, splits=5)
    print('params are:\n', params)
    svm_clf = SVC(**params['SVM'],
                  random_state=random_seed)
    #rf_clf = RandomForestClassifier(**params['RF'],
                                    # random_state=42)

    print(f'{'='*60}\nCreating ensemble by stacking SMV and RF.\n'
          f'Ensemble is using CV...\n{'='*60}')
    print(f'Meta estimator is: {metaclassifier}')

    if metaclassifier == 'RF':
        metaclassifier = RandomForestClassifier(random_state=random_seed)
        metaparams = meta_params['RF']
    else:
        metaclassifier = None
        metaparams = None

    cv_strategy = StratifiedKFold(n_splits=5,
                                  shuffle=True,
                                  random_state=random_seed)

    sclf = StackingClassifier(estimators=[('SVM', svm_clf)],
                              final_estimator=metaclassifier,
                              cv=cv_strategy,
                              n_jobs=n_jobs)

    cv_grid = StratifiedKFold(n_splits=5,
                              shuffle=True,
                              random_state=random_seed)

    grid = GridSearchCV(estimator=sclf,
                        param_grid=metaparams,
                        cv=cv_grid,
                        scoring=['neg_log_loss', 'accuracy'],
                        refit='neg_log_loss',
                        n_jobs=n_jobs,
                        pre_dispatch='2*n_jobs',
                        verbose=0,
                        return_train_score=True)

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # check for possible overfitting
    _ = of.possible_overfitting(grid=grid,
                                model_name='StackClassifier')

    # best parameters
    best_params = parameters_of_interest(searched_parameters=params,
                                         estimated_parameters=grid)

    best_params_df = pd.DataFrame.from_dict(best_params,
                                            orient='index',
                                            columns=['Value'])

    best_params_df.index.name = 'Parameter'
    best_params_df['Classifier'] = 'StackMetaclassifier-> RF'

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
                                                        handle_imbalance=False,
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



