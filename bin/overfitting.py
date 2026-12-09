import pandas as pd
"""
Overfitting detection utilities for machine learning model evaluation.

This module provides functions to assess potential overfitting in machine learning
models by comparing training and validation performance metrics.
"""

def possible_overfitting(grid, model_name):
    """
    Evaluate potential overfitting by comparing train/validation performance.

    Analyzes cross-validation results from grid/random search to identify
    performance gaps between training and validation sets. Large gaps in
    negative log loss or accuracy may indicate overfitting. Results are
    saved to a TSV file and printed to stdout.

    Args:
        grid (GridSearchCV or RandomizedSearchCV): Fitted search object with
            cv_results_ containing:
            - mean_train_neg_log_loss: Average training neg log loss
            - mean_test_neg_log_loss: Average validation neg log loss
            - mean_train_accuracy: Average training accuracy
            - mean_test_accuracy: Average validation accuracy
        model_name (str): Model identifier for output filename

    Returns:
        None

    Side Effects:
        - Writes '{model_name}_cv_results.tsv' with full CV results
        - Prints a formatted overfitting diagnostic report to stdout

    Example Output:
        ============================================================
        Best model train neg_log_loss: 0.1234
        Best model validation neg_log_loss: 0.1456
        neg_log_loss gap as indicator of possible overfitting: 0.0222
        ----------
        Best model train accuracy: 0.9500
        Best model validation accuracy: 0.9200
        Accuracy gap as an indicator of possible overfitting: 0.0300
        ============================================================

    Notes:
        - Smaller gaps indicate better generalization
        - Large gaps (e.g., >0.05 for log loss, >0.10 for accuracy) may
          suggest overfitting
        - Consider using regularization or simpler models if significant
          overfitting is detected
    """

    metrics = 'neg_log_loss'

    results_df = pd.DataFrame(grid.cv_results_)
    results_df.to_csv(f'{model_name}_cv_results.tsv', sep='\t', index=True)
    best_idx = grid.best_index_

    train_score = results_df.loc[best_idx, 'mean_train_neg_log_loss']
    val_score = results_df.loc[best_idx, 'mean_test_neg_log_loss']
    score_diff = abs(train_score - val_score)

    print(f'{'=' * 60}')
    print(f'Best model train {metrics} : {-train_score:.4f}')
    print(f'Best model validation {metrics} : {-val_score:.4f}')
    print(f'neg_log_loss gap as indicator of possible overfitting: {score_diff:.4f}')

    train_accuracy = results_df.loc[best_idx, 'mean_train_accuracy']
    val_accuracy = results_df.loc[best_idx, 'mean_test_accuracy']
    accuracy_diff = abs(train_accuracy - val_accuracy)
    print(f'{'-' * 10}')
    print(f'Best model train accuracy: {train_accuracy:.4f}')
    print(f'Best model validation accuracy: {val_accuracy:.4f}')
    print(f'Accuracy gap as indicator of possible overfitting: {accuracy_diff:.4f}')
    print(f'{'=' * 60}')


