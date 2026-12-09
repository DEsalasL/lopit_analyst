import pandas as pd
import numpy as np
from typing import Optional
import gpu_memory_management as gmm

"""
GPU-accelerated PCA (via Truncated SVD) with automatic component selection.

This module provides GPU-based Principal Component Analysis using RAPIDS cuML's
TruncatedSVD with automatic component selection based on cumulative explained
variance. Includes GPU availability checking, memory management, and graceful
error handling.

Key Features:
- GPU-accelerated PCA via cuML TruncatedSVD (much faster than CPU)
- Automatic GPU availability detection
- Iterative component selection to reach desired variance threshold
- Memory cleanup after success or failure
- Error handling: a GPU failure falls back to CPU TruncatedSVD; None only if that also fails

PCA Use Cases in LOPIT:
- Dimensionality reduction before UMAP/clustering
- Feature extraction from high-dimensional TMT data
- Noise reduction while preserving signal
- Visualization of major sources of variation

Note: Uses TruncatedSVD (not full PCA) which is efficient for sparse/large data
and doesn't require centering (mean subtraction).
"""

def cpu_truncated_svd(df: pd.DataFrame, comp: float) -> Optional[pd.DataFrame]:
    """
    CPU TruncatedSVD with the same component search as the cuML path in
    gpu_pca_safe: float32 numeric columns, no centring, n raised from 1 until
    the summed explained variance ratio reaches comp or n passes
    min(rows, cols) - 1.

    ARPACK computes an exact truncated SVD; the sklearn default
    (randomized) is an approximation.

    Returns:
        DataFrame with columns 'PC1'..'PC{n}' and the index of df, or None
        if no number of components could be fitted.
    """
    from sklearn.decomposition import TruncatedSVD

    numeric = df.select_dtypes(include=[np.number]).astype('float32').values
    desired_variance = float(comp)
    max_components = max(1, min(numeric.shape[0], numeric.shape[1]) - 1)

    explained_variance_ratio_ = 0.0
    n_components = 1
    last_successful_n = 0
    while explained_variance_ratio_ < desired_variance and n_components <= max_components:
        try:
            svd = TruncatedSVD(n_components=n_components, algorithm='arpack',
                               random_state=0)
            svd.fit(numeric)
        except Exception as e:
            print(f"CPU PCA failed at n_components={n_components}: {e}")
            break
        explained_variance_ratio_ = float(svd.explained_variance_ratio_.sum())
        last_successful_n = n_components
        n_components += 1

    if last_successful_n == 0:
        return None

    svd = TruncatedSVD(n_components=last_successful_n, algorithm='arpack',
                       random_state=0)
    svd.fit(numeric)
    return pd.DataFrame(svd.transform(numeric), index=df.index,
                        columns=[f'PC{i+1}' for i in range(last_successful_n)])


def gpu_pca_safe(df: pd.DataFrame, dataset: str, comp: float = 0.99,
                 force_cpu: bool = False) -> Optional[pd.DataFrame]:
    """
    Perform GPU-accelerated PCA with automatic component selection.

    Executes Truncated SVD (equivalent to PCA without centering) on GPU,
    iteratively determining the minimum number of components needed to explain
    the desired cumulative variance. Automatically manages GPU memory.

    Algorithm:
        1. Check GPU availability (run CPU TruncatedSVD if unavailable)
        2. Convert DataFrame to cuDF
        3. Iteratively fit TruncatedSVD with increasing n_components:
           - Start with n_components=1
           - Fit SVD and check cumulative explained variance
           - Increment n_components until desired variance reached
           - Stop after n_components reaches min(n_samples, n_features) - 1
        4. Fit final model with optimal n_components
        5. Transform data and convert back to pandas
        6. Clean up GPU memory

    Args:
        df (DataFrame): Input data with features as columns and MultiIndex:
            (Dataset, Accession, calc.pI, Number.of.PSMs.per.Protein.Group)
        dataset (str): Dataset name for logging
        comp (float): Desired cumulative explained variance ratio (0-1).
            Default: 0.99 (99% variance explained)
        force_cpu (bool): Run CPU TruncatedSVD even if a GPU is available

    Returns:
        DataFrame or None:
            - If successful: DataFrame with PCA components:
                * Columns: 'PC1', 'PC2', ..., 'PC{n}'
                  where n = number of components needed for desired variance
                * Same MultiIndex as input df
                * Number of components varies by dataset
            - If GPU unavailable, force_cpu, or GPU error: result of CPU TruncatedSVD
              (cpu_truncated_svd), which is None if no component count fits

    Side Effects:
        - GPU path: prints a status message with the dataset name
        - Prints error message if failure occurs
        - GPU path: cleans up GPU memory after completion or error
        - GPU path: deletes intermediate GPU objects (gpu_array, svd, transformed_data)

    Notes:
        - Uses TruncatedSVD (not full PCA):
            * Computationally efficient for large/sparse matrices
            * Does not center data (no mean subtraction)
            * Equivalent to PCA for variance-based dimensionality reduction
        - Iterative approach finds minimal components automatically
        - Maximum components: min(n_samples, n_features) - 1
        - Common variance thresholds:
            * 0.95 (95%): Aggressive reduction, risk of information loss
            * 0.99 (99%): Balanced (default)
            * 0.999 (99.9%): Conservative, preserves more detail
        - Larger datasets may need more components for same variance threshold

    Comparison with full PCA:
        - TruncatedSVD: No centering, faster, memory efficient
        - Full PCA: Centers data (mean=0), slightly different results
        - For variance-based reduction: results are very similar
    """

    if force_cpu or not gmm._gpu_available:
        return cpu_truncated_svd(df, comp)

    ndf = df.copy(deep=True)

    try:
        import cudf
        from cuml.decomposition import TruncatedSVD

        print(f'PCA via GPU for dataset: {dataset}')

        # Ensure numeric data only and convert to float32 for GPU
        ndf_numeric = ndf.select_dtypes(include=[np.number]).astype('float32')

        # Convert to cupy array (cuML TruncatedSVD has issues with cuDF DataFrames)
        import cupy as cp
        gpu_array = cp.asarray(ndf_numeric.values)

        # Iterative approach to find optimal components (robust bounds)
        explained_variance_ratio_ = 0.0
        n_components = 1
        desired_variance = float(comp)

        # cap to avoid known cuML issues when asking for full rank
        max_components = max(1, min(int(gpu_array.shape[0]), int(gpu_array.shape[1])) - 1)

        # Guard against tiny feature spaces
        if max_components < 1:
            max_components = 1

        # Try increasing components until we hit the desired variance or bounds
        last_successful_n = 0
        while explained_variance_ratio_ < desired_variance and n_components <= max_components:
            try:
                svd = TruncatedSVD(n_components=n_components)
                svd.fit(gpu_array)
                # explained_variance_ratio_ can be cudf/cupy/np — use float()
                try:
                    evr_sum = svd.explained_variance_ratio_.sum()
                except Exception:
                    evr_sum = svd.explained_variance_ratio_
                explained_variance_ratio_ = float(evr_sum)
                last_successful_n = n_components
                n_components += 1
            except Exception as e:
                # If a particular size fails (e.g., internal list index bug), back off
                print(f"GPU PCA failed at n_components={n_components}: {e}")
                break

        if last_successful_n == 0:
            print(f"GPU PCA failed for {dataset}: No valid number of components found. Falling back to CPU.")
            transformed_df = cpu_truncated_svd(ndf, desired_variance)
        else:
            # Fit final model and transform using the last known good n
            svd = TruncatedSVD(n_components=last_successful_n)
            svd.fit(gpu_array)
            transformed_data = svd.transform(gpu_array)

            # Convert cupy array back to pandas DataFrame
            transformed_np = cp.asnumpy(transformed_data)
            n_components = last_successful_n
            transformed_df = pd.DataFrame(
                transformed_np,
                index=df.index,
                columns=[f'PC{i+1}' for i in range(n_components)]
            )
        # transformed_df.to_csv(f'PCA_results_{dataset}.tsv',
        #                       sep='\t', index=True)
        # Clean up GPU objects
        if last_successful_n > 0:
            del gpu_array, svd, transformed_data
        gmm.cleanup_gpu_memory()
        return transformed_df

    except Exception as e:
        print(f"GPU PCA fallback to CPU for {dataset} due to error: {e}")
        try:
            transformed_df = cpu_truncated_svd(ndf, comp)
            gmm.cleanup_gpu_memory()
            return transformed_df
        except Exception as e2:
            print(f"CPU Fallback PCA failed for {dataset}: {e2}")
            gmm.cleanup_gpu_memory()
            return None

