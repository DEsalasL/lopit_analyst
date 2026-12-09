import numpy as np
import pandas as pd
import gpu_memory_management as gmm
from typing import Optional

"""
GPU-accelerated UMAP dimensionality reduction with error handling.

This module provides GPU-based UMAP (Uniform Manifold Approximation and Projection)
using RAPIDS cuML with automatic GPU availability checking, data scaling, memory
management, and graceful error handling. Generates both 2D (visualization) and
higher-dimensional (clustering) embeddings.

Key Features:
- GPU-accelerated UMAP via cuML (much faster than CPU)
- Automatic GPU availability detection
- StandardScaler preprocessing on GPU
- Multiple component embeddings (2D + 3D/PCA-based)
- Automatic n_neighbors adjustment for small datasets
- Memory cleanup after success or failure
- Error handling: a GPU failure falls back to CPU umap-learn; None only if that also fails

UMAP is particularly effective for:
- Preserving local and global structure
- Visualizing high-dimensional protein profiles
- Generating features for downstream clustering
"""

def cpu_umap(dfs: tuple, dataset: str, n_neighbors: int,
             min_dist: float) -> Optional[pd.DataFrame]:
    """
    umap-learn counterpart of the cuML embeddings in gpu_umap_safe, with the
    same StandardScaler, UMAP settings, n_neighbors adjustment, column names
    and 2-D plus multi-D assembly. Returns None on failure, as the GPU path
    does.
    """
    try:
        from sklearn.preprocessing import StandardScaler
        from umap import UMAP

        print(f'UMAP via CPU for dataset: {dataset}')

        def embed(df, n_components, min_dist, n_neighbors):
            numeric = df.select_dtypes(include=[np.number]).astype('float32')
            scaled = StandardScaler().fit_transform(numeric.values)
            if n_neighbors is None:
                n_neighbors = int(np.ceil(np.sqrt(df.shape[0])))
            if n_neighbors > df.shape[0]:
                n_neighbors = min(n_neighbors, df.shape[0] - 1)
                print(f'neighbors declared are larger than dataset size. '
                      f'Setting to {n_neighbors}')
            reducer = UMAP(n_components=n_components, min_dist=min_dist,
                           n_neighbors=n_neighbors, init='random',
                           n_epochs=1000, random_state=1661, verbose=False)
            if n_components == 2:
                columns = ['UMAP_dim1_2c', 'UMAP_dim2_2c']
            else:
                columns = [f'UMAP_dim{i + 1}_{n_components}c' for i in
                           range(n_components)]
            return pd.DataFrame(reducer.fit_transform(scaled),
                                index=df.index, columns=columns)

        # umap-learn rejects a float n_neighbors; the menu parses it as float.
        if n_neighbors is not None:
            n_neighbors = int(n_neighbors)
        df, pca_df = dfs
        print(f'UMAP embeddings for 2 components')
        umap_2dim_df = embed(df, 2, min_dist, n_neighbors)
        if pca_df is None:
            print(f'UMAP embeddings for 3 components')
            umap_xdim_df = embed(df, 3, min_dist, n_neighbors)
        else:
            print(f'UMAP embeddings for {pca_df.shape[1]} pca components')
            umap_xdim_df = embed(pca_df, pca_df.shape[1], 5e-324, n_neighbors)
        return pd.merge(umap_2dim_df, umap_xdim_df, left_index=True,
                        right_index=True, how='inner')

    except Exception as e:
        print(f"CPU UMAP failed for {dataset}: {e}")
        return None


def gpu_umap_safe(dfs: tuple, dataset: str,
                  n_neighbors: int = 15, min_dist: float = 0.1,
                  n_components: int = 2,
                  force_cpu: bool = False) -> Optional[pd.DataFrame]:
    """
    Perform GPU-accelerated UMAP with error handling and memory cleanup.

    Executes UMAP dimensionality reduction on GPU if available, generating
    multiple embeddings: 2D for visualization and either 3D or PCA-based for
    clustering. Automatically scales data and manages GPU memory.

    Args:
        dfs (tuple): Tuple of (df, pca_df) where:
            - df (DataFrame): Original data with features as columns and MultiIndex
            - pca_df (DataFrame or None): Optional PCA-reduced data for clustering
              If None, generates 3D UMAP; if provided, uses PCA dimensions
        dataset (str): Dataset name for logging
        n_neighbors (int): Number of neighbors for manifold approximation.
            Larger values capture more global structure (default: 15)
        min_dist (float): Minimum distance between points in embedding.
            Smaller values create tighter clusters (default: 0.1)
        n_components (int): Number of dimensions (default: 2, used for the main embedding)
        force_cpu (bool): Run umap-learn on CPU even if a GPU is available

    Returns:
        DataFrame or None:
            - If successful: DataFrame with UMAP coordinates:
                * 2D columns: 'UMAP_dim1_2c', 'UMAP_dim2_2c'
                * Additional columns depend on pca_df:
                  - If pca_df is None: 'UMAP_dim1_3c', 'UMAP_dim2_3c', 'UMAP_dim3_3c'
                  - If pca_df provided: 'UMAP_dim1_{n}c', ..., 'UMAP_dim{n}_{n}c'
                    where n = number of PCA components
                * Same MultiIndex as input df
            - If GPU unavailable, force_cpu, or GPU error: result of CPU
              umap-learn (cpu_umap), which is None if that fails
        - Prints status messages for each embedding dimension
        - GPU path: cleans up GPU memory after completion or error
        - GPU path: deletes intermediate GPU objects

    Notes:
        - n_neighbors automatically set to ceil(sqrt(n_samples)) if None
        - n_neighbors capped at n_samples - 1 to avoid errors
        - Larger n_neighbors = more global structure, slower computation
        - Smaller min_dist = tighter clusters, more detailed structure
        - For clustering on PCA: min_dist set to 5e-324 (near zero) for density
        - All UMAP runs use StandardScaler preprocessing
        - Random state fixed at 1661 for reproducibility
    """

    if force_cpu or not gmm._gpu_available:
        return cpu_umap(dfs, dataset, n_neighbors, min_dist)

    try:
        import cudf
        from cuml import UMAP
        from cuml.preprocessing import StandardScaler as cuStandardScaler

        print(f'UMAP via GPU for dataset: {dataset}')

        def create_umap(df, n_components,  min_dist, n_neighbors):
            import cupy as cp
            ndf = df.copy(deep=True)
            original_index = ndf.index

            # Ensure numeric data and convert to float32 for GPU
            ndf_numeric = ndf.select_dtypes(include=[np.number]).astype('float32')

            # Convert to cupy array (cuML UMAP works better with arrays than DataFrames)
            gpu_array = cp.asarray(ndf_numeric.values)

            # Scale data
            scaler = cuStandardScaler()
            scaled_data = scaler.fit_transform(gpu_array)

            # Adjust n_neighbors if necessary
            if n_neighbors is None:
                n_neighbors = int(np.ceil(np.sqrt(df.shape[0])))

            # Ensure n_neighbors is not larger than dataset size
            if n_neighbors > ndf.shape[0]:
                n_neighbors = min(n_neighbors, ndf.shape[0] - 1)
                print(f'neighbors declared are larger than dataset size. '
                      f'Setting to {n_neighbors}')

            umap_gpu = UMAP(n_components=n_components, min_dist=min_dist,
                            n_neighbors=n_neighbors, init='random',
                            n_epochs=1000, random_state=1661, verbose=False)

            umap_result = umap_gpu.fit_transform(scaled_data)

            # Convert cupy array back to pandas DataFrame
            umap_np = cp.asnumpy(umap_result)
            result_df = pd.DataFrame(umap_np)

            # Create appropriate column names
            if n_components == 2:
                result_df.columns = ['UMAP_dim1_2c', 'UMAP_dim2_2c']
            else:
                result_df.columns = [f'UMAP_dim{i + 1}_{n_components}c' for i in
                                     range(n_components)]
            result_df.index = original_index

            # Clean up
            del gpu_array, scaler, scaled_data, umap_gpu, umap_result
            gmm.cleanup_gpu_memory()
            return result_df


        def my_umap(dfs, min_dist, n_neighbors):
            df, pca_df = dfs
            # Generating embeddings for multiple components

            print(f'UMAP embeddings for 2 components')
            umap_2dim_df = create_umap(df=df,
                                       n_components=2,
                                       min_dist=min_dist,
                                       n_neighbors=n_neighbors)
            # set minimum distance very low (e.g., 5e-324) for density-based clustering
            if pca_df is None:
                print(f'UMAP embeddings for 3 components')
                # was set to pca
                umap_xdim_df = create_umap(df=df,
                                           n_components=3,
                                           min_dist=min_dist,
                                           n_neighbors=n_neighbors)
            else:
                print(f'UMAP embeddings for {pca_df.shape[1]} pca components')
                umap_xdim_df = create_umap(df=pca_df,
                                           n_components=pca_df.shape[1],
                                           min_dist=5e-324,
                                           n_neighbors=n_neighbors)

            umap_all_dims_df = pd.merge(umap_2dim_df, umap_xdim_df,
                                        left_index=True,
                                        right_index=True, how='inner')
            return umap_all_dims_df
        return my_umap(dfs, min_dist, n_neighbors)

    except Exception as e:
        print(f"GPU UMAP failed for {dataset}: {e}. Falling back to CPU.")
        gmm.cleanup_gpu_memory()
        return cpu_umap(dfs, dataset, n_neighbors, min_dist)
