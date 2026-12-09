import pandas as pd
import numpy as np

"""
CPU-based t-SNE implementation using openTSNE.

This module provides t-SNE dimensionality reduction via the openTSNE library.
It is the only t-SNE implementation of the clustering workflow, used on every
platform and with any --device (called through gpu_cpu_tsne.gpu_tsne_safe).

Key Features:
- openTSNE-based implementation (faster and more memory-efficient than sklearn)
- Accepts the barnes_hut, exact and fft methods; all run as openTSNE
  Barnes-Hut with theta 0.5
- MultiIndex DataFrame output with the input index
- Reproducible via fixed random state per method

Dependencies:
    - openTSNE
"""


def cpu_tsne_openTSNE(df: pd.DataFrame, dataset: str,
                      perplexity, n_iter, learning_rate,
                      init, method, components=2):
    """
    Perform CPU t-SNE using openTSNE.

    Args:
        df (DataFrame): Input data with TMT channels as columns and MultiIndex:
            (Dataset, Accession, calc.pI, Number.of.PSMs.per.Protein.Group)
        dataset (str): Dataset name for logging
        perplexity (int/float): t-SNE perplexity parameter (typically 30-50)
        n_iter (int): Total number of iterations, early exaggeration included
        learning_rate (float): Learning rate for optimization
        init (str): Initialization method ('random' or 'pca')
        method (str): t-SNE method ('barnes_hut', 'exact' or 'fft')
        components (int): Number of dimensions (default: 2)

    Returns:
        DataFrame or None:
            - If successful: DataFrame with columns 'tSNE_dim_1_2c_{perplexity}',
              'tSNE_dim_2_2c_{perplexity}' and the same MultiIndex as input
            - None on failure

    Notes:
        Every method runs openTSNE 'bh' with theta=0.5. Exact t-SNE grows
        with the square of the row count and openTSNE's FFT solver is slow
        at these iteration counts, so both are replaced by Barnes-Hut.
        Learning rate, iteration count and seed per method:
            - 'barnes_hut': learning_rate=250, 5000 total iterations,
              random_state=347
            - 'exact': user learning_rate and n_iter, random_state=1111
            - 'fft': user learning_rate and n_iter, random_state=1111

        Early exaggeration runs for 450 iterations. openTSNE's n_iter counts
        only the iterations after that phase, so it is set to the total
        minus 450 (at least 1).
    """

    try:
        from openTSNE import TSNE

        print(f't-SNE via CPU (openTSNE) for dataset: {dataset}')

        cols = df.columns.to_list()
        odf = df.copy(deep=True).reset_index()
        ndf = odf.loc[:, cols].copy(deep=True)

        ndf_numeric = ndf.select_dtypes(include=[np.number]).astype('float32')

        exaggeration_iter = 450
        if method == 'barnes_hut':
            random_state = 347
            learning_rate, n_iter = 250, 5000
        else:
            random_state = 1111
            print(f"t-SNE '{method}' runs as openTSNE Barnes-Hut (theta 0.5) "
                  f"on CPU for speed.")

        tsne = TSNE(
            n_components=components,
            perplexity=perplexity,
            learning_rate=learning_rate,
            early_exaggeration_iter=exaggeration_iter,
            n_iter=max(1, n_iter - exaggeration_iter),
            theta=0.5,
            initialization=init,
            negative_gradient_method='bh',
            random_state=random_state,
            n_jobs=-1,
        )

        embedding = tsne.fit(ndf_numeric.values)
        tsne_np = np.array(embedding)

        embedding_df = pd.DataFrame(
            tsne_np,
            columns=[f'tSNE_dim_1_2c_{perplexity}',
                     f'tSNE_dim_2_2c_{perplexity}'])

        indexes = zip(odf['Dataset'], odf['Accession'],
                      odf['calc.pI'], odf['Number.of.PSMs.per.Protein.Group'])
        index_names = ['Dataset', 'Accession', 'calc.pI',
                       'Number.of.PSMs.per.Protein.Group']
        embedding_df.index = pd.MultiIndex.from_tuples(indexes,
                                                       names=index_names)
        return embedding_df

    except Exception as e:
        print(f"CPU t-SNE (openTSNE) failed for {dataset}: {e}")
        return None
