import pandas as pd
import cpu_tsne

"""
t-SNE entry point for the clustering workflow.

t-SNE always runs openTSNE on CPU, on every platform and with any --device,
so that t-SNE coordinates are produced by one implementation everywhere.
See cpu_tsne.cpu_tsne_openTSNE for the settings used per method.
"""


def gpu_tsne_safe(df: pd.DataFrame, dataset,
                  perplexity, n_iter, learning_rate,
                  init, method, components=2, force_cpu=False):
    """
    Run t-SNE with openTSNE on CPU.

    Args:
        df (DataFrame): Input data with TMT channels as columns and MultiIndex:
            (Dataset, Accession, calc.pI, Number.of.PSMs.per.Protein.Group)
        dataset (str): Dataset name for logging
        perplexity (int/float): t-SNE perplexity parameter (typically 30-50)
        n_iter (int): Maximum number of iterations
        learning_rate (float): Learning rate for optimization
        init (str): Initialization method ('random' or 'pca')
        method (str): t-SNE method ('barnes_hut', 'exact' or 'fft')
        components (int): Number of dimensions (default: 2)
        force_cpu (bool): Has no effect; t-SNE always runs on CPU

    Returns:
        DataFrame or None: result of cpu_tsne.cpu_tsne_openTSNE, with columns
            'tSNE_dim_1_2c_{perplexity}', 'tSNE_dim_2_2c_{perplexity}' and
            the same MultiIndex as input; None if openTSNE fails
    """

    return cpu_tsne.cpu_tsne_openTSNE(df=df, dataset=dataset,
                                      perplexity=perplexity,
                                      n_iter=n_iter,
                                      learning_rate=learning_rate,
                                      init=init,
                                      method=method,
                                      components=components)
