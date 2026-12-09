import os
import hdbscan
import pandas as pd
from sklearn import metrics
import graphic_results as gr

"""
HDBSCAN clustering with dual metric comparison for LOPIT proteomics data.

This module implements density-based clustering using HDBSCAN with both euclidean
and manhattan distance metrics. Compares clustering results using Adjusted Rand
Index (ARI) and generates comprehensive statistics including cluster persistence
and relative validity scores.

Key Features:
- HDBSCAN clustering with configurable parameters
- Dual metric approach (Euclidean vs Manhattan) for robustness
- Adjusted Rand Index for comparing clusterings
- Cluster persistence scores (stability measure)
- Relative validity metrics
- Outlier detection (label = -1)
- Comprehensive statistics output to TSV files

The dual-metric approach provides insight into cluster stability across
different distance measures, helping identify robust protein communities.
"""

def adjusted_rand_index(df1, df2, experiment, dftype):
    """
    Calculate Adjusted Rand Index between Euclidean and Manhattan clusterings.

    Compares clustering results from two different distance metrics to assess
    clustering consistency. Excludes outliers (label -1) from comparison.

    Args:
        df1 (DataFrame): Clustering results with Euclidean metric,
            must have column 'hdb_labels_euclidean_{dftype}'
        df2 (DataFrame): Clustering results with manhattan metric,
            must have column 'hdb_labels_manhattan_{dftype}'
        experiment (str): Experiment/dataset name for output
        dftype (str): Data type identifier (e.g., 'TMT', 'TMT_pred_marker')

    Returns:
        DataFrame: Single-row DataFrame with columns:
            - Total proteins in experiments {dftype}: Total protein count
            - Proteins in clusters {dftype}: Proteins in a cluster under
              both metrics (the rows the ARI is computed on)
            - ARI {dftype}: Adjusted Rand Index (-1 to 1)
            - No. euclidean clusters {dftype}: Number of Euclidean clusters
            - No. manhattan clusters {dftype}: Number of Manhattan clusters
            - experiment: Experiment name

    Notes:
        - ARI = 1: Perfect agreement between clusterings
        - ARI = 0: Random agreement
        - ARI < 0: Less agreement than random
        - Only proteins clustered by both metrics are included in ARI
        - Cluster counts use all proteins of each metric; noise (-1) is not
          a cluster
    """
    eucl = f'hdb_labels_euclidean_{dftype}'
    manh = f'hdb_labels_manhattan_{dftype}'
    sub_df = pd.merge(df1, df2, left_index=True, right_index=True, how='inner')
    new_df = sub_df[(sub_df[eucl] != -1) & (sub_df[manh] != -1)]
    ari = metrics.adjusted_rand_score(new_df[eucl], new_df[manh])
    df = pd.DataFrame({f'Total proteins in experiments {dftype}':
                           [sub_df.shape[0]],
                       f'Proteins in clusters {dftype}': [new_df.shape[0]],
                       f'ARI {dftype}': [ari],
                       f'No. euclidean clusters {dftype}':
                           [len(set(sub_df[eucl]) - {-1})],
                       f'No. manhattan clusters {dftype}':
                           [len(set(sub_df[manh]) - {-1})],
                       f'experiment': [experiment]})
    return df


def hdbscan_workflow(df, dataset, dftype, offset, epsilon, min_size,
                     min_sample):
    """
    Execute the complete HDBSCAN workflow with dual metrics and comparison.

    Main function that runs HDBSCAN with both Euclidean and
    Manhattan metrics, compares results, renames clusters, and generates
    comprehensive output files with statistics.

    Args:
        df (DataFrame): Input data for clustering (TMT channels)
        dataset (str): Dataset name for outputs
        dftype (str): Data type identifier (e.g., 'TMT', 'TMT_pred_marker')
        offset (int): Offset added to min_size for calculating min_sample
        epsilon (float): Cluster selection epsilon (max distance for merging)
        min_size (int): Minimum cluster size
        min_sample (int or None): Minimum samples for core points

    Returns:
        tuple: (hdb_df, hdbs_stats, persistence_df, sum_df1)
            - hdb_df (DataFrame): Combined results from both metrics with
              renamed clusters
            - hdbs_stats (DataFrame): Cluster persistence statistics
            - persistence_df (DataFrame): Per-cluster persistence scores,
              indexed 'cluster1', 'cluster2', ... as in hdb_df
            - sum_df1 (DataFrame): Summary with ARI and relative validity
        Writes three TSV files:
        - Summary_{dataset}_{dftype}.tsv: ARI and validity metrics
        - Hdb_stats_{dataset}_{dftype}.tsv: Persistence statistics
        - Hdb_persistence_df_{dataset}_{dftype}.tsv: Per-cluster persistence

    Notes:
        - Cluster labels renamed from numbers to 'cluster1', 'cluster2', etc.
        - Outliers labeled as 'unknown'
        - Both metrics use identical HDBSCAN parameters
    """

    cdf1, euc_df, euc_pers, estats, euc_relv = my_hdbscan(df,
                                                          'euclidean',
                                                          dataset, dftype,
                                                          offset, epsilon,
                                                          min_size,
                                                          min_sample)
    cdf2, man_df, man_pers, mstats, manh_relv = my_hdbscan(df,
                                                           'manhattan',
                                                           dataset, dftype,
                                                           offset, epsilon,
                                                           min_size,
                                                           min_sample)
    rel_validity = pd.merge(euc_relv, manh_relv, left_on='experiment',
                            right_on='experiment', how='inner')
    del man_pers['experiment']
    persistence_df = pd.merge(euc_pers, man_pers, left_index=True,
                              right_index=True, how='outer')
    # renamed after the merge so the rows stay in numeric cluster order
    persistence_df = persistence_df.rename(index=lambda k: f'cluster{k + 1}')
    # the outer merge drops the index name when the two indexes differ,
    # so set a fixed header
    persistence_df.index.name = 'cluster'
    hdbs_stats = pd.concat([estats, mstats])
    sum_df0 = adjusted_rand_index(cdf1, cdf2, dataset, dftype)
    sum_df1 = pd.merge(sum_df0, rel_validity, left_on='experiment',
                       right_on='experiment', how='inner')
    # change cluster labels

    euc_df = change_name(euc_df, 'euclidean', dftype)
    man_df = change_name(man_df, 'manhattan', dftype)
    # merge hdbscan results
    hdb_df = pd.merge(euc_df, man_df, left_index=True,
                      right_index=True, how='inner')
    sum_df1.to_csv(f'Summary_{dataset}_{dftype}.tsv', sep='\t',
                   index=True)
    hdbs_stats.to_csv(f'Hdb_stats_{dataset}_{dftype}.tsv', sep='\t',
                      index=True)
    persistence_df.to_csv(f'Hdb_persistence_df_{dataset}_{dftype}.tsv',
                          sep='\t', index=True)
    # os.chdir('..')
    return hdb_df, hdbs_stats, persistence_df, sum_df1


def replacements_dic(df, col):
    """
    Generate cluster label renaming dictionary.

    Creates mapping from numeric cluster labels to descriptive names
    ('cluster1', 'cluster2', etc.). Outliers (-1) mapped to 'unknown'.

    Args:
        df (DataFrame): DataFrame with cluster label column
        col (str): Column name containing numeric cluster labels

    Returns:
        dict: Mapping of {old_label: new_label}

    Notes:
        - Cluster numbers start at 1 (n+1)
        - Label -1 always becomes 'unknown'

    """

    onames = list(set(df[col].to_list()))
    nnames = [f'cluster{n+1}' if n != -1 else 'unknown' for n in onames]
    return dict(zip(onames, nnames))


def change_name(df, metric, dftype):
    """
    Rename cluster labels in DataFrame from numeric to descriptive names.

    Converts numeric HDBSCAN labels to human-readable cluster names
    ('cluster1', 'cluster2', etc.) and outliers to 'unknown'.

    Args:
        df (DataFrame): DataFrame with cluster labels
        metric (str): Distance metric used ('Euclidean' or 'Manhattan')
        dftype (str): Data type identifier for column naming

    Returns:
        DataFrame: Input df with renamed cluster labels in the column
            'hdb_labels_{metric}_{dftype}'

    Side Effects:
        Modifies df in-place by replacing label values
    """

    # rename clusters
    xcol = f'hdb_labels_{metric}_{dftype}'
    clst_rename = replacements_dic(df, xcol)
    df[xcol] = df[xcol].replace(clst_rename)
    return df


# @profile
def my_hdbscan(df, metric, dataset, dftype, offset, epsilon, min_size,
               min_sample):
    """
    Perform HDBSCAN clustering with comprehensive statistics output.

    Core HDBSCAN clustering function that generates cluster labels, membership
    probabilities, outlier scores, persistence values, and relative validity
    metrics. Configured for protein clustering with the leaf selection method.

    Args:
        df (DataFrame): Input data for clustering (n_samples, n_features)
        metric (str): Distance metric ('Euclidean' or 'Manhattan')
        dataset (str): Dataset name for output
        dftype (str): Data type identifier for column naming
        offset (int): Value added to min_size for min_samples calculation
        epsilon (float): Cluster selection epsilon (0.0 for no merging)
        min_size (int): Minimum cluster size
        min_sample (int or None): Minimum samples for core points. If None, it
        uses min_size + offset

    Returns:
        tuple: (clusters, hdbscan_df, cluster_persist, stats, rel_val)
            - clusters (DataFrame): Just cluster labels with index from df
            - hdbscan_df (DataFrame): Full results with columns:
                * hdb_labels_{metric}_{dftype}: Cluster labels (-1 for outliers)
                * hdb_prob_{metric}_{dftype}: Membership probabilities (0-1)
                * hdb_outlier_scores_{metric}_{dftype}: Outlier scores
            - cluster_persist (DataFrame): Persistence score per cluster
              label (0, 1, ...); noise has no row
            - stats (DataFrame): Descriptive statistics of persistence scores
            - rel_val (DataFrame): Relative validity metric (0-1, higher=better)

    HDBSCAN Configuration:
        - min_cluster_size: From min_size parameter
        - min_samples: From min_sample parameter or min_size + offset
        - metric: From metric parameter
        - algorithm: 'best' (auto-selects optimal algorithm)
        - leaf_size: 40
        - allow_single_cluster: False
        - prediction_data: True (enables soft clustering)
        - alpha: 1.0 (cluster selection smoothness)
        - cluster_selection_method: 'leaf' (prefers smaller stable clusters)
        - cluster_selection_epsilon: From epsilon parameter
        - core_dist_n_jobs: 4 (parallel jobs for core distance)
        - approx_min_span_tree: True (faster, slight accuracy trade-off)
        - gen_min_span_tree: True (generates tree for visualization)
        - match_reference_implementation: False (cuML compatibility)

    Notes:
        - Outliers labeled as -1
        - Probabilities close to 1 indicate strong cluster membership
        - Higher persistence = more stable/robust clusters
        - Relative validity compares intra- vs inter-cluster distances
        - Leaf selection method good for hierarchical protein communities
    """

    ndf = df.copy(deep=True)
    if min_sample is None:
        min_sample = min_size + offset
    # hdbscan clustering using mostly defaults.

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size,
                                min_samples=min_sample,
                                metric=metric,
                                algorithm='best',
                                leaf_size=40,
                                allow_single_cluster=False,
                                prediction_data=True,
                                alpha=1.0,
                                cluster_selection_method='leaf',
                                cluster_selection_epsilon=epsilon,
                                core_dist_n_jobs=4,
                                approx_min_span_tree=True,
                                gen_min_span_tree=True,
                                match_reference_implementation=False)

    cluster_labels = clusterer.fit_predict(ndf)
    hdbscan_df = pd.DataFrame(zip(clusterer.labels_,
                                  clusterer.probabilities_,
                                  clusterer.outlier_scores_),
                              columns=[
                                  f'hdb_labels_{metric}_{dftype}',
                                  f'hdb_prob_{metric}_{dftype}',
                                  f'hdb_outlier_scores_{metric}_{dftype}'],
                              index=df.index)

    # --
    clusters = hdbscan_df.loc[:, [f'hdb_labels_{metric}_{dftype}']
                              ].copy(deep=True)

    # cluster_persistence_[k] belongs to label k; noise (-1) has none
    cluster_persist = pd.DataFrame(
        {f'cluster_persist_{metric}_{dftype}': clusterer.cluster_persistence_},
        index=pd.RangeIndex(len(clusterer.cluster_persistence_),
                            name=f'hdb_labels_{metric}_{dftype}'))
    cluster_rel_val = pd.DataFrame({f'hdb_relative_validity_{metric}_{dftype}':
                                   [clusterer.relative_validity_],
                                    'experiment': [dataset]})
    cluster_persistence_stats = pd.DataFrame(cluster_persist.describe())
    cluster_persistence_stats = cluster_persistence_stats.T
    cluster_persistence_stats['experiment'] = dataset
    cluster_persist['experiment'] = dataset
    return clusters, hdbscan_df, cluster_persist, \
        cluster_persistence_stats, cluster_rel_val

