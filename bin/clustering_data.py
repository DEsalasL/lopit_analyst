import sys
import os
import glob
import gc
import pandas as pd
from typing import Dict, Any, List
import dataset_prep as dp
import gpu_cpu_pca as gc_pca
import gpu_cpu_tsne as gc_tsne
import gpu_cpu_umap as gc_umap
import cpu_hdbscan
from collections import Counter
import gpu_memory_management as gmm
import graphic_results as gr
from functools import reduce

"""
Complete clustering workflow orchestration for LOPIT proteomics data.

This module coordinates the entire clustering analysis pipeline from data preparation
through dimensionality reduction (PCA, t-SNE, UMAP) to HDBSCAN clustering. Handles
GPU acceleration with automatic memory management and produces comprehensive results
with marker protein mapping.

Workflow Pipeline:
    1. Data Preparation: Format and organize input datasets
    2. PCA: Dimensionality reduction to capture variance
    3. t-SNE: Non-linear embedding for visualization
    4. UMAP: Manifold learning for visualization and clustering
    5. HDBSCAN: Density-based clustering on multiple coordinate systems
    6. Marker Mapping: Assign predominant markers to clusters
    7. Result Merging: Combine all analyses into a unified output

Key Features:
- GPU-accelerated processing with fallback to CPU
- Sequential dataset processing with memory cleanup
- Multiple HDBSCAN strategies (TMT, UMAP-2D, UMAP-multiD)
- Predominant marker assignment per cluster
- Comprehensive result tracking and error handling
- Organized output directory structure

Output Structure:
    Step5__Clustering_{fileout}/
    ├── {dataset1}/
    │   ├── PCA/
    │   │   └── PCA_results_{dataset1}.tsv
    │   ├── tSNE/
    │   │   └── tSNE_results_{dataset1}.tsv
    │   ├── UMAP/
    │   │   └── UMAP_results_{dataset1}.tsv
    │   ├── HDBSCAN/
    │   │   ├── HDBSCAN_CPU_results_{dataset1}.TMT.tsv
    │   │   ├── HDBSCAN_CPU_results_{dataset1}.UMAP_2-coord.tsv
    │   │   └── Summary_{dataset1}_*.tsv
    │   └── All_results_{dataset1}.markers_mapped.tsv
    └── {dataset2}/...

Dependencies:
    - dataset_prep: Data preparation and formatting
    - gpu_cpu_pca/tsne/umap: GPU-accelerated dimensionality reduction
    - cpu_hdbscan: Density-based clustering
    - gpu_memory_management: GPU resource management
    - graphic_results: Visualization utilities
"""

def predominant_marker(value):
    """
    Determine predominant marker from a list, handling ties and unknowns.

    Identifies the most common marker in a list, with special handling for:
    - 'unknown' values (excluded unless only option)
    - Ties (reports both with '|' separator)

    Args:
        value (list): List of marker labels (e.g., ['ER', 'ER', 'Golgi', 'unknown'])

    Returns:
        str: Predominant marker label:
            - Single marker if clear winner
            - 'marker1|marker2' if there is a tie between the top two
            - Top marker if 'unknown' is not predominant
    """

    temp = sorted(Counter(value).items(), key=lambda x: x[1], reverse=True)
    temp2 = {tup[0]: tup for tup in temp}
    if len(temp2.keys()) > 1:
        if 'unknown' in temp2:
            temp.remove((temp2['unknown']))
    if len(temp) >= 2:
        if temp[0][1] > temp[1][1]:
            value = temp[0][0]
        else:
            value = f'{temp[0][0]}|{temp[1][0]}'
    else:
        value = temp[0][0]
    return value


def predominant_marker_mmapper(df, hdbscan_colname):
    """
    Map predominant markers to HDBSCAN clusters.

    For each cluster, determines the predominant marker from member proteins
    and creates a new column with predicted cluster markers.

    Args:
        df (DataFrame): Data with HDBSCAN cluster labels and 'marker' column
        hdbscan_colname (str): Column name containing cluster labels
            (e.g., 'hdb_labels_euclidean_TMT')

    Returns:
        DataFrame: Input df with added column '{hdbscan_colname}_pred_marker'
            containing a predominant marker for each cluster
        Adds a new column to df in-place
    """

    tmp_dic = {}
    for index, g in df.groupby([hdbscan_colname], group_keys=True)['marker']:
        if index[0] == 'unknown':
            z = 'unknown'
        else:
            z = predominant_marker(g)
        tmp_dic[index[0]] = z
    df[f'{hdbscan_colname}_pred_marker'] = df[hdbscan_colname].map(tmp_dic)
    return df


def process_single_dataset(df: pd.DataFrame, dataset_name: str,
                           markers_map: pd.DataFrame,
                           pca_comp: float = 0.99,
                           tsne_method: str = 'barnes_hut',
                           tsne_perplexity: float = 50.0,
                           tsne_learning_rate: int = 350,
                           tsne_n_iter: int = 10000,
                           tsne_init: str = 'random',
                           umap_neighbors: int = 15,
                           umap_min_dist: float = 0.1,
                           hdbscan_epsilon: float = 0.025,
                           hdbscan_min_size: int = 6,
                           hdbscan_min_sample: int = 9,
                           hdbscan_on_umap: bool = False,
                           device: str = 'gpu',
                           success: Dict[str, bool] = None)->Dict[str, Any]:
    """
    Executes the complete clustering pipeline for a single dataset.

    Performs sequential analysis: PCA → t-SNE → UMAP → HDBSCAN → marker mapping.
    Creates an organized directory structure and saves results at each step.

    Workflow Sequence:
        1. Creates a dataset directory and navigate into it
        2. PCA: Dimensionality reduction, save results
        3. t-SNE: Non-linear embedding, save results
        4. UMAP: Manifold learning (2D, and multi-dimensional), save results
        5. HDBSCAN on TMT: Cluster original features
        6. HDBSCAN on UMAP-2D: Cluster UMAP visualization
        7. HDBSCAN on UMAP-multiD: Cluster full UMAP space (optional)
        8. Merge all results with marker mapping
        9. Assign predominant markers to clusters

    Args:
        df (DataFrame): Input data with TMT columns and MultiIndex
        dataset_name (str): Dataset identifier for file naming
        markers_map (DataFrame): Marker protein annotations
        pca_comp (float): Cumulative variance for PCA (default: 0.99)
        tsne_method (str): t-SNE algorithm ('barnes_hut' or 'exact')
        tsne_perplexity (float): t-SNE perplexity parameter (default: 50.0)
        tsne_learning_rate (int): t-SNE learning rate (default: 350)
        tsne_n_iter (int): t-SNE iterations (default: 10000)
        tsne_init (str): t-SNE initialization ('random' or 'pca')
        umap_neighbors (int): UMAP n_neighbors (default: 15)
        umap_min_dist (float): UMAP min_dist (default: 0.1)
        hdbscan_epsilon (float): HDBSCAN cluster_selection_epsilon (default: 0.025)
        hdbscan_min_size (int): HDBSCAN min_cluster_size (default: 6)
        hdbscan_min_sample (int): HDBSCAN min_samples (default: 9)
        hdbscan_on_umap (bool): Run HDBSCAN on multi-dimensional UMAP (default: False)
        success (dict): Optional dict filled in place as the 'success' entry,
            so the caller sees the completed steps even if a later one raises

    Returns:
        dict: Results dictionary with structure:
            {'dataset': str,
             'pca_result': DataFrame or None,
             'tsne_result': DataFrame or None,
             'umap_result': DataFrame or None,
             'hdbscan_result on TMT': DataFrame or None,
             'hdbscan_result on UMAP': DataFrame or None,
             'hdbscan result on UMAP': DataFrame or None (if hdbscan_on_umap=True),
             'success': {'pca': bool,
                         'tsne': bool,
                         'umap': bool,
                         'hdbscan on TMT': bool,
                         'hdbscan on UMAP': bool,
                         'hdbscan on UMAP': bool (if hdbscan_on_umap=True)}}
                - Creates dataset directory: {dataset_name}/
        - Creates subdirectories: PCA/, tSNE/, UMAP/, HDBSCAN/
        - Saves TSV files for each analysis step
        - Saves merged results with marker mapping
        - Changes working directory multiple times
        - Prints a progress message after each step

    Raises:
        RuntimeError: If PCA, t-SNE or UMAP returns no result

    Output Files:
        - PCA_results_{dataset_name}.tsv
        - tSNE_results_{dataset_name}.tsv
        - UMAP_results_{dataset_name}.tsv
        - HDBSCAN_CPU_results_{dataset_name}.TMT.tsv
        - HDBSCAN_CPU_results_{dataset_name}.UMAP_2-coord.tsv
        - HDBSCAN_CPU_results_{dataset_name}.UMAP_multiple_coordinates.tsv (optional)
        - Summary_{dataset_name}_*.tsv (cluster statistics)
        - All_results_{dataset_name}.markers_mapped.tsv (final merged results)

    Notes:
        - Sequential processing prevents GPU memory conflicts
        - HDBSCAN uses CPU implementation (reliable and fast)
        - If hdbscan_min_sample is None, min_samples equals hdbscan_min_size
        - Predominant markers assigned to Euclidean and manhattan clusters
        - Multi-dimensional UMAP clustering optional (memory intensive)
        - All intermediate results saved for reproducibility
    """

    if success is None:
        success = {}
    success.update({'pca': False, 'tsne': False,
                    'umap': False, 'hdbscan': False})
    results = {'dataset': dataset_name,
               'pca_result': None,
               'tsne_result': None,
               'umap_result': None,
               'hdbscan_result': None,
               'success': success}

    print(f"\n=== Processing dataset: {dataset_name} ===")
    print(f"Dataset shape: {df.shape}")

    newdir = gr.new_dir(dataset_name)
    os.chdir(newdir)

    # Sequential processing to avoid GPU memory conflicts
    # 1. PCA
    newdir = gr.new_dir('PCA')
    os.chdir(newdir)
    pca_result = gc_pca.gpu_pca_safe(df=df,
                                     dataset=dataset_name,
                                     comp=pca_comp,
                                     force_cpu=(device == 'cpu'))
    if pca_result is not None:
        results['pca_result'] = pca_result
        print(f"OK: PCA completed: {pca_result.shape}")
        # Save result
        pca_result.to_csv(f'PCA_results_{dataset_name}.tsv', sep='\t',
                          index=True)
        results['success']['pca'] = True
        os.chdir('..')
    else:
        raise RuntimeError('Something went wrong with PCA')

    # 2. t-SNE
    newdir = gr.new_dir('tSNE')
    os.chdir(newdir)
    tsne_result = gc_tsne.gpu_tsne_safe(df=df,
                                        dataset=dataset_name,
                                        method=tsne_method,
                                        perplexity=tsne_perplexity,
                                        learning_rate=tsne_learning_rate,
                                        n_iter=tsne_n_iter,
                                        init=tsne_init)

    if tsne_result is not None:
        results['tsne_result'] = tsne_result
        print(f"OK: t-SNE completed: {tsne_result.shape}")
        # Save result
        tsne_result.to_csv(f'tSNE_results_{dataset_name}.tsv', sep='\t',
                           index=True)
        results['success']['tsne'] = True
        os.chdir('..')
    else:
        raise RuntimeError('Something went wrong with t-SNE')

    # 3. UMAP
    newdir = gr.new_dir('UMAP')
    os.chdir(newdir)
    umap_result = gc_umap.gpu_umap_safe(dfs=(df, pca_result),
                                        dataset=dataset_name,
                                        n_neighbors=umap_neighbors,
                                        min_dist=umap_min_dist,
                                        n_components=2,
                                        force_cpu=(device == 'cpu'))
    if umap_result is not None:
        results['umap_result'] = umap_result
        print(f"OK: UMAP completed: {umap_result.shape}")
        # Save result
        umap_result.to_csv(f'UMAP_results_{dataset_name}.tsv', sep='\t',
                           index=True)
        results['success']['umap'] = True
        os.chdir('..')
    else:
        raise RuntimeError('Something went wrong with UMAP')

    # 4. HDBSCAN
    print(f"Processing HDBSCAN on CPU")
    newdir = gr.new_dir('HDBSCAN')
    os.chdir(newdir)
    if hdbscan_min_sample is None:
        hdbscan_min_sample = hdbscan_min_size
    print('Generating HDBSCAN clusters')
    # ---   HDBSCAN framework on TMT expression -> euclidean and manhattan --- #
    hdbs_e, stats_e, persistence_e, sum_e = cpu_hdbscan.hdbscan_workflow(
                                            df=df,
                                            dataset=dataset_name,
                                            dftype='TMT',
                                            offset=3,
                                            epsilon=hdbscan_epsilon,
                                            min_size=hdbscan_min_size,
                                            min_sample=hdbscan_min_sample,
                                            )

    # HDBSCAN framework on UMAP.d1 and UMAP.d2
    umap_cols = umap_result.filter(regex=r'^UMAP.+2c$').columns.to_list()
    umap_coords = umap_result.loc[:, umap_cols]
    hdbs_u, stats_u, persistence_u, sum_e = cpu_hdbscan.hdbscan_workflow(
                                         df=umap_coords,
                                         dataset=dataset_name,
                                         dftype='UMAP',
                                         offset=3,
                                         epsilon=hdbscan_epsilon,
                                         min_size=hdbscan_min_size,
                                         min_sample=hdbscan_min_sample)

    hdbs_uu = None
    if hdbscan_on_umap: # needs to be
        # HDBSCAN framework on all UMAP coordinates
        regex = r'^UMAP_dim\d+_(?:[3-9]|[1-9]\d|100)c$'
        umap_cols = umap_result.filter(regex=regex).columns.to_list()

        print(umap_cols)
        umap_coords = umap_result.loc[:, umap_cols]
        hdbs_uu, stats_uu, persistence_uu, sum_eu = (
            cpu_hdbscan.hdbscan_workflow(
            df=umap_coords,
            dataset=dataset_name,
            dftype='UMAP_mult_coord',
            offset=3,
            epsilon=hdbscan_epsilon,
            min_size=hdbscan_min_size,
            min_sample=hdbscan_min_sample))
        if hdbs_uu is not None:
            results['hdbscan result on UMAP'] = hdbs_uu
            print(f"OK: HDBSCAN completed: {hdbs_uu.shape}")
            # Save result
            hdbs_uu.to_csv(f'HDBSCAN_CPU_results_'
                           f'{dataset_name}.UMAP_multiple_coordinates.tsv',
                           sep='\t', index=True)
            results['success']['hdbscan on UMAP'] = True

    # collecting results info
    if hdbs_e is not None:
        results['hdbscan_result on TMT'] = hdbs_e
        print(f"OK: HDBSCAN completed: {hdbs_e.shape}")
        # Save result
        hdbs_e.to_csv(f'HDBSCAN_CPU_results_{dataset_name}.TMT.tsv', sep='\t',
                           index=True)
        results['success']['hdbscan on TMT'] = True
    if hdbs_u is not None:
        results['hdbscan_result on UMAP'] = hdbs_u
        print(f"OK: HDBSCAN completed: {hdbs_u.shape}")
        # Save result
        hdbs_u.to_csv(f'HDBSCAN_CPU_results_{dataset_name}.UMAP_2-coord.tsv',
                      sep='\t', index=True)
        results['success']['hdbscan on UMAP'] = True

        # finish and go back to previous dir
        os.chdir('..')

    else:
        raise RuntimeError('Something went wrong with HDBSCAN')
    # 5. merge all dfs from steps 1-4
    base_lst = [df, pca_result, tsne_result, umap_result, hdbs_e, hdbs_u,
                hdbs_uu]
    list_of_dfs = [e for e in base_lst if e is not None]

    merged_dfs = reduce(lambda left, right: pd.merge(left, right,
                                                     left_index=True,
                                                     right_index=True,
                                                     how='left'),
                         list_of_dfs)

    merged_dfs.reset_index(inplace=True)
    res_markers = f'All_results_{dataset_name}.markers_mapped.tsv'
    if not markers_map.empty:
        merged_markers = pd.merge(merged_dfs, markers_map,
                                  on='Accession',
                                  how='left')
        merged_markers['marker'] = merged_markers['marker'].fillna('unknown')
        nm_dfs1 = predominant_marker_mmapper(
            merged_markers,
            hdbscan_colname='hdb_labels_euclidean_TMT')
        nm_dfs2 = predominant_marker_mmapper(
            nm_dfs1,
            hdbscan_colname='hdb_labels_manhattan_TMT')
        if hdbscan_on_umap:
            nm_dfs3 = predominant_marker_mmapper(
                      nm_dfs2,
                      hdbscan_colname='hdb_labels_euclidean_UMAP_mult_coord')
            nm_dfs4 = predominant_marker_mmapper(
                      nm_dfs3,
                      hdbscan_colname='hdb_labels_manhattan_UMAP_mult_coord')
            nm_dfs4.to_csv(res_markers, sep='\t', index=False)
        else:
            nm_dfs2.to_csv(res_markers, sep='\t', index=False)
    else:
        res_no_markers = f'All_results_{dataset_name}.no_markers_mapped.tsv'
        merged_dfs.to_csv(res_no_markers, sep='\t', index=False)
    os.chdir('..')

    return results


def process_all_datasets(datasets: List[pd.DataFrame], dataset_names: List[str],
                        **kwargs) -> List[Dict[str, Any]]:
    """
    Processing of multiple datasets sequentially with GPU memory management.

    Initializes GPU resources once, then processes each dataset through the
    complete clustering pipeline with automatic memory cleanup between datasets.

    Args:
        datasets (list): List of DataFrames to process
        dataset_names (list): List of dataset names (parallel to datasets)
        **kwargs: Additional arguments passed to process_single_dataset():
            - markers_map (DataFrame): Marker protein annotations
            - pca_comp (float): PCA variance threshold
            - tsne_method, tsne_perplexity, etc.: t-SNE parameters
            - umap_neighbors, umap_min_dist, etc.: UMAP parameters
            - hdbscan_epsilon, hdbscan_min_size, etc.: HDBSCAN parameters
            - hdbscan_on_umap (bool): Multi-dimensional UMAP clustering

    Returns:
        list: List of result dictionaries, one per dataset (see process_single_dataset)
                - Initializes RMM (RAPIDS Memory Manager) once

    Raises:
        SystemExit: If GPU initialization fails

    Notes:
        - Sequential processing prevents GPU memory conflicts
        - GPU cleanup critical for processing multiple datasets
        - Exceptions caught per dataset (does not stop the entire batch);
          a failed dataset is returned as {'dataset', 'error', 'success'},
          where 'success' records the steps completed before the failure
        - The working directory is restored after each dataset
        - The folder of a failed dataset is renamed to {name}_FAILED
          ({name}_FAILED_2, _3, ... if that name is taken)
        - Progress printed as: "Processing dataset {i}/{total}: {name}"
        - All datasets use same parameter settings (**kwargs)
    """

    # Initialize RMM once at the start
    gpu_initialized = gmm.initialize_rmm_once()
    if not gpu_initialized:
        print("GPU initialization failed. Will use CPU fallback for all operations.")

    all_results = []

    for i, (df, name) in enumerate(zip(datasets, dataset_names)):
        print(f"\n{'=' * 60}")
        print(f"Processing dataset {i + 1}/{len(datasets)}: {name}")
        print(f"{'=' * 60}")

        cwd = os.getcwd()
        # filled in step by step, so a failure still reports completed steps
        success = {'pca': False, 'tsne': False, 'umap': False,
                   'hdbscan': False}
        try:
            all_results.append(process_single_dataset(df, name,
                                                      success=success,
                                                      **kwargs))
        except Exception as e:
            print(f"Error processing dataset {name}: {e}")
            all_results.append({'dataset': name, 'error': str(e),
                                'success': success})
        finally:
            # a failed dataset must not leave the next one nested inside it
            os.chdir(cwd)
            gmm.cleanup_gpu_memory()

        folder = os.path.join(cwd, name)
        if 'error' in all_results[-1] and os.path.isdir(folder):
            target, n = f'{folder}_FAILED', 1
            while os.path.exists(target):
                n += 1
                target = f'{folder}_FAILED_{n}'
            try:
                os.rename(folder, target)
                print(f"Output folder of failed dataset {name} renamed to "
                      f"{os.path.basename(target)}")
            except OSError as err:
                print(f"Warning: could not rename folder {folder}: {err}")

    return all_results


def cluster_analysis(files_list,
                     features,
                     datasets,
                     tsne_method,
                     tsne_perplexity,
                     tsne_learning_rate,
                     tsne_n_iter,
                     tsne_init,
                     mymarkers,
                     fileout,
                     hdbscan_epsilon,
                     hdbscan_min_size,
                     hdbscan_min_sample,
                     umap_n_neighbors,
                     umap_min_dist,
                     hdbscan_on_umap,
                     device='gpu'):
    """
    Main entry point for complete clustering workflow orchestration.

    Coordinates data preparation, dataset grouping, and complete clustering
    analysis for all datasets. Produces comprehensive summary statistics.

    Workflow:
        1. Data Preparation: Format files, create dataset combinations
        2. Dataset Processing: Run the clustering pipeline on each dataset
        3. Summary Generation: Aggregate success rates across datasets

    Args:
        files_list (list or str): Input file path(s) or DataFrame(s)
        features (str or DataFrame): Protein features file path or DataFrame
        datasets (str or list): Dataset grouping specification:
            - 'all': Generate all possible combinations
            - list: User-defined combinations (e.g., [['PL1', 'PL2'], ['PL3']])
        tsne_method (str): t-SNE algorithm ('barnes_hut', 'exact', or 'fft')
        tsne_perplexity (int/float): t-SNE perplexity parameter
        tsne_learning_rate (int): t-SNE learning rate
        tsne_n_iter (int): t-SNE iteration count
        tsne_init (str): t-SNE initialization method ('random' or 'pca')
        mymarkers (str or DataFrame): Marker file path or DataFrame
        fileout (str): Output directory suffix
        hdbscan_epsilon (float): HDBSCAN cluster_selection_epsilon
        hdbscan_min_size (int): HDBSCAN minimum cluster size
        hdbscan_min_sample (int): HDBSCAN minimum samples
        umap_n_neighbors (int): UMAP n_neighbors parameter
        umap_min_dist (float): UMAP min_dist parameter
        hdbscan_on_umap (bool): Enable multi-dimensional UMAP clustering

    Returns:
        list: List of result dictionaries from process_all_datasets()
        - Creates 'Step5__Clustering_{fileout}/' directory
        - Changes working directory to clustering directory
        - Processes all datasets through complete pipeline
        - Prints comprehensive summary statistics at the end

    Output Directory Structure:
        Step5__Clustering_{fileout}/
        ├── {dataset1}/
        │   ├── PCA/, tSNE/, UMAP/, HDBSCAN/
        │   └── All_results_{dataset1}.markers_mapped.tsv
        ├── {dataset2}/...
        └── ...

    Notes:
        - PCA variance fixed at 0.99 (99%)
        - All datasets are processed with the same parameters
        - Summary helps identify failed steps across datasets
        - GPU memory managed automatically between datasets
    """

    print('*** - Beginning of clustering workflow - ***\n')
    # prepare datasets and move to a new working directory
    x = dp.data_prep(files_list=files_list,
                     mymarkers=mymarkers,
                     features=features,
                     datasets=datasets,
                     fileout=fileout)

    dfs_dic, markers_map, features_df = x

    # patch for unpacking datasets
    dsets_names = []
    dsets_vals = []
    for key in dfs_dic.keys():
        dsets_names.append(key)
        dsets_vals.append(dfs_dic[key])

    # Process all datasets
    results = process_all_datasets(
        datasets=dsets_vals,
        dataset_names=dsets_names,
        pca_comp=0.99,
        tsne_method=tsne_method,
        tsne_perplexity=tsne_perplexity,
        tsne_learning_rate=tsne_learning_rate,
        tsne_n_iter=tsne_n_iter,
        tsne_init=tsne_init,
        umap_neighbors=umap_n_neighbors,
        umap_min_dist=umap_min_dist,
        markers_map=markers_map,
        hdbscan_epsilon=hdbscan_epsilon,
        hdbscan_min_size=hdbscan_min_size,
        hdbscan_min_sample=hdbscan_min_sample,
        hdbscan_on_umap=hdbscan_on_umap,
        device=device)

    # Analyze results
    successful_pca = sum(1 for r in results if r['success']['pca'])
    successful_tsne = sum(1 for r in results if r['success']['tsne'])
    successful_umap = sum(1 for r in results if r['success']['umap'])

    print(f"\n{'=' * 60}")
    print(f"PROCESSING SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total datasets processed: {len(results)}")
    print(f"Successful PCA: {successful_pca}/{len(results)}")
    print(f"Successful t-SNE: {successful_tsne}/{len(results)}")
    print(f"Successful UMAP: {successful_umap}/{len(results)}")
    failed = [r['dataset'] for r in results if 'error' in r]
    print(f"Failed datasets: {', '.join(failed) if failed else 'none'}")

    return results


#   ---   Execute   ---   #
if __name__ == '__main__':
    single_dfs = glob.glob(
        os.path.join("Frames_ready_for_clustering", "test*.tsv"))
    # os.path.isfile()
    markers_file = sys.argv[1]  # 'markers.tsv'
    features = pd.read_csv(sys.argv[2], sep='\t', header=0)
    # sys.argv[2] is a preprocessed charm file:
    # "Charms/Charms_dataset.tsv"
    #
    aggregation = [['PL1'], ['PL1', 'PL2']]
    # aggregation = []
    method_tsne = 'barnes_hut'  # makeit user input
    # _ = cluster_analysis(single_dfs, features, aggregation,
                         # method_tsne, perplexity, markers_file, verbose)

