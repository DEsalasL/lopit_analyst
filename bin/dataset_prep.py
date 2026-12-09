import os
import sys
import lopit_utils
import pandas as pd
from functools import reduce
from itertools import combinations
from natsort import natsorted
try:
    import rmm, cudf
    from cuml.manifold import TSNE
    from cuml import UMAP
    from cuml.cluster import HDBSCAN
    from cuml.decomposition import TruncatedSVD
    cuml = True
    sklearn = False
    rmm.reinitialize(pool_allocator=True,
                     managed_memory=True)
except ImportError:
    sklearn = True
    cuml = False
    from sklearn.manifold import TSNE
    from umap import UMAP

"""
Dataset preparation utilities for LOPIT clustering analysis.

This module handles data preprocessing for clustering workflows, including:
- Loading and organizing multiple experiment files
- Creating experiment combinations for comparative analysis
- Multi-indexing DataFrames for efficient data handling
- Merging datasets and managing accessory files (markers, features)
- GPU/CPU compatibility with automatic fallback (cuML -> scikit-learn/UMAP)

The module automatically detects GPU availability and uses cuML for accelerated
computation when possible, falling back to scikit-learn/UMAP on CPU-only systems.
"""


def create_dic_df(files_list):
    """
    Load experiment files or DataFrames into a dictionary organized by experiment.

    Reads TSV files or DataFrame objects and organizes them by their 'Experiment'
    field, retaining only essential columns (Accession, calc.pI, PSMs, TMT channels).

    Args:
        files_list (str, list, or DataFrame): Single file path, list of file paths,
            or DataFrame(s) to process. Each must contain an 'Experiment' column.

    Returns:
        dict: Dictionary mapping experiment names to filtered DataFrames
            {experiment_name: DataFrame}

    Raises:
        SystemExit: If entry is neither a valid file nor a DataFrame
    """

    if isinstance(files_list, str):
        files_list = [files_list]
    my_dfs = {}
    for entry in files_list:
        if isinstance(entry, pd.DataFrame):
            full_df = entry.copy(deep=True)
        else:
            if os.path.isfile(entry):
                full_df = pd.read_csv(entry, header=0, sep='\t')
            else:
                print(f'Input {entry} is not a file or dataframe')
                sys.exit(-1)
        lopit_utils.check_names(full_df['Experiment'].unique(), 'Experiment')

        experiment = list(set(full_df['Experiment'].to_list()))[0]
        cols = kept_columns(full_df)
        if experiment not in my_dfs.keys():
            my_dfs[experiment] = full_df.loc[:, cols]
        else:
            print(f'something is wrong with the input file:\n {entry}')
    return my_dfs


def kept_columns(df):
    """
    Extract column names given the experiment combination for clustering analysis.

    Identifies and returns column names needed for clustering: Accession,
    calc.pI, PSM counts per protein group, and TMT quantification channels.

    Args:
        df (DataFrame): Input dataframe with proteomics data

    Returns:
        list: Column names in order: ['Accession', calc.pI columns,
            PSMs columns, TMT channels]
    """

    calc_pi = df.filter(regex='^calc.pI').columns.to_list()
    psms_pg = df.filter(regex='^Number.of.PSMs.per.Protein.Group'
                             ).columns.to_list()
    tmt = df.filter(regex='^TMT').columns.to_list()
    cols = ['Accession'] + calc_pi + psms_pg + tmt
    return cols


def create_combinations(experiments_list):
    """
    Generate all possible experiment combinations for comparative analysis.

    Creates all possible groupings of experiments from single experiments up to
    all experiments combined, enabling comprehensive pairwise and multi-way
    comparisons.

    Args:
        experiments_list (list): List of experiment names/identifiers

    Returns:
        list: List of lists, where each inner list is one combination of experiments.
            Combinations range from size 1 to len(experiments_list).

    """

    ranges = [key + 1 for key in range(1, len(experiments_list) + 1)]
    tmp_set = [list(combinations(experiments_list, g)) for g in ranges]
    datasets = []
    for lista in tmp_set:
        for tupla in lista:
            datasets.append(list(tupla))
    return datasets


def dataset_to_dic(dic):
    """
    Add dataset labels and multi-level indexing to experiment DataFrames.

    Processes each experiment DataFrame by adding a 'Dataset' column and
    converting to multi-indexed format with Dataset, Accession, calc.pI,
    and PSM counts as index levels.

    Args:
        dic (dict): Dictionary of {experiment_name: DataFrame}

    Returns:
        dict: Dictionary of {experiment_name: multi_indexed_DataFrame}
            where each DataFrame has:
            - MultiIndex: (Dataset, Accession, calc.pI, Number.of.PSMs.per.Protein.Group)
            - Columns: TMT channels only (all as float64)
    """

    newdic = {}
    for experiment in dic.keys():
        df_copy = dic[experiment].copy(deep=True)
        df_copy['Dataset'] = experiment
        miindex_df = multi_indexing_df(df_copy, experiment)
        dtypes = {col: 'float64' for col in
                  miindex_df.filter(regex='^TMT').columns.to_list()}
        miindex_df = miindex_df.astype(dtypes)
        newdic[experiment] = miindex_df
    return newdic


def multi_indexing_df(df, dataset):
    """
    Convert DataFrame to a multi-indexed format optimized for clustering.

    Sets up a four-level MultiIndex (Dataset, Accession, calc.pI, PSM counts)
    and retains only TMT quantification columns. Standardizes column names
    and ensures all TMT values are float64.

    Args:
        df (DataFrame): Input dataframe with 'Dataset', 'Accession', 'calc.pI',
            'Number.of.PSMs.per.Protein.Group', and TMT columns
        dataset (str): Dataset name for validation

    Returns:
        DataFrame: Multi-indexed DataFrame containing only TMT columns as float64
        Modifies df in-place by renaming columns and setting MultiIndex
    """

    subc = list(set([col.rsplit('.')[-1] for col in df.columns.to_list()]))
    e = [col for col in subc if (col != 'Accession') and (col != 'Dataset')][0]
    if e == dataset:
        n = {f'calc.pI.{e}': 'calc.pI',
             f'Number.of.PSMs.per.Protein.Group.{e}':
                 'Number.of.PSMs.per.Protein.Group'}
        df.rename(columns=n, inplace=True)
    #   ---  leave only tmt cols for clustering methods  ---   #
    index_names = ['Dataset', 'Accession', 'calc.pI',
                   'Number.of.PSMs.per.Protein.Group']
    indexes = zip(df['Dataset'], df['Accession'],
                  df['calc.pI'], df['Number.of.PSMs.per.Protein.Group'])

    df.index = pd.MultiIndex.from_tuples(indexes, names=index_names)
    tmt = df.filter(regex='^TMT').columns.to_list()
    for col in df.columns.to_list():
        if col not in tmt:
            del df[col]
    dtypes = {col: 'float64' for col in
              df.filter(regex='^TMT').columns.to_list()}
    df = df.astype(dtypes)
    return df


def dataset_grouping(dfs_dic, combos, dstype):
    """
    Merge individual experiments into combined datasets based on combinations.

    Creates merged datasets by combining experiments according to specified
    combinations. Handles inner joins, removes duplicates, standardizes column
    names, and recalculates PSM counts for merged datasets.

    Args:
        dfs_dic (dict): Dictionary of {experiment_name: DataFrame}
        combos (list): List of experiment combinations (each a list of exp names)
        dstype (str): 'all' to process all combinations, or 'user_defined' for
            subset specified in combos

    Returns:
        dict: Dictionary of {dataset_name: multi_indexed_DataFrame} including
            both individual experiments and merged datasets
        Prints status messages for each dataset grouping operation

    Raises:
        SystemExit: If no dataframes found for a combination (invalid experiment
            names or incorrect format), if an experiment or column name to be
            merged contains '_', if experiments to be merged share a column
            name other than Accession (after calc.pI is named per experiment
            and the PSM total dropped), or if calc.pI is not numeric or
            differs between experiments
    """

    comb_dic = {''.join(comb): comb for comb in combos}
    if dstype == 'all':
        mixes = dataset_to_dic(dfs_dic)
    else:
        subset_dic = {k: dfs_dic[k] for k in comb_dic.keys()
                      if k in dfs_dic.keys()}
        mixes = dataset_to_dic(subset_dic)
    for c in comb_dic.keys():
        if c not in mixes.keys():
            print(f'Grouping Dataset: {c}')
            keys = [k for k in dfs_dic.keys() if k in comb_dic[c]]
            dfs = [dfs_dic[k] for k in keys]
            if not dfs:
                print(f"No dataframes found for {c}. Please check value "
                      f"declared contains experiment groups separated by '-' "
                      f"and multiple groups are separated by ','.\n"
                      f"Exiting program...")
                sys.exit(-1)
            # '_' is reserved for the suffixes pandas gives clashing columns
            underscored = [k for k in comb_dic[c] if '_' in k] + [
                col for df in dfs for col in df.columns if '_' in col]
            if underscored:
                print(f"Experiment and channel names must not contain '_': "
                      f"{underscored}.\nExiting program...")
                sys.exit(-1)
            # an interlaced experiment's pI and PSM total carry no experiment
            # suffix; name the pI after its experiment and drop the total,
            # which is recomputed from the plex columns, so no names clash
            total = 'Number.of.PSMs.per.Protein.Group'
            dfs = [df.rename(columns={'calc.pI': f'calc.pI.{k}'}).drop(
                columns=total, errors='ignore') for k, df in zip(keys, dfs)]
            names = [col for df in dfs for col in df.columns
                     if col != 'Accession']
            clashes = sorted({col for col in names if names.count(col) > 1})
            if clashes:
                print(f'Experiments of {c} share column names: {clashes}.\n'
                      f'Exiting program...')
                sys.exit(-1)
            mix = reduce(lambda left, right: pd.merge(left, right,
                                                      on='Accession',
                                                      how='inner'),
                         dfs)
            torem, new_psms_values = new_psms(mix)
            #  --- pI is per protein, so every experiment repeats it ---   #
            pi = mix.filter(regex='^calc.pI').columns.to_list()
            try:
                # as numbers: one file may store a whole-number pI as int
                pi_values = mix[pi].astype(float)
            except ValueError:
                print(f'calc.pI is not numeric in {c}.\nExiting program...')
                sys.exit(-1)
            if not all(pi_values[col].equals(pi_values[pi[0]])
                       for col in pi[1:]):
                print(f'calc.pI differs between the experiments of {c}.\n'
                      f'Exiting program...')
                sys.exit(-1)
            no_dups = mix.drop(columns=pi[1:] + torem).rename(
                columns={pi[0]: 'calc.pI'})
            new_no_dups = pd.merge(no_dups, new_psms_values,
                                   on='Accession', how='inner')
            new_no_dups['Dataset'] = c
            multi_index_df = multi_indexing_df(new_no_dups, c)
            mixes[c] = multi_index_df
    return mixes


def new_psms(df):
    """
    Calculate aggregated PSM counts across merged experiments.

    Sums PSM counts from multiple experiments to generate a single
    'Number.of.PSMs.per.Protein.Group' column for merged datasets.
    Excludes columns with underscores which indicate redundant entries, and
    the unsuffixed total of an interlaced experiment, whose plex columns are
    summed instead.

    Args:
        df (DataFrame): Dataframe with multiple PSM count columns from
            different experiments

    Returns:
        tuple: (columns_to_remove, aggregated_psm_df)
            - columns_to_remove (list): Original PSM column names
            - aggregated_psm_df (DataFrame): Two columns - 'Accession' and
              'Number.of.PSMs.per.Protein.Group' (sum across experiments)
    """

    total = 'Number.of.PSMs.per.Protein.Group'
    c = df.filter(regex=f'^{total}').columns.to_list()
    newc = [i for i in c if '_' not in i]
    # an interlaced experiment also carries the sum of its plex columns
    per_exp = [i for i in newc if i != total]
    psms = df.copy(deep=True)
    psms.set_index('Accession', inplace=True)
    psms = psms.loc[:, per_exp]
    gdf = pd.DataFrame(psms.sum(1), columns=[total])
    gdf.reset_index(inplace=True)
    return newc, gdf


def check_label_len(df, label):
    """
    Validate number of unique marker labels (excluding 'unknown').

    Extracts unique values from a label column, removes 'unknown' entries,
    and returns naturally sorted list of valid labels.

    Args:
        df (DataFrame): Dataframe containing label column
        label (str): Column name to check (typically 'marker')

    Returns:
        list: Naturally sorted unique label values (excluding 'unknown')
    """

    vals = list(df[label].unique())
    if 'unknown' in vals:
        vals.remove('unknown')
    vals = natsorted(vals)
    return vals


def accessory_data(entry1, entry2, global_df):
    """
    Load and validate marker and accessory files.

    Reads marker proteins and protein features files, validates their format,
    checks accession compatibility with the main data, and ensures marker count
    doesn't exceed the color palette limit (50 classes).

    Args:
        entry1 (str or None): Path to the markers file (TSV/CSV with 'Accession'
            and 'marker' columns)
        entry2 (str or None): Path to the protein features file (TSV)
        global_df (DataFrame): Global dataframe containing all unique accessions
            from experiments for validation

    Returns:
        tuple: (markers_df, features_df)
            - markers_df (DataFrame): Validated markers with harmonized accessions,
              or empty DataFrame if None provided
            - features_df (DataFrame): Validated features with harmonized accessions,
              or empty DataFrame if None provided
        - Prints status messages
        - Replaces spaces and hyphens with underscores in marker names

    Raises:
        SystemExit: If markers file has >50 unique classes (color palette limit)
            or required columns missing
    """

    if entry1 is not None:
        markers_map = pd.read_csv(entry1, sep=r'\t|,', header=0,
                                  engine='python')
        cnames = markers_map.columns.to_list()
        if not {'Accession', 'marker'}.issubset(cnames):
            print('marker file does not contain a column identified '
                  'as Accession or marker, or both')
        markers_map['marker'] = markers_map['marker'].replace(' |-', '_',
                                                              regex=True)
        markers_label = check_label_len(markers_map, 'marker')
        if len(markers_label) > 50:
            print('Markers file contains over 50 classes (unique compartments'
                  ' + unknown).\nColor palette for over 50 classes is not '
                  'currently supported in lopit_utils (lines 31-40).\n'
                  'Exiting program...')
            sys.exit(-1)
    else:
        print('Markers file has not been declared. A mock list will be created')
        markers_map = pd.DataFrame()
    #   --- reading input files or organizing dfs ---   #
    if entry2 is not None:
        features_df = pd.read_csv(entry2, sep="\t", header=0,
                                  engine='python')
    else:
        print('No protein feature file has been provided')
        features_df = pd.DataFrame()

    out_dfs = []
    for df in [(markers_map, 'marker'),
               (features_df, 'features file')]:
        dataframe, dtype = df
        if dataframe.empty:
            out_dfs.append(dataframe)
        else:
            # print(f'working on: {dtype}')
            out_dfs.append(lopit_utils.accesion_checkup(global_df,
                                                        dataframe,
                                                        dtype))

    nmarkers_map, nfeatures_df= out_dfs
    return nmarkers_map, nfeatures_df,


#----
def data_prep(files_list, mymarkers, features, datasets,
              fileout):
    """
    Main orchestration function for the dataset preparation pipeline.

    Coordinates the complete data preparation workflow including loading files,
    creating experiment combinations, merging datasets, validating accessory
    files, and organizing outputs.

    Args:
        files_list (list or str): File path(s) or DataFrame(s) to process
        mymarkers (str or None): Path to markers file
        features (str or None): Path to protein features file
        datasets (str or list): Either 'all' to generate all combinations, or
            list of user-defined experiment combinations (each as a list of
            experiment names joined by '-', multiple groups separated by ',')
        fileout (str): Output directory suffix

    Returns:
        tuple: (dfs_dic, markers_map, features_df)
            - dfs_dic (dict): All datasets (individual plus merged) as
              {dataset_name: multi_indexed_DataFrame}
            - markers_map (DataFrame): Validated marker proteins
            - features_df (DataFrame): Validated protein features
        - Creates directory 'Step5__Clustering_{fileout}' and changes to it
        - Prints dataset information and status messages
    """

    print('*** - Preparing datasets - ***\n')

    my_dfs = create_dic_df(files_list)
    newdir = lopit_utils.create_dir('Step5__Clustering',
                                    f'{fileout}')
    # moving into the new directory
    os.chdir(newdir)
    #   --- datasets combinations ---   #
    if datasets == 'all':
        datasets = create_combinations(list(my_dfs.keys()))
        dfs_dic = dataset_grouping(my_dfs, datasets, 'all')

    else:
        dfs_dic = dataset_grouping(my_dfs, datasets, 'user_defined')

    datasets = list(dfs_dic.keys())
    print('Requested datasets are:\n', datasets)

    #   --- accession checkup and update of additional files  ---   #
    global_df = pd.DataFrame(pd.concat([my_dfs[k].loc[:, 'Accession']
                                        for k in my_dfs.keys()]))
    global_df.drop_duplicates(inplace=True)
    markers_map, features_df= accessory_data(mymarkers,
                                                              features,
                                                              global_df)
    return dfs_dic, markers_map, features_df
