import os
import gc
import sys
import ast
import numpy as np
import pandas as pd
import lopit_utils
import psm_diagnostics as dia

"""
Data filtering and quality control for LOPIT PSM data.

This module performs multi-level filtering on Proteome Discoverer PSM output
to retain high-quality quantification data. Applies thresholds for
PSM ambiguity, contaminants, isolation interference, SPS mass matches, and
reporter ion signal-to-noise ratios.
"""


def safe_gard():
    """
    Provide default fill values for missing PSM data to ensure filtering.

    Returns:
        dict: Column names mapped to default values that trigger elimination
            in downstream filtering conditions
    """

    dic = {'Quan.Info': '', 'Marked.as': '',
           'Number.of.Protein.Groups': 100, 'Rank': 100,
           'Search.Engine.Rank': 100, 'Concatenated.Rank': 100,
           'Isolation.Interference.in.Percent': 100,
           'SPS.Mass.Matches.in.Percent': 0, 'Average.Reporter.SN': 0}
    return dic


def df_reduction(odf, exclude, sn_value):
    """
    Apply stringent quality filters to PSM data.

    Filters PSMs based on ambiguity, contaminants, protein group uniqueness,
    search engine ranks, isolation interference, SPS mass matches, ion injection
    time, and reporter signal-to-noise ratio.

    Args:
        odf (DataFrame): Original PSM data from Proteome Discoverer
        exclude (str): Taxon name to exclude (e.g., host species), or ';' to bypass
        sn_value (float): Minimum average reporter signal-to-noise threshold

    Returns:
        DataFrame: Filtered PSMs passing all quality criteria
    """

    df = odf.copy(deep=True)
    original = summary_stats(df, 'Master.Protein.Accessions', 'Pre',
                             'original')
    # fillna with values that ensure data elimination based on conditions below
    df.fillna(value=safe_gard(), inplace=True)
    # drop unidentified accessions
    df.dropna(subset=['Master.Protein.Accessions'], inplace=True)
    nonnan = summary_stats(df, 'Master.Protein.Accessions', 'Post',
                           'with Master Protein identification')

    # --- conditions for data to keep --- #
    k = (
        (df['PSM.Ambiguity'] == 'Unambiguous') &  # retain only unambiguous PSMs
        (df['Contaminant'] == False) &  # PSMs annotated as contaminants
        ~(df['Master.Protein.Accessions'].str.contains('Cont_')) &  # contaminant
        ~(df['Protein.Accessions'].str.contains('Cont_')) &  # contaminants
        ~(df['Marked.as'].str.contains(';')) &  # ambiguous
        ~(df['Marked.as'].str.contains(exclude)) &  # contaminants, see bypass
        (df['Number.of.Protein.Groups'] == 1) &  # match a unique protein group
        (df['Rank'] == 1) &  # PSMs of rank = 1
        (df['Search.Engine.Rank'] == 1) &  # PSMs of rank = 1 by search engine
        (df['Concatenated.Rank'] == 1) &  # target and decoy PSMs matched to a
        # given spectrum and ranked by their score
        (df['MS.Order'] == 'MS2') &  # PSMs identified for MS2-spectra
        (df['Isolation.Interference.in.Percent'] <= 50) &  # remove PSMs with
        # isolation interference > 50 %
        (df['SPS.Mass.Matches.in.Percent'] >= 50) &  # remove PSMs with fewer
        # than half SPS precursors matched
        (df['Ion.Inject.Time.in.ms'] <= 50) &  # keep PSMs with inject time < 50
        (df['Average.Reporter.SN'] >= sn_value) &  # remove PSMs with low S/N
        (df['Quan.Info'] != 'NoQuanLabels')  # remove entries == "NoQuanLabels"
        )

    new_df = df.loc[k]
    pre = summary_stats(df, 'Master.Protein.Accessions', 'Pre',
                        '(NoQuanLabels)')
    post = summary_stats(new_df, 'Master.Protein.Accessions', 'Post',
                         '(NoQuanLabels)')
    cat_stats = pd.concat([original, nonnan, pre, post])
    cat_stats.drop_duplicates(inplace=True)
    cat_stats.to_csv('Filtering_1-report.tsv', sep='\t', index=True,
                     na_rep='NA')
    if new_df.empty:
        print(f'FATAL ERROR caused by an empty dataframe.\n'
              f'This means that first filtering step failed because of empty '
              f'or nan values in at least one of the following columns:\n'
              f'{safe_gard().keys()}')
        sys.exit(-1)
    return new_df


def summary_stats(df, col, bname, m):
    """
    Calculate unique protein counts per experiment for filtering reports.

    Args:
        df (DataFrame): PSM data with 'Experiment' column
        col (str): Column name to count unique values (typically
        'Master.Protein.Accessions')
        bname (str): Base name for status label ('Pre' or 'Post')
        m (str): Message describing the filtering stage

    Returns:
        DataFrame: Unique protein counts per experiment with a status label
    """

    grp = df.groupby('Experiment')
    # f = pd.DataFrame(grp[col].apply(lambda x: len(x)))
    u = pd.DataFrame(grp[col].apply(lambda x: len(set(x))))
    u['Status/Dataset type'] = f'{bname} unique {m}'
    print(f'***  {bname}-filtering {m}: '
          f'total UNIQUE proteins in dataset is: \n{u}***')
    return u


def remove_cols_mval(df, threshold):
    """
    Remove columns that exceed the missing value threshold.

    Args:
        df (DataFrame): PSM data
        threshold (float): Maximum fraction of missing values allowed (0-1)

    Returns:
        DataFrame: Data with high-missing-value columns removed
    """

    ls = []
    for col in df.columns.to_list():
        size = len(df[col])
        t = [type(i) for i in df[col].to_list()]
        print('df[col', df[col].to_list())
        print(t)
        nans = len([i for i in df[col] if np.isnan(i)])
        if nans / size > threshold:
            ls.append(col)
    if ls:
        df.drop(ls, inplace=True, axis=1)
        print(f'The following columns contain over {threshold} MV and have'
              f' been removed:\n{ls}')
    return df


def missing_values_calculation(df, verbosity):
    """
    Calculate missing value statistics for TMT reporter ion channels.

    Args:
        df (DataFrame): Filtered PSM data with TMT quantification columns
        verbosity (bool): If True, write per-experiment output files

    Returns:
        DataFrame: PSM data with missing value metrics calculated
    """

    dfs = []
    for experiment, subdf in df.groupby('Experiment'):
        subdf.dropna(axis=1, how='all', inplace=True)
        sdf_cols = list(subdf.filter(regex=r'^TMT.*\d+').columns)
        s = lopit_utils.nan(subdf, sdf_cols)
        dfs.append(s)

    # writing first level filtered dfs by experiment
    if verbosity:
        for subdf in dfs:
            exp = list(set(subdf['Experiment'].to_list()))
            subdf.to_csv(f'mv_calculated_by_{exp[0]}.tsv', sep='\t',
                         index=False, na_rep='NA')

    #   ---   concatenate first level filted subdfs and writing   ---
    full_df = pd.concat(dfs)
    full_df.to_csv(f'mv_calculated_full_df.tsv', sep='\t',
                   index=False, na_rep='NA')
    return full_df


def does_exclude_exists(df, exclude):
    """
    Validate that specified taxon exclusion string exists in PSM data.

    Args:
        df (DataFrame): PSM data with 'Marked.as' column
        exclude (str): Taxon name to check, or ';' to bypass validation

    Returns:
        bool: True if exclude string found or bypass enabled, False otherwise
    """

    if exclude == ';':  # force bypass
        return True
    my_series = list(set(df['Marked.as'].str.contains(exclude).to_list()))

    try:
        if True in my_series:
            return True
        else:
            print('Error: taxon name does not exist in PSMs file')
            print(f'Available values in Marked.as: {df["Marked.as"].unique()[:10]}')
            return False  # Don't exit, let the caller handle
    except Exception as e:
        print(f'Error checking taxon name: {e}')
    return True  # Allow bypass on error


def run_data_filter(arg1, density, fileout, outname, exclude, sn_value):
    """
    Main orchestration function for PSM filtering workflow.

    Applies quality filters, validates taxon exclusion, generates comparative
    diagnostic plots, calculates missing values, and writes filtered output.

    Args:
        arg1 (str or DataFrame): Path to the PSM file or the preloaded DataFrame
        density (bool or str): Whether to generate density plots
        fileout (bool or str): Whether to write intermediate output files
        outname (str): Output name prefix for directory and files
        exclude (str or None): Taxon name to exclude, or None/'other' to bypass
        sn_value (float): Minimum average reporter signal-to-noise threshold

    Returns:
        DataFrame: Filtered PSM data with missing value calculations
    """

    print('\n*** - Beginning of data filtering workflow - ***\n')
    directory = lopit_utils.create_dir('Step2_',
                                       f'First_filter_{outname}')
    os.chdir(directory)

    #   ---  Program  ---   #
    if isinstance(fileout, str):
        fileout = ast.literal_eval(fileout)
    if isinstance(density, str):
        density = ast.literal_eval(density)
    if isinstance(arg1, pd.DataFrame):
        pre_parsed_psm = arg1
    else:
        pre_parsed_psm = pd.read_csv(arg1, sep='\t', header=0,
                                     engine='python')
    lopit_utils.check_names(pre_parsed_psm['Experiment'].unique(), 'Experiment')

    # check if declared taxon name exists in 'Marked.as' field.
    pre_parsed_psm['Marked.as'] = pre_parsed_psm['Marked.as'].fillna(';')
    if exclude is None or exclude.lower() == 'other':  # bypass when
        # no other taxon is expected in pd out
        exclude = ';'

    _ = does_exclude_exists(pre_parsed_psm, exclude)

    # proceed with the initial reduction
    filt_df = df_reduction(pre_parsed_psm, exclude, sn_value)
    taginf = lopit_utils.custom_taginf(lopit_utils.taginf, pre_parsed_psm)

    #   ---
    script_path = os.path.realpath(__file__)
    with open(f'Command_line.txt', 'w') as output:
        line = f'program: {script_path}\ninput: {os.path.abspath(arg1)}\n'
        line += f'density: {str(density)}\nwriteout: {str(fileout)}'
        output.write(line)
    if fileout:
        filt_df.to_csv('Filtered1_df.tsv', sep='\t', index=False)

    dfs_to_compare = [(pre_parsed_psm.copy(deep=True), 'pre'),
                      (filt_df.copy(deep=True), 'post')]
    boxplots = dia.comparative_box_plots(dfs_to_compare, taginf, fileout)
    histoplots = dia.comparative_hist(dfs_to_compare, density, taginf)
    comp_plots = boxplots + histoplots

    # create a single pdf from multiple pdfs
    print('Rendering plots ...')
    fileoutpath = os.path.join(os.getcwd(), 'Comparative_plots.filter1.pdf')
    _ = lopit_utils.merge_pdfs(comp_plots, outname=fileoutpath)

    # *-*-* garbage collection *-*-* #
    collected = gc.collect()
    print(f'{collected} garbage objects were collected')
    processed_df = missing_values_calculation(filt_df, fileout)
    os.chdir('../..')
    print('*** - Filtering  workflow has finished -***\n')
    return processed_df


#  ---  Execute  ---  #
'''
script.py <original PSM from PD> <density: True or False>
PSM = path\\to\\Data\
PSM += \\Nov_2021_Mascot\\sample_20211127_PmarLOPIT_Mascot_multicon_PSMs.txt 
density: False
write file out: False
outname: name to write out
'''
if __name__ == '__main__':
    # _ = run_data_filter(sys.argv[1], sys.argv[2], sys.argv[3],
    #                     sys.argv[4], sys.argv[5])
    print('Program has finished')
