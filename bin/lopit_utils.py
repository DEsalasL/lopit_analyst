import os
import re
import gc
import sys
import json
import string
import pathlib
import numpy as np
import pandas as pd
from PIL import Image
from functools import reduce
import plotly.express as px
from itertools import product
from collections import Counter
import warnings
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
from pypdf import PdfWriter, PdfReader
# from SVM_KNN_RF_clustering import write_mydf
from itertools import combinations, zip_longest
from matplotlib.backends.backend_pdf import PdfPages
from dash import Dash, dcc, html, Input, Output, callback
from sklearn.metrics import (precision_recall_curve, roc_curve,
                             precision_score, recall_score, f1_score)

"""
Utility functions for LOPIT data analysis and visualization.

This module provides a comprehensive set of helper functions for processing,
analyzing, and visualizing LOPIT proteomics data, including:
- Data formatting and preparation (PSMs, proteins, phenotype data)
- TMT channel management and color assignments
- Figure generation and PDF/image manipulation
- Missing value analysis and filtering
- Machine learning utilities (threshold optimization, predictions)
- Clustering analysis and cluster comparison
- Efficiency calculations for TMT labeling
- DataFrame merging and manipulation

Constants:
    tmt_chans (list): Available TMT channel names (TMT126-TMT135N)
    colors (list): Color palette for visualizations
"""



#   ---   available TMT channels, internal equivalences, and colors ---   #

#   ---   colors and tmt channels   ---   #
tmt_chans = ['TMT126', 'TMT127N', 'TMT127C', 'TMT128N', 'TMT128C',
             'TMT129N', 'TMT129C', 'TMT130N', 'TMT130C', 'TMT131N',
             'TMT131C', 'TMT132N', 'TMT132C', 'TMT133N', 'TMT133C',
             'TMT134N', 'TMT134C', 'TMT135N']

colors = ['gold', '#fb9a99', '#e31a1c', '#a6cee3', '#1f78b4',
          '#fdbf6f', '#ff7f00', '#e3e3e3', '#6a3d9a', '#b2df8a',
          '#33a02c', '#f720e5', '#66071c', '#0fa6f7', '#4d4343',
          '#91e2e3', '#013738', '#f57ad6', '#75391e', '#827542',
          '#718063', '#03558c', '#f1f2a0', '#1c038c', '#3e14fa',
          '#ffe0f1', '#7502f7', '#f2555d', '#0aedf5', '#e6f7e1',
          '#a9c1f1', '#5c3641', '#f7bdf3', '#98c2a7', '#999b84',
          '#f6546a', '#bada55', '#ffc0a1', '#a8abe0', '#02a4d3',
          '#2c2422', '#f4e9e5', '#552e65', '#4a5722', '#f8fbee',
          '#89856f', '#f9f8f5', '#0d1611', '#e6f8ee', '#03182c']



#   --- patch for bug in the large pivot table function  ---   #

def name_combos():
    """
    Generate all possible 4-digit combinations for TMT channel naming.

    Returns:
        list: List of TMT channel name combinations (e.g., ['TMT126', ...])
    """

    digits = list(string.digits[1:])
    combos = []
    for comb in combinations(digits, 4):
        c = ''.join(comb)
        combos.append(f'TMT{c}')
    return combos


def set_tag_info(long_lst, short_lst):
    """
    Pair elements from two lists of equal length, excluding None values.

    Args:
        long_lst (list): First list of values
        short_lst (list): Second list of values

    Returns:
        list: List of paired tuples excluding pairs with None values
    """

    l = []
    for i in (list(p for p in pair) for pair in zip_longest(long_lst, short_lst)
              if None not in pair):
        l.append(i)
    return l


combos = name_combos()


def set_tags(names, colors, tmt_chans):
    """
    Create a mapping dictionary of TMT channels to name-color combinations.

    Args:
        names (list): TMT channel name combinations
        colors (list): Color values for visualization
        tmt_chans (list): Standard TMT channel names

    Returns:
        dict: Dictionary mapping TMT channels to color-name combinations
    """

    c = set_tag_info(names, colors)
    return {entry[1]: entry[0] for entry in set_tag_info(c, tmt_chans)}


taginf = set_tags(combos, colors, tmt_chans)


def custom_taginf(tags, df):
    """
    Filter the tag-information dictionary to include only TMT quantitative columns
    present in DataFrame.

    Args:
        tags (dict): Tag information dictionary
        df (DataFrame): Data frame with TMT columns

    Returns:
        dict: Filtered tag dictionary containing only columns in df
    """

    all_cols = list(df.filter(regex=r'^TMT.*\d+').columns)
    return {k: tags[k] for k in tags.keys() if k in all_cols}


#   --- end of the patch for the large pivot table module bug ---   #

#    --- writing command lines ---   ###
def command_line_out(suffix, **kwargs):
    """
    Write command-line arguments to a text file for reproducibility.

    Args:
        suffix (str): File suffix for output filename
        **kwargs: Command-line arguments as key-value pairs

    Returns:
        str: 'Done' upon successful completion
        Creates file 'command_line_out_{suffix}.txt' in the current directory
    """

    line = ''
    for k in kwargs.keys():
        if k == 'subparser_name':
            line += f'{k}: {os.path.realpath(__file__)}\n'
        else:
            line += f'{k}: {kwargs[k]}\n'
    with open(f'command_line_out_{suffix}.txt', 'w') as out:
        out.write(line)
    return 'Done'


#  --- patchworklib object layout
def pw_object_layout(lst_w_pw_obj):
    """
    Arrange patchworklib plot objects in predefined layouts based on list length.

    Supports layouts for 1-10 plot objects with optimized arrangements.

    Args:
        lst_w_pw_obj (list): List of patchworklib plot objects

    Returns:
        dict or None: Dictionary with layout number as key and arranged plots as value,
                     None if more than 10 objects are provided
    """

    if len(lst_w_pw_obj) == 1:
        return {1: (lst_w_pw_obj[0])}
    elif len(lst_w_pw_obj) == 2:
        return {2: (lst_w_pw_obj[0] | lst_w_pw_obj[1])}
    elif len(lst_w_pw_obj) == 3:
        return {3: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2])}
    elif len(lst_w_pw_obj) == 4:
        return {4: (lst_w_pw_obj[0] | lst_w_pw_obj[1]) |
                   (lst_w_pw_obj[2] | lst_w_pw_obj[3])}
    elif len(lst_w_pw_obj) == 5:
        return {5: (lst_w_pw_obj[0] | lst_w_pw_obj[1]) |
                   (lst_w_pw_obj[2] | lst_w_pw_obj[3]) / (lst_w_pw_obj[4])}
    elif len(lst_w_pw_obj) == 6:
        return {6: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2]) /
                   (lst_w_pw_obj[3] | lst_w_pw_obj[4] | lst_w_pw_obj[5])}
    elif len(lst_w_pw_obj) == 7:
        return {7: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2] |
                    lst_w_pw_obj[3]) / (lst_w_pw_obj[4] | lst_w_pw_obj[5] |
                                        lst_w_pw_obj[6])}
    elif len(lst_w_pw_obj) == 8:
        return {8: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2] |
                    lst_w_pw_obj[3]) / (lst_w_pw_obj[4] | lst_w_pw_obj[5] |
                                        lst_w_pw_obj[6] | lst_w_pw_obj[7])}
    elif len(lst_w_pw_obj) == 9:
        return {9: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2]) /
                   (lst_w_pw_obj[3] | lst_w_pw_obj[4] | lst_w_pw_obj[5]) /
                   (lst_w_pw_obj[6] | lst_w_pw_obj[7] | lst_w_pw_obj[8])}
    elif len(lst_w_pw_obj) == 10:
        return {10: (lst_w_pw_obj[0] | lst_w_pw_obj[1] | lst_w_pw_obj[2] |
                     lst_w_pw_obj[3]) /
                    (lst_w_pw_obj[4] | lst_w_pw_obj[5] | lst_w_pw_obj[6] |
                     lst_w_pw_obj[7]) /
                    (lst_w_pw_obj[8] | lst_w_pw_obj[9])}
    else:
        return None


def rendering_figures(dic, out_file):
    """
    Save the figure layout dictionary to a PDF file.

    Args:
        dic (dict or object): Figure layout object with savefig method
        out_file (str): Output file path

    Returns:
        str: 'Done' upon success

    Raises:
        SystemExit: If dic is None (too many objects for a single figure)
    """

    print('Rendering figures...', sep=' ', end='\n', file=sys.stdout, flush=True)
    if dic is not None:
        dic.savefig(out_file)
        return 'Done'
    else:
        print('Too many objects to draw in a single figure',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)


def compare_loop(list_with_tuples):
    """
    Generate and save PDF figures for a list of figure-name tuples.

    Args:
        list_with_tuples (list): List of tuples containing ([figures], output_name)

    Returns:
        list: List of generated PDF file paths
    """

    file_paths = []
    for tup in list_with_tuples:
        fig_lst, oname = tup
        if len(fig_lst) > 1:
            my_layout = pw_object_layout(fig_lst)[len(fig_lst)]
        elif len(fig_lst) == 1:
            my_layout = fig_lst[0]
        else:
            print('***  Warning  *** : emtpy figure:\n', fig_lst, oname,
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            my_layout = None
        out_name = os.path.join(os.getcwd(), f'{oname}.pdf')
        if my_layout is not None:
            _ = rendering_figures(my_layout, out_name)
            file_paths.append(out_name)
    return file_paths


# def multiple_fig_to_pdf(lst, file_out):
#     """
#     Combine multiple matplotlib figures into a single PDF file.
#
#     Args:
#         lst (list): List of matplotlib figure objects
#         file_out (str): Output filename (without .pdf extension)
#
#     Returns:
#         str: 'Done' upon successful completion
#     """
#
#     with PdfPages(f'{file_out}.pdf') as pdf_pages:
#         for i, fig in enumerate(lst):
#             fig = plt.figure(i)
#             pdf_pages.savefig(fig)
#     return 'Done'


def merge_pdfs(lst_w_pdfs, outname):
    """
    Merge multiple PDF files into a single PDF and delete source files.

    Args:
        lst_w_pdfs (list): List of PDF file paths to merge
        outname (str): Output filename for merged PDF

    Returns:
        str: 'Done' upon successful completion

    Raises:
        Exception: If an error occurs during PDF reading or writing

    Side Effects:
        Deletes source PDF files after a successful merge
    """

    print('Merging PDFs...',
           sep=' ', end='\n', file=sys.stdout, flush=True)
    writer = PdfWriter()
    for path in lst_w_pdfs:
        print(f'Processing PDF file {path}...',
                sep=' ', end='\n', file=sys.stdout, flush=True)
        try:
            reader = PdfReader(path)
            for page in reader.pages:
                writer.add_page(page)
        except Exception as e:
            raise Exception(f'Error processing PDF file {path}: {e}')

    try:
        with open(outname, 'wb') as output_file:
            writer.write(output_file)
        print(f'PDFs merged successfully into {outname}.',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
    except Exception as e:
        raise Exception(f'Error writing merged PDF: {e}')

    # delete source files
    print('Deleting source PDF files...',
           sep=' ', end='\n', file=sys.stdout, flush=True)
    for abspath in lst_w_pdfs:
        fpath = pathlib.Path(abspath)
        fpath.unlink()
    return 'Done'


def merge_images(images_lst, outname):
    """
    Merge multiple images horizontally into a single JPG and delete source files.

    Args:
        images_lst (list): List of image file paths
        outname (str): Output filename (without .jpg extension)

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Deletes source image files after merge
    """

    images = [Image.open(x) for x in images_lst]
    widths, heights = zip(*(i.size for i in images))
    total_width = sum(widths)
    max_height = max(heights)
    new_image = Image.new('RGB', (total_width, max_height))
    x_offset = 0
    for im in images:
        new_image.paste(im, (x_offset, 0))
        x_offset += im.size[0]
    new_image.save(f'{outname}.jpg')
    for abspath in images_lst:
        fpath = pathlib.Path(abspath)
        fpath.unlink()
    return 'Done'


def pdf_size(width, height):
    """
    Calculate plot dimensions as fractions of a letter-size page.

    Args:
        width (float): Fraction of page width (0-1)
        height (float): Fraction of page height (0-1)

    Returns:
        tuple: (width_inches, height_inches) for plot dimensions
    """

    # Calculate plot dimensions for 1/4 of a letter size page (adjust as needed)
    pdf_width_inches = 8.5
    pdf_height_inches = 11
    plot_width_inches = pdf_width_inches * width
    plot_height_inches = pdf_height_inches * height
    return plot_width_inches, plot_height_inches


def legend_box_location():
    """
    Configure and position legend box outside plot area.

    Positions legend in the upper left with bbox anchor and adjusts layout
    to prevent overlap with plot content.

    Result:
        Modifies current matplotlib axes with legend and tight layout
    """

    legend = plt.legend(loc='upper left',
               fontsize=4, bbox_to_anchor=(1.02, 1),
               borderaxespad=0.0)
    plt.gca().add_artist(legend)
    legend.get_frame().set_linewidth(1)
    legend.get_frame().set_edgecolor('black')
    # Adjust layout to prevent overlap
    plt.tight_layout(rect=(0, 0, 0.75, 1))  # [left, bottom, right, top]

#   ---
def create_dir(dirname, outname):
    """
    Create output directory with formatted name if it doesn't exist.

    Args:
        dirname (str): Base directory name
        outname (str): Suffix for directory name

    Returns:
        str: Absolute path to created/existing directory
        Creates directory '{dirname}_{outname}' in current working directory
    """

    cwd = os.getcwd()
    dir = os.path.join(cwd, f'{dirname}_{outname}')
    if not os.path.isdir(dir):
        os.makedirs(dir)
    else:
        print('Directory exists')
    return dir


def check_names(names, column):
    """
    Exit unless every name is a plain file name: names read from an input
    table become file and folder names, so a path in the table would write
    outside the output directory.

    Args:
        names (iterable): Values of the column
        column (str): Column name used in the error message
    """

    bad = sorted({str(n) for n in names
                  if not re.fullmatch(r'[A-Za-z0-9._-]+', str(n))
                  or str(n) in ('.', '..')})
    if bad:
        print(f'Invalid {column} names {bad}: a name must be a plain file '
              f'name made of letters, digits, ".", "_" and "-", and not '
              f'"." or "..".\nExiting program...',
              sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)


# def garbage_collector(list_of_dfs_to_keep):
#     """
#     Delete DataFrame objects from memory except specified ones.
#
#     Args:
#         list_of_dfs_to_keep (list): Names of DataFrames to preserve
#
#     Returns:
#         list: List of preserved DataFrame names
#
#     Side Effects:
#         Deletes DataFrame objects and runs garbage collection
#     """
#
#     alldfs = [var for var in dir() if
#               isinstance(eval(var), pd.core.frame.DataFrame)]
#     for mem_df in alldfs:
#         if mem_df not in list_of_dfs_to_keep:
#             del mem_df
#     gc.collect()
#     return list_of_dfs_to_keep

#

# def df_integration(df1, df2, dataset):
#     """
#     Integrate two DataFrames and calculate PSM statistics by protein group.
#
#     Args:
#         df1 (DataFrame): Primary data frame
#         df2 (DataFrame): Secondary data frame to merge
#         dataset (str): Dataset name for output file
#
#     Returns:
#         DataFrame: Integrated data frame with PSM statistics
#
#     Side Effects:
#         Writes 'Final_df_{dataset}.tsv' to current directory
#     """
#
#     #   ---   integrating charms into main df  ---   #
#     df_in1 = pd.merge(df1, df2, on='Accession', how='left')
#     #   ---   calculating quantiles and psms sums by prot group ---   #
#     ndf = psms_sums_by_protgroup(df_in1)
#     for i in ['level_0', 'level0', 'index']:
#         if i in ndf.columns.to_list():
#             del ndf[i]
#     print(f'Your final file containing TMT and accessory data integrated is:\n'
#           f'Final_df_{dataset}.tsv',
#             sep=' ', end='\n', file=sys.stdout, flush=True)
#     fpath = os.path.join(os.getcwd(), f'Final_df_{dataset}.tsv')
#     ndf.to_csv(fpath, sep='\t', index=False)
#     return ndf

def psms_sums_by_protgroup(sdf):
    """
    Calculate PSM sums, quantiles, and bins by protein group.

    Args:
        sdf (DataFrame): Data frame with PSM columns

    Returns:
        DataFrame: Input df with added columns:
            - Sum.PSMs.per.Protein.Group
            - quantiles (0, 0.25, 0.5, 0.75, 1)
            - PSMs_by_prot_group (6 bins)
    """

    df = sdf.copy(deep=True)
    mycols = df.filter(regex='PSMs.per.Protein.Group').columns.to_list()
    df['Sum.PSMs.per.Protein.Group'] = df.loc[:, mycols].sum(axis=1)
    df['quantiles'] = pd.qcut(df['Sum.PSMs.per.Protein.Group'
                              ].rank(method='first'),
                              q=[0, .25, .5, .75, 0.99, 1],
                              labels=[0, 0.25, 0.50, 0.75, 1],
                              duplicates='drop')
    df['PSMs_by_prot_group'] = pd.cut(df['Sum.PSMs.per.Protein.Group'],
                                      bins=6)
    return df


# def progressive_df(df1, df2, outname, how, verbosity=False,
#                    anot=pd.DataFrame()):
#     """
#     Merge two DataFrames progressively with optional annotation integration.
#
#     Args:
#         df1 (DataFrame): First data frame
#         df2 (DataFrame): Second data frame
#         outname (str): Output file name
#         how (str): Merge type ('left', 'right', 'inner', 'outer')
#         verbosity (bool): Write an output file if True
#         anot (DataFrame): Optional annotation dataframe to merge
#
#     Returns:
#         DataFrame: Merged dataframe sorted by TMT channels
#
#     Side Effects:
#         Writes '{outname}.tsv' if verbosity=True
#     """
#
#     fpath = os.path.join(os.getcwd(), f'{outname}.tsv')
#     merged = pd.merge(df1, df2, left_index=True, right_index=True, how=how)
#     merged_sorted = tmt_sorted_df(merged, tmt_chans)
#     if not anot.empty:
#         anot.set_index('Accession', inplace=True)
#         new_merged = pd.merge(merged_sorted, anot, left_index=True,
#                               right_index=True, how=how)
#         if verbosity:
#             new_merged.to_csv(fpath, sep='\t', index=True)
#     else:
#         if verbosity:
#             merged_sorted.to_csv(fpath, sep='\t', index=True)
#     return merged

#  --- Start: matrices correction workflows ---

def experiment_assignment(df, exp_pref, col):
    """
    Assign experiment names to rows based on column content matching.

    Args:
        df (DataFrame): Input data frame
        exp_pref (list or dict): Experiment name mapping or [value, name] pair
        col (str): Column name for inferring experiments

    Returns:
        DataFrame: Data frame with added 'Experiment' column

    Raises:
        SystemExit: If a column is not declared or row counts don't match
    """

    if col is None:
        print('No column for inferring experiment names has been declared',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    groups = []
    rawnames = []
    if isinstance(exp_pref, list) and len(exp_pref) == 2:
        ename, vname = exp_pref[0], exp_pref[1]
        exp_pref = {vname: ename}
    for k in exp_pref.keys():
        raw = list(set(df[col].to_list()))
        rawnames.extend(raw)
        tmp_sdf = df[df[col].str.contains(k)].copy(deep=True)
        if tmp_sdf.empty:
            print(f'Declared {k} for raw file seems incorrect.',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
        tmp_sdf['Experiment'] = exp_pref[k]
        groups.append(tmp_sdf)
    new_df = pd.concat(groups)
    if df.shape[0] != new_df.shape[0]:
        print('Available raw file names', '\n'.join(set(rawnames)),
               sep=' ', end='\n', file=sys.stdout, flush=True)
        print(f'{df.shape[0]}, {new_df.shape[0]}',
                sep=' ', end='\n', file=sys.stdout, flush=True)
        print('There are missing values. Some experiments might not have been'
              'declared correctly.',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    return new_df


def renaming_columns(df, rename_cols, outname):
    """
    Rename TMT columns by experiment with validation and empty column removal.

    Args:
        df (DataFrame): Data frame with TMT columns and 'Experiment' column
        rename_cols (dict): Nested dict {experiment: {old_col: new_col}}
        outname (str): Output file prefix

    Returns:
        DataFrame: Data frame with renamed TMT columns
        Writes '{outname}_formatted_PSMs.matrix_w_re-declared_channels.tsv'

    Raises:
        SystemExit: If the target columns are not empty or naming conflicts exist
    """

    print('rename columns has been requested as follows:\n', rename_cols,
           sep=' ', end='\n', file=sys.stdout, flush=True)
    tmt_cols = [col for col in df.columns.to_list() if
                col.startswith('TMT')]
    #  --- slicing by requested experiments ---  #
    exps = list(rename_cols.keys())
    #   ---
    sdfs = []
    for exp, sdf in df.groupby('Experiment', as_index=False):
        if exp not in exps:
            nsdf = sdf[~sdf['Experiment'].isin(exps)].copy(deep=True)
            # force to drop if entire column has '' == bug in PD3.1
            for col in tmt_cols:
                nsdf[col] = nsdf[col].replace('', np.nan)
            nsdf.dropna(axis=1, how='all', inplace=True)
        else:
            nsdf = sdf[sdf['Experiment'].isin(exps)].copy(deep=True)
            # patch for bug created by PD3.1
            target_cols = [rename_cols[exp][k] for k in rename_cols[exp].keys()]
            for target in target_cols:
                empty_list = [e for e in nsdf[target].to_list() if e == '']
                if len(empty_list) == nsdf.shape[0]:
                    print(f'Dropping empty column {target} from '
                          f'experiment {exp}',
                          sep=' ', end='\n', file=sys.stdout, flush=True)
                    del nsdf[target]
                else:
                    print('At least one column to rename is not empty and '
                          'will appear redundant with the provided renames\n'
                          'Exiting program',
                          sep=' ', end='\n', file=sys.stdout, flush=True)
                    sys.exit(-1)
            # ---
            nsdf.dropna(axis=1, how='all', inplace=True)
            custom_cols = rename_cols[exp]
            nsdf.rename(columns=custom_cols, inplace=True)
        sdfs.append(nsdf)

    cats = pd.concat(sdfs)
    cols = [col for col in df.columns.to_list()
            if col in cats.columns.to_list()]
    cats = cats.reindex(cols, axis=1)
    cats.dropna(axis=1, how='all', inplace=True)

    cats.to_csv(f'{outname}_formatted_PSMs.matrix_w_re-declared_'
                f'channels.tsv', sep='\t', index=False)#, na_rep='NA')
    return cats


def modifications_checkup(df):
    """
    Check if TMT modifications are present in the 'Modifications' column.

    Args:
        df (DataFrame): Data frame with 'Modifications' column

    Returns:
        bool: True if TMT modifications are found, False otherwise
    """

    terms = ['N-Term(TMTpro)', 'TMT']
    x= df['Modifications'].str.contains('|'.join(terms))
    modif = [i for i in set(x.tolist()) if i is True][0]
    return modif

def compare_merge(df1, df2):
    """
    Merge DataFrames handling accession naming differences.

    Args:
        df1 (DataFrame): First dataframe with 'tmp' and 'Accession' columns
        df2 (DataFrame): Second dataframe with an 'Accession_orig' column

    Returns:
        DataFrame: Merged dataframe with the unified Accession column
    """

    merged = pd.merge(df1.loc[:, ['tmp', 'Accession']],
                      df2, left_on='tmp', right_on='Accession_orig',
                      how='outer')
    merged['Accession'] = merged.loc[
        merged['Accession'] == np.nan, 'Accession'] = merged[
        'Accession'].fillna(merged['Accession_orig'])
    merged.drop(['tmp', 'Accession_orig'], axis=1, inplace=True)
    return merged

def marker_intersect(df1, df2, ftype):
    """
    Find the intersection of known marker accessions between two DataFrames.

    Args:
        df1 (DataFrame): Primary data frame with 'Accession' column
        df2 (DataFrame): Markers dataframe with 'marker' and 'Accession' columns
        ftype (str): File type description for error messages

    Returns:
        tuple: (missing_accessions_list, intersection_set)

    Raises:
        SystemExit: If markers are missing from the proteomics file
    """

    df1_accs = list(set(df1['Accession'].to_list()))
    known_markers = df2[df2['marker'] != "unknown"].copy()
    df2_accs = known_markers['Accession'].to_list()
    intersection = set(df1_accs).intersection(df2_accs)
    if len(intersection) != len(known_markers['Accession'].to_list()):
        missing_acc = []
        for acc in df2_accs:
            if acc not in df1_accs:
                missing_acc.append(acc)
        print(f'The following {ftype}s are not present in proteomics file:'
              f'{missing_acc}\n. Exiting program ...')
        sys.exit(-1)
    else:
        missing_acc = []
    return missing_acc, intersection


def accesion_checkup(df1, df2, ftype='marker'):
    """
    Validate and harmonize accession formats between two DataFrames.

    Handles both simple accessions and 'accession@psm' format. Merges
    DataFrames adjusting for format differences. With 'accession@psm' keys
    and ftype 'marker', a marker row keyed 'accession@psm' matches the
    identical key; any other marker row matches every key of its accession,
    and a key matched both ways takes the 'accession@psm' row. The number of
    marker accessions absent from df1 is printed.

    Args:
        df1 (DataFrame): Primary data frame with 'Accession' column
        df2 (DataFrame): Secondary data frame with 'Accession' column
        ftype (str): File type ('marker', 'accessory file', etc.)

    Returns:
        DataFrame or None: Merged/adjusted df2 or None if validation fails
        Writes a debug file if the accession intersection fails
    Raises:
        SystemExit: If no intersection is found between accessions

    """

    # check accession format
    df1_accs = [i for i in df1['Accession'].to_list() if '@' in i ]

    if not df1_accs: # format is not accession@psm
        if ftype == 'marker':
            missing_acc, intersection = marker_intersect(df1, df2, ftype)
        else:
            df1_accs = list(set(df1['Accession'].to_list()))
            df2_accs = df2['Accession'].to_list()
            intersection = set(df1_accs).intersection(df2_accs)
            missing_acc = [v for v in df1_accs if v not in df2_accs]

        if intersection:
            if missing_acc and ftype != 'accessory file':
                print('There following accessions are missing from '
                      f'{ftype}:\n', '\n'.join(missing_acc),
                      sep=' ', end='\n', file=sys.stdout, flush=True)
            return df2
    else:
        # accessions are accession@psm
        if ftype == 'marker':
            # a marker row keyed 'protein@sequence' matches that peptide key
            # exactly; any other row gives its marker to every peptide of the
            # protein (the key part before the last '@'). The exact row wins.
            pairs = pd.DataFrame({'Accession': df1['Accession'].to_numpy()})
            pairs['tmp'] = pairs['Accession'].str.rsplit('@', n=1).str[0]
            exact_row = df2['Accession'].astype(str).str.contains('@', regex=False)
            exact, by_protein = df2[exact_row], df2[~exact_row]
            matched = pd.merge(pairs, by_protein.rename(columns={'Accession': 'tmp'}),
                               on='tmp').drop(columns='tmp')
            matched = matched[~matched['Accession'].isin(exact['Accession'])]
            markers = pd.concat([exact, matched], ignore_index=True)
            absent = ((set(exact['Accession']) - set(pairs['Accession'])) |
                      (set(by_protein['Accession']) - set(pairs['tmp'])))
            print(f'{len(absent)} of {df2["Accession"].nunique()} marker '
                  f'accessions are absent from the data')
            return markers
        df1['tmp'] = df1['Accession'].apply(lambda x: x[0: x.rfind('@')])
        df1_accs = list(set(df1['tmp'].to_list()))
        df2_accs = df2['Accession'].to_list()
        intersection = set(df1_accs).intersection(df2_accs)
        df2.rename(columns={'Accession': 'Accession_orig'}, inplace=True)
        # merge dfs using new names and preserving original source name when nan
        if intersection:
            if len(intersection) != len(df2_accs):
                print(f'There are accessions missing in the {ftype} file',
                        sep=' ', end='\n', file=sys.stdout, flush=True)
            merged = compare_merge(df1.loc[:, ['tmp', 'Accession']], df2)
            return merged
        else:  # accessions between df1 and df2 does not intersect
            print('There is no intersection between the two compared dfs')
            print('saving compared dfs for debugging.\nExiting program...',
                   sep=' ', end='\n', file=sys.stdout, flush=True)
            df1.loc[:, ['tmp', 'Accession']].to_csv(f'df1.partial.debug.tsv',
                                                    sep='\t', index=False)
            df2.to_csv(f'df2.full.{ftype}.debug.tsv', sep='\t', index=False)
            sys.exit(-1)


def psm_matrix_prep(filein, outname, exp_pref, rename_cols, args,
                    usecol, verbose):
    """
    Prepare and format PSM matrix from raw proteomics data.

    Standardizes column names, assigns experiments, validates TMT modifications,
    replaces zeros with NA, and optionally renames channels.

    Args:
        filein (str): Input PSM file path
        outname (str): Output file prefix
        exp_pref (dict or list): Experiment name mapping
        rename_cols (dict or None): Channel renaming specification
        args (dict): Command-line arguments to log
        usecol (str): Column for experiment inference
        verbose (bool): Enable verbose output

    Returns:
        DataFrame: Formatted PSM matrix
        Writes formatted PSM file and command line parameters

    Raises:
        SystemExit: If the file is unreadable, no TMT modifications, or column issues

    """

    # dtype for each column is automatically recognized
    try:
        df = pd.read_csv(filein, sep='\t', header=0, engine='python',
                         na_values=['NA', ''])
        print(df.columns.to_list())
    except:
        print('file cannot be read as dataframe (it is likely the '
              'wrong file type). Exiting program',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    # patch to eliminate blank spaces in quantitative data (bug in PD3.1)
    tmt_cols_prep = df.filter(regex=r'^Abundance ').columns.to_list()
    for col in tmt_cols_prep:
        df[col] = df[col].replace(' ', '')

    #  write command
    _ = command_line_out('psms', **args)

    all_columns = df.columns.to_list()
    if 'PSMs Peptide ID' in all_columns:
        del df['PSMs Peptide ID']
    if 'PSMs.Peptide.ID' not in all_columns:
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'PSMs.Peptide.ID'}, inplace=True)
    df['PSMs.Peptide.ID'] = df['PSMs.Peptide.ID'].astype('object')
    df.columns = df.columns.str.replace('[ |-]', '.', regex=True)
    df.columns = df.columns.str.replace('Abundance.', 'TMT', regex=False)
    #   --- if 0 in TMT replace for np.NA ---   #
    scol = [col for col in df.columns.to_list() if col.startswith('TMT')]
    df[scol] = df.loc[:, scol].replace(0, np.nan)
    ndf = experiment_assignment(df, exp_pref, usecol)
    if rename_cols is not None:
        _ = channel_exist(df, rename_cols)

    # checking if TMT labels are present in modifications col
    if modifications_checkup(df) is False:
        print('No TMT modifications are present in input table. '
              'Exiting program',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)

    #  --- optional: grouping by experiments for channel renaming
    if isinstance(rename_cols, dict):
        gdfs = renaming_columns(ndf, rename_cols, outname)
        return gdfs
    else:
        ndf.to_csv(f'{outname}_unformatted_PSMs.matrix.tsv',
                   sep='\t', index=False)
        return ndf


def phenodata_prep(filein, outname, args, verbosity):
    """
    Prepare and standardize the phenotype/metadata file.

    Args:
        filein (str): Input phenotype data file path
        outname (str): Output file prefix
        args (dict): Command-line arguments
        verbosity (bool): Enable verbose output

    Returns:
        DataFrame: Formatted phenotype dataframe
        Writes '{outname}_formatted_phenodata.tsv' and command parameters

    Raises:
        SystemExit: If required columns are missing

    """

    df = pd.read_csv(filein, sep=r'\t|\,', header=0, engine='python',
                     na_values=['NA', ''])
    df.columns = df.columns.str.replace('[ |.]', '.', regex=True)
    cols = df.columns.to_list()
    try:
        s = df[['Tag.name', 'Sample.name']]
        equiv = {'Experiment.name': 'Experiment', 'Tag': 'Tag.id',
                 'Sample.name': 'Tag', 'Tag.name': 'Original.Tag'}
        new_names = {col: equiv[col] for col in cols if col in equiv.keys()}
        df.rename(columns=new_names, inplace=True)
        df.to_csv(f'{outname}_formatted_phenodata.tsv', sep='\t',
                  index=False)# na_rep='NA')
    except:
        expected_cols = ['Experiment', 'File.ID', 'Tag',
                         'Peptide.amount']
        intersection = [col for col in df.columns.to_list()
                        if col in expected_cols]
        if len(intersection) == len(expected_cols):
            df.to_csv(f'{outname}_formatted_phenodata.tsv',
                      sep='\t', index=False)  # na_rep='NA')
        else:
            print(f'Minimum expected column names are: {expected_cols}.\n'
                  f'Exiting program',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    #  write command
    _ = command_line_out('pheno_data', **args)
    return df


def proteins_prep(filein, file_out, search_engine, args, verbosity):
    """
    Extract and format relevant protein-level information.

    Args:
        filein (str): Input protein data file path
        file_out (str): Output file prefix
        search_engine (str): Search engine name for column selection
        args (dict): Command-line arguments
        verbosity (bool): Enable verbose output

    Returns:
        DataFrame: Formatted protein dataframe with selected columns
        Writes '{file_out}_formatted_protein_data.tsv' and command parameters

    """

    df = pd.read_csv(filein, sep='\t', header=0, dtype='object', na_values=['<NA>', ''])
    df.columns = df.columns.str.replace('[ |-]', '.', regex=True)
    df = df.convert_dtypes()
    df.rename(columns={'Number.of.Peptides': 'Number.of.Peptides.total'},
              inplace=True)
    keep = ['Master', 'Protein.Group.IDs', 'Accession', 'Sequence',
            'Contaminant', 'Marked.as', 'Coverage.in.Percent',
            'Number.of.Peptides.total', 'Number.of.PSMs',
            'Number.of.Protein.Unique.Peptides',
            'Number.of.Unique.Peptides',
            'Number.of.AAs', 'MW.in.kDa', 'calc.pI',
            f'Coverage.in.Percent.by.Search.Engine.{search_engine}',
            f'Number.of.PSMs.by.Search.Engine.{search_engine}',
            f'Number.of.Peptides.by.Search.Engine.{search_engine}']

    optional = ['Protein.FDR.Confidence.Combined', 'Exp.q.value.Combined',
                'Biological.Process', 'Cellular.Component', 'Sum.PEP.Score',
                'Molecular.Function', 'Pfam.IDs', 'GO.Accessions',
                'Entrez.Gene.ID', 'Modifications',
                'Number.of.Decoy.Protein.Combined']
    for col in optional:
        if col in df.columns.to_list():
            keep.append(col)

    prot_df = df.loc[:, keep]
    prot_df.to_csv(f'{file_out}_formatted_protein_data.tsv', sep='\t',
                   index=False)#, na_rep='NA')
    #  write command
    _ = command_line_out('protein_data', **args)
    return prot_df


#  ---  nan values ---   #
def nan(df, cols):
    """
    Calculate missing value statistics per protein group and peptide.

    Args:
        df (DataFrame): Data frame with TMT columns and grouping columns
        cols (list): TMT column names to analyze

    Returns:
        DataFrame: Input df with added missing value statistics columns
    """

    na = 'Number.of.Missing.Values'
    s1 = '.per.Protein.Group'
    s2 = '.per.Peptide'
    if 'Sum.TMT.Abundance' not in df.columns:
        df['Sum.TMT.Abundance'] = df.loc[:, cols].sum(axis=1)
    df[f'{na}'] = df.loc[:, cols].apply(lambda x: x.isna()).sum(axis=1)
    gdf = df.groupby(['Experiment', 'Master.Protein.Accessions'])
    # get min and max NA values per group and populate each entry with them
    df[f'Min.NA{s1}'] = gdf[f'{na}'].transform('min')
    df[f'Max.NA{s1}'] = gdf[f'{na}'].transform('max')
    df[f'Number.of.PSMs{s1}'] = gdf['PSMs.Peptide.ID'].transform('count')
    df[f'Number.of.PSMs.with.MVs{s1}'] = gdf[f'{na}'].transform('sum')
    df['Number.of.Peptides'] = gdf['Sequence'].transform('nunique')
    gdf2 = df.groupby(['Experiment', 'Sequence'])
    df[f'Min.NA{s2}'] = gdf2[f'{na}'].transform('min')
    df[f'Max.NA{s2}'] = gdf2[f'{na}'].transform('max')
    df[f'Number.of.PSMs{s2}.Sequence'] = gdf2['PSMs.Peptide.ID'].transform(
        'count')
    df[f'Number.of.PSMs.with.MVs{s2}.Sequence'] = gdf2[f'{na}'].transform('sum')
    return df

#  ***   End: matrices correction workflows ---

#  ---  Start:  detect existing channels  ---  #


def channel_exist(df, declared_experiments):
    """
    Validate that declared TMT channels exist in dataframe.

    Args:
        df (DataFrame): Data frame with TMT columns
        declared_experiments (dict or None): {experiment: {channels}} mapping

    Returns:
        bool or dict: True if valid, input dict if None

    Raises:
        SystemExit: If declared channels are not found in dataframe
    """

    print('the following experiments will have at least one channel renamed:\n',
          '\n'.join(declared_experiments),
          sep=' ', end='\n', file=sys.stdout, flush=True)
    if declared_experiments is not None:
        avail_tmt = list(df.filter(regex=r'^TMT.*\d+').columns)
        decl_tmt = set([k for exp in declared_experiments.keys()
                        for k in declared_experiments[exp]])
        unavail_tmt = [tmt for tmt in decl_tmt if tmt not in avail_tmt]
        if unavail_tmt:
            c = ','.join(unavail_tmt)
            print(f'Error: requested {c} channel(s) not available in psm file.',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            sys.exit(-1)
        else:
            return True
    else:
        return declared_experiments


# --- merging tool  ---   #

def marker_id(df1, df2):
    """
    Harmonize marker column names between two DataFrames.

    Args:
        df1 (DataFrame): First dataframe
        df2 (DataFrame): Second dataframe

    Returns:
        tuple: (df1, df2) with harmonized marker columns
    """

    df1_marker = list(set(df1['marker'].to_list()))
    marker = df2.filter(regex=re.compile('marker',
                                         re.IGNORECASE)).columns.to_list()
    if marker:
        if len(df1_marker) == 1 and df1_marker[0] == 1 and len(marker) == 1:
            del df1['marker']
            df2.rename(columns={marker[0]: 'marker'}, inplace=True)
        return df1, df2
    else:
        return df1, df2


def files_to_merge(filein):
    """
    Load and validate the merging file containing an `Accession` column.

    Args:
        filein (str or None): File path to load

    Returns:
        DataFrame: Loaded dataframe or empty DataFrame if None

    Raises:
        SystemExit: If the file lacks an 'Accession' column
    """

    if filein is not None:
        df = pd.read_csv(filein, sep='\t', header=0, dtype=object)
    else:
        df = pd.DataFrame()
    if not df.empty and 'Accession' not in df.columns.to_list():
        print(f'file {filein} does not contain the [ Accession ] column',
                sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    return df


def info_merger(odf1, idf2):
    """
    Merge two DataFrames on `Accession`, handling marker columns.

    Args:
        odf1 (DataFrame): First dataframe
        idf2 (DataFrame): Second dataframe

    Returns:
        DataFrame: Left-merged dataframe
    """

    if not odf1.empty and not idf2.empty:
        df1, df2 = marker_id(odf1, idf2)
        duplicated_columns(df1.columns.to_list(), df2.columns.to_list())
        mdf1 = pd.merge(df1, df2, on='Accession', how='left')
    else:
        mdf1 = odf1
    return mdf1


def eliminate_undesirable_cols(df):
    """
    Remove redundant index and duplicate calc.pI columns.

    Args:
        df (DataFrame): Input dataframe

    Returns:
        DataFrame: Cleaned dataframe without redundant columns
    """

    base_drop = ['level_0', 'level0', 'index']
    pi = df.filter(regex=re.compile('calc.pI',
                                    re.IGNORECASE)).columns.to_list()
    if 'calc.pI_x' in pi and 'calc.pI' not in df.columns.to_list():
        df.rename(columns={'calc.pI_x': 'calc.pI'}, inplace=True)
        pi.remove('calc.pI_x')
    # dropping cols
    to_drop = base_drop + pi
    for col in to_drop:
        try:
            del df[col]
        except:
            pass
    return df


def df_merger(main_input, mf1, af2, outname, verbosity):
    """
    Merges the main data with marker or accessory files.

    Args:
        main_input (str): Path to the main data file
        mf1 (str): Path to markers file ('' if none)
        af2 (str): Path to the additional features file
        outname (str): Output file prefix
        verbosity (bool): Enable verbose output

    Returns:
        DataFrame: Merged dataframe with all information

    Side Effects:
        Writes the merged TSV file to the current directory
    """

    main_df = pd.read_csv(main_input, sep='\t', header=0, dtype=object)
    if mf1 != '':
        markers_df = files_to_merge(mf1)
        extra_df = files_to_merge(af2)
        markers_merged = info_merger(main_df, markers_df)
        merged_df = info_merger(markers_merged, extra_df)
        final_df = eliminate_undesirable_cols(merged_df)
        final_df.rename(columns={'Panther family': 'Annotation'}, inplace=True)
        final_df['marker'] = final_df['marker'].fillna('unknown')
    else:
        extra_df = files_to_merge(af2)
        extra_df.fillna('unknown', inplace=True)
        if 'markers' in extra_df.columns.to_list():
            del extra_df['markers']
        extra_df_subset = extra_df.loc[:, ['Accession', 'tagm.map.allocation',
                                           'tagm.map.probability',
                                           'tagm.map.outlier',
                                           'tagm.map.allocation.cutoff_0.90']]
        final_df = write_mydf([main_df, extra_df_subset],
                            'tagm_added',
                     False, '0.90', '')

    # preparing output file
    dataset = list(set(final_df['Dataset'].to_list()))[0]
    check_names([dataset], 'Dataset')
    if dataset not in os.path.splitext(outname)[0]:
        fname = f'{dataset}_{os.path.splitext(outname)[0]}'
    else:
        fname = f'{os.path.splitext(outname)[0]}'
    absname = os.path.join(os.getcwd(), fname)
    if mf1 != '':
        final_df.to_csv(f'{absname}.merged.tsv', sep='\t', index=False)
    else:
        final_df.to_csv(f'{absname}.tagm_added.tsv', sep='\t', index=False)
    return final_df


def duplicated_columns(lst1, lst2):
    """
    Check for duplicated columns between two lists, excluding 'Accession'.

    Args:
        lst1 (list): First column list
        lst2 (list): Second column list

    Returns:
        list or None: Non-Accession columns from lst2, or None

    Raises:
        SystemExit: If duplicates are found or Accession is missing from lst2
    """

    shared = list(set(lst1).intersection(set(lst2)))
    if shared:
        if 'Accession' in shared:
            shared.remove('Accession')
            if shared:
                dups = ','.join(shared)
                print(f'Duplicated columns in additional dataframe:\n {dups}',
                        sep=' ', end='\n', file=sys.stdout, flush=True)
                sys.exit(-1)
            else:
                cols = lst2.remove('Accession')
                return cols
        else:
            print('Error: Additional dataframe lacks the `Accession` column')
            return None
    else:
        if lst2:

            print('Accession column is not in additional dataframe',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            sys.exit(-1)
        else:
            return None


def basic_fig_parameters(df, x, y, size, color):
    """
    Create a basic plotly scatter plot with context-aware hover data.

    Args:
        df (DataFrame): Data for plotting
        x (str): X-axis column name
        y (str): Y-axis column name
        size (str): Size column name
        color (str): Color column name

    Returns:
        plotly.graph_objects.Figure: Configured scatter plot
    """

    cols = df.columns.to_list()
    colin = ['marker', 'Annotation']
    ev = len(set(colin).intersection(set(cols)))
    if ev == 2:
        fig = px.scatter(df, x=x, y=y, size=size, color=color, size_max=10,
                         hover_name='Accession',
                         hover_data=['Accession', 'marker', 'Annotation'],
                         custom_data='Annotation')
    elif ev != 2 and 'most.common.pred.SVM.KNN.RF' in cols:
        fig = px.scatter(df, x=x, y=y, size=size, color=color, size_max=10,
                         hover_name='Accession',
                         hover_data=['Accession',
                                     'most.common.pred.SVM.KNN.RF'],
                         custom_data='most.common.pred.SVM.KNN.RF')
    else:
        print('Not enough information provided. '
              'A basic figure will be rendered',
              sep=' ', end='\n', file=sys.stdout, flush=True)
        fig = px.scatter(df, x=x, y=y, size=size, color=color, size_max=10,
                         hover_name='Accession',
                         hover_data=['Accession'],
                         custom_data='Accession')
    return fig


def figure_rendering(filein, x, y, size, color, dim, z='', verbosity=False):
    """
    Generate interactive 2D or 3D scatter plots with plotly.

    Args:
        filein (str): Input TSV file path
        x (str): X-axis column
        y (str): Y-axis column
        size (str): Point size column
        color (str): Point color column
        dim (str): Dimension ('2D' or '3D')
        z (str): Z-axis column (required for 3D)
        verbosity (bool): Enable verbose output

    Returns:
        str: 'Done' upon completion
        Writes HTML plot file(s); launches Dash app for 2D plots
    """

    df = pd.read_csv(filein, sep='\t', header=0, engine='python',
                     encoding='utf-8')
    dim = dim.upper()
    if dim == '3D':
        fig = px.scatter_3d(df, x=x, y=y, z=z, size=size, color=color,
                            size_max=20, hover_name='Accession',
                            hover_data=['Accession', 'marker'])
        bname = os.path.splitext(filein)[0]
        abspath = os.path.join(os.getcwd(), bname)
        fig.write_html(f'{abspath}_{dim}D_plot_{size}_.html',
                       auto_open=True)

    else:
        fig = basic_fig_parameters(df, x, y, size, color)
        bname = os.path.splitext(filein)[0]
        abspath = os.path.join(os.getcwd(), bname)
        fig.write_html(f'{abspath}_{dim}D_plot_{size}_.html',
                       auto_open=False)
        # interactive figure:
        _ = get_my_figure(df, x=x, y=y, size=size, color=color)
    return 'Done'


def args_needed(args):
    """
    Validate required arguments for figure rendering.

    Args:
        args (dict): Arguments dictionary with axis and dimension keys

    Returns:
        None if validation passes

    Raises:
        SystemExit: If required arguments are missing or incomplete
    """

    if args['figure_dimension'] is None:
        print('dimension was not declared, declare 2D or 3D',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)
    if args['figure_dimension'].lower() == '3d' and args['x_axis'] is not None \
            and args['y_axis'] is not None and args['z_axis'] is not None:
        return
    elif (args['figure_dimension'].lower() == '2d'
          and args['x_axis'] is not None and args['y_axis'] is not None):
        return
    else:
        print('Figure dimension or axis arguments are incomplete',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)


def get_my_figure(df, x, y, size, color):
    """
    Launch the interactive Dash web application for data exploration.

    Creates an interactive scatter plot with hover, click, selection, and zoom
    capabilities displayed in separate panels.

    Args:
        df (DataFrame): Data for plotting
        x (str): X-axis column
        y (str): Y-axis column
        size (str): Point size column
        color (str): Point color column

    Returns:
        plotly.graph_objects.Figure: The figure object
        Launches Dash web server in debug mode

    Note:
        Adapted from https://dash.plotly.com/interactive-graphing
    """

    external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

    app = Dash(__name__, external_stylesheets=external_stylesheets)

    styles = {
        'pre': {
            'border': 'thin lightgrey solid',
            'overflowX': 'scroll'
        }
    }

    fig = basic_fig_parameters(df, x, y, size, color)
    fig.update_layout(clickmode='event+select')

    fig.update_traces(marker_size=10)

    app.layout = html.Div([
        dcc.Graph(
            id='basic-interactions',
            figure=fig
        ),

        html.Div(className='row', children=[
            html.Div([
                dcc.Markdown("""
                    **Hover Data**
                        Mouse over values in the graph.
                """),
                html.Pre(id='hover-data', style=styles['pre'])
            ], className='three columns'),

            html.Div([
                dcc.Markdown("""
                    **Click Data**
                    Click on points in the graph.
                """),
                html.Pre(id='click-data', style=styles['pre']),
            ], className='three columns'),

            html.Div([
                dcc.Markdown("""
                    **Selection Data**
                    Choose the lasso or rectangle tool in the graph's menu
                    bar and then select points in the graph.
                    Note that if `layout.clickmode = 'event+select'`, 
                    selection data also
                    accumulates (or un-accumulates) selected data if you hold 
                    down the shift
                    button while clicking.
                """),
                html.Pre(id='selected-data', style=styles['pre']),
            ], className='three columns'),

            html.Div([
                dcc.Markdown("""
                    **Zoom and Relayout Data**
                    Click and drag on the graph to zoom or click on the zoom
                    buttons in the graph's menu bar.
                    Clicking on legend items will also fire
                    this event.
                """),
                html.Pre(id='relayout-data', style=styles['pre']),
            ], className='three columns')
        ])
    ])

    @callback(
        Output('hover-data', 'children'),
        Input('basic-interactions', 'hoverData'))
    def display_hover_data(hoverData):
        return json.dumps(hoverData, indent=2)

    @callback(
        Output('click-data', 'children'),
        Input('basic-interactions', 'clickData'))
    def display_click_data(clickData):
        return json.dumps(clickData, indent=2)

    @callback(
        Output('selected-data', 'children'),
        Input('basic-interactions', 'selectedData'))
    def display_selected_data(selectedData):
        return json.dumps(selectedData, indent=2)

    @callback(
        Output('relayout-data', 'children'),
        Input('basic-interactions', 'relayoutData'))
    def display_relayout_data(relayoutData):
        return json.dumps(relayoutData, indent=2)

    app.run(debug=False)
    return fig


#  --- subset a df using json data  ---  #


def json_subset(df_in, json_entry):
    """
    Remove accessions listed in JSON file from dataframe.

    Args:
        df_in (str): Input TSV file path
        json_entry (str): JSON file with points to exclude

    Returns:
        str: 'Done' upon completion

    Side Effects:
        Writes a curated TSV file excluding selected accessions
    """

    df = pd.read_csv(df_in, sep='\t', header=0, engine='python',
                     encoding='utf-8')
    with open(json_entry) as f:
        d = json.load(f)
    subset = pd.json_normalize(d, record_path='points')['hovertext'].to_list()
    ndf = df[~df.Accession.isin(subset)]
    partial_path, suffix = os.path.splitext(df_in)
    outname = os.path.join(partial_path, f'{suffix}.curated.tsv')
    ndf.to_csv(outname, sep='\t', index=False)
    return 'Done'


#   ---  Efficiency calculator   ---   #
def preparing_df(odf):
    """
    Extract and parse modification information from PSM dataframe.

    Args:
        odf (DataFrame): PSM dataframe with Annotated.Sequence and Modifications

    Returns:
        DataFrame: Processed df with parsed modification columns
    """

    # df.columns = df.columns.str.replace(' ', '.')
    ndf = odf.loc[:, ['Annotated.Sequence', 'Modifications', 'Experiment']]
    ndf['Annot.Seq'] = ndf['Annotated.Sequence'].str.extract(
        r'\.([^\.]*)\.', expand=False).str.upper()
    ndf['Modif'] = ndf['Modifications'].str.replace(r'\d+', '',
                                                    regex=True).str.split('; ')
    ndf['Max.modif.per.psm'] = ndf['Modif'].apply(lambda x: len(x) if
                                                  isinstance(x, list) else 0)
    ndf['Modif.unique'] = ndf['Modif'].apply(lambda x: list(set(x))
                                if isinstance(x, list) else 'No modification')

    return ndf


def estimate_modifications(ndf):
    """
    Calculate modification frequency and distribution statistics.

    Args:
        ndf (DataFrame): DataFrame from preparing_df()

    Returns:
        tuple: (common_modifications_df, modifications_per_psm_df)
    """

    common_modifications = sort_modifications(ndf)
    modifications_per_psm = mods_per_psms(ndf)
    return common_modifications, modifications_per_psm


def mods_per_psms(df):
    """
    Calculates the distribution of modifications per PSM with sequence statistics.

    Args:
        df (DataFrame): DataFrame with parsed modifications

    Returns:
        DataFrame: Indexed by mod count with counts, percentages, cumulative sums
    """

    sdf = df[~df['Modif.unique'].isin(['No modification'])].copy(deep=True)
    sdf['seq.length'] = sdf['Annot.Seq'].apply(lambda x: len(x))
    sdf['mod.per.psm'] = sdf['Modif'].apply(lambda x: len(x))
    values = {}
    for group, subdf in sdf.groupby('mod.per.psm', as_index=False):
        seq_mean = round(subdf['seq.length'].mean())
        values[group] = [subdf.shape[0], seq_mean]
    ndf = pd.DataFrame.from_dict(values, orient='index',
                                 columns=['counts', 'seq.len.mean'])
    ndf['percentage'] = round((ndf['counts']*100) / sdf.shape[0], 2)
    ndf.sort_index(ascending=True, inplace=True)
    ndf.index.name = 'modif.per.psm'
    ndf['cum.sum'] = ndf['percentage'].cumsum()
    return ndf


def sort_modifications(df):
    """
    Rank modification combinations by frequency.

    Args:
        df (DataFrame): DataFrame with 'sorted.mod' column

    Returns:
        DataFrame: Modification combinations ranked by frequency
    """

    df['sorted.mod'] = df['Modif.unique'].apply(lambda x: ', '.join(
        sorted(x)) if isinstance(x, list) else 'No modification')
    sdf = df[~df['sorted.mod'].isin(['No modification'])]
    values = {}
    for group, subdf in sdf.groupby('sorted.mod', as_index=False):
        values[group] = [subdf.shape[0]]
    ndf = pd.DataFrame.from_dict(values, orient='index', columns=['counts'])
    ndf.sort_values(by='counts', ascending=False, inplace=True)
    ndf['percentage'] = round((ndf['counts']*100) / ndf.counts.sum(), 2)
    ndf['cum.sum'] = ndf['percentage'].cumsum()
    ndf.index.name = 'modifications'
    return ndf


def calculating_efficiency(df, exp):
    """
    Calculates TMT labeling efficiency per modification type.

    Args:
        df (DataFrame): Prepared PSM dataframe
        exp (str): Experiment name

    Returns:
        DataFrame: Efficiency statistics per modification
    """

    modifications = df['Modif.unique'].explode().tolist()
    aa_df = aa_modifications(df, modifications)
    dic = {}
    for i in modifications:
        if i not in dic:
            dic[i] = 1
        else:
            dic[i] += 1
    ndf = pd.DataFrame(dic, index=['count']).T
    ndf.index.name = 'modification'
    total_psms = df.shape[0]
    ndf['modif.freq'] = round(ndf['count']*100/total_psms, 2)
    ndf = ndf.sort_values('modif.freq', ascending=False)
    ndf.loc['total PSMs'] = [total_psms, '']
    ndf.reset_index(inplace=True)
    merged = pd.merge(ndf, aa_df, on='modification', how='outer')
    del merged['tupla_mod']
    merged['% efficiency'] = round(merged['count']*100 /
                                   merged['Total.psms.with.aa'], 2)
    try:
        i = merged.loc[merged['modification'] == 'N-Term(TMTpro)'].index[0]
    except:
        i = merged.loc[merged['modification'] == 'N-Term(TMTplex)'].index[0]
    all_psms = merged.loc[merged['modification'] == ('total '
                                                            'PSMs')].index[0]
    merged.loc[i, 'Total.psms.with.aa'] = merged.loc[all_psms, 'count']
    merged.loc[i, '% efficiency'] = merged.loc[i, 'modif.freq']
    merged = merged.fillna('')
    # modifications sorting
    mods = merged['modification'].to_list()

    # sort df by index
    if 'N-Term(TMTpro)' in mods  :
        o = ['N-Term(TMTpro)', 'K(TMTpro)']
    else:
        o = ['N-Term(TMTplex)', 'K(TMTplex)']
    e = [i for i in mods if i not in o]
    sorted_i = o + e
    merged.set_index('modification', inplace=True)
    sorted_df = merged.loc[sorted_i]
    return sorted_df


def aa_modifications(df, modifications):
    """
    Count PSMs containing modified amino acids.

    Args:
        df (DataFrame): DataFrame with 'Annot.Seq' column
        modifications (list): List of modification names

    Returns:
        DataFrame: Count of PSMs containing each modifiable AA
    """

    exceptions = ['No modification', 'N-Term(TMTpro)', 'N-Term(TMTplex)']
    unique_mods = [mod.replace(')', '').split('(')
                   for mod in set(modifications) if mod not in exceptions]
    aas = {tuple(aa_info): [] for aa_info in unique_mods}
    all_psms = df['Annot.Seq'].to_list()
    for key in aas.keys():
        for psm in all_psms:
            if key[0] in psm:
                aas[key].append(psm)
    ndf = pd.DataFrame.from_dict({k: [len(aas[k])] for k in aas.keys()},
                                 orient='index')
    ndf.index.name = 'tupla_mod'
    ndf.reset_index(inplace=True)
    ndf.rename(columns={0: 'Total.psms.with.aa'}, inplace=True)
    ndf['modification'] = ndf.tupla_mod.apply(lambda x: f"{'('.join(x)})")
    return ndf


def ecalculator(odf, bname):
    """
    Generate TMT labeling efficiency reports per experiment.

    Args:
        odf (DataFrame): PSM dataframe
        bname (str): Base name for output files

    Returns:
        str: 'Done' upon completion
        Creates Excel files with efficiency sheets per experiment
    """

    psm_df = odf.copy(deep=True).reset_index()
    idf = preparing_df(psm_df)
    for exp, group in idf.groupby('Experiment'):
        common_modif, modifications_per_psms = estimate_modifications(group)
        effic = calculating_efficiency(group, exp)
        with (pd.ExcelWriter(f'{bname}_{exp}.TMT_labeling.efficiency.xlsx')
              as out):
            effic.to_excel(out, sheet_name='Efficiency')
            modifications_per_psms.to_excel(out, sheet_name='Modif per peptide')
            common_modif.to_excel(out, sheet_name='Common modifications')
    print('Efficiency has been calculated',
           sep=' ', end='\n', file=sys.stdout, flush=True)
    return 'Done'

#   ---  shared clusters identification   ---   #


# def write_to_excel(dfs_dic, outname):
#     """
#     Write a dictionary of DataFrames to a multi-sheet Excel file.
#
#     Args:
#         dfs_dic (dict): {sheet_name: DataFrame} mapping
#         outname (str): Output filename without extension
#
#     Returns:
#         str: 'Done' upon completion
#     """
#
#     with pd.ExcelWriter(f'{outname}.xlsx') as out:
#         for key, df in dfs_dic.items():
#             df.to_excel(out, sheet_name=key)
#     return 'Done'


# def clusters_to_dic(odf, label):
#     """
#        Convert cluster labels to a dictionary of accession lists.
#
#        Args:
#            odf (DataFrame): Dataframe with cluster labels and Accession
#            label (str): Cluster label column name
#
#        Returns:
#            dict: {cluster_name: [accessions]} mapping
#        """
#
#     df = odf.copy(deep=True)
#     metric = label.split('_')[-2]
#     dic = {}
#     for clst, group in df.groupby(label):
#         if 'unknown' not in clst:
#             key = f'{clst}_{metric[:3]}'.replace('cluster', 'clst')
#             dic[key] = group['Accession'].to_list()
#     return dic


# def clst_intersections(dic1, dic2, out):
#     """
#     Find intersecting proteins between all cluster pairs across two methods.
#
#     Args:
#         dic1 (dict): First clustering {cluster: [accessions]}
#         dic2 (dict): Second clustering {cluster: [accessions]}
#         out (str): Output identifier
#
#     Returns:
#         DataFrame: Shared cluster assignments with accessions
#     """
#
#     dfs_collection = []
#     combinations = list(product(list(dic1.keys()), list(dic2.keys())))
#     dic1.update(dic2)
#     for combination in combinations:
#         a, b = sorted(combination)
#         intersects = list(set(dic1[a]).intersection(set(dic1[b])))
#         d = {'Accession': intersects,
#              'clst_size': [int(len(intersects)) for i in
#                            range(len(intersects))],
#              'clst1': [a for i in range(len(intersects))],
#              'clst2': [b for i in range(len(intersects))],
#              'new_clst': [(a, b) for i in range(len(intersects))],
#              f'shared_cluster.{out}': [f'{a}-{b}' for i
#                                        in range(len(intersects))]}
#         df = pd.DataFrame(d)
#         if not df.empty:
#             dfs_collection.append(df)
#     fdf = pd.concat(dfs_collection)
#     sort_by_acc = sorting_clusters(fdf, 'clst_size', 'Accession')
#     tracked_df = tracker_dic(sort_by_acc, out)
#     return tracked_df

#
# def tracker_dic(df, out):
#     """
#     Track largest cluster intersections and filter redundant assignments.
#
#     Args:
#         df (DataFrame): Cluster intersection dataframe
#         out (str): Output identifier
#
#     Returns:
#         DataFrame: Filtered assignments keeping largest intersections
#     """
#
#     tracker = {}
#     for g, sdf in df.groupby(['clst1', 'clst2'], as_index=False):
#         size = list(set(sdf['clst_size']))[0]
#         clst1, clst2 = list(set(sdf['clst1']))[0], list(set(sdf['clst2']))[0]
#         if clst1 not in tracker.keys():
#             tracker[clst1] = [(clst1, clst2, size)]
#         else:
#             if size >= tracker[clst1][0][-1]:
#                 tracker.update({clst1: [(clst1, clst2, size)]})
#         if clst2 not in tracker.keys():
#             tracker[clst2] = [(clst1, clst2, size)]
#         else:
#             if size >= tracker[clst2][0][-1]:
#                 tracker.update({clst2: [(clst1, clst2, size)]})
#     allowed_keys = []
#     for k in tracker.keys():
#         v = tracker[k][0][:2]
#         if not v in allowed_keys:
#             allowed_keys.append(v)
#     ndf = df.loc[df['new_clst'].isin(allowed_keys)]
#     ndf = ndf.loc[:, ['Accession', f'shared_cluster.{out}']]
#     return ndf


# def sorting_clusters(df, col1, col2):
#     """
#     Sort clusters by size and keep top assignment per accession.
#
#     Args:
#         df (DataFrame): Cluster dataframe
#         col1 (str): Cluster size column
#         col2 (str): Accession column
#
#     Returns:
#         DataFrame: Top cluster assignment per accession
#     """
#
#     df.sort_values(col1, ascending=False, inplace=True)
#     best_dfs = []
#     for acc, sdf in df.groupby(col2, as_index=False):
#         best_dfs.append(sdf.head(1))
#     clst_df = pd.concat(best_dfs)
#     return clst_df


# def get_shared_clusters(odf, label1, label2, out):
#     """
#     Identify shared protein clusters between two clustering methods.
#
#     Args:
#         odf (DataFrame): Data with multiple cluster label columns
#         label1 (str): First cluster column name
#         label2 (str): Second cluster column name
#         out (str): Output identifier
#
#     Returns:
#         tuple: (merged_df_with_shared_clusters, shared_clusters_df)
#     """
#
#     df = odf.copy(deep=True)
#     if 'level_0' in df.columns.to_list():
#         del df['level_0']
#     df.reset_index(inplace=True)
#     cls1 = clusters_to_dic(df, label1)
#     cls2 = clusters_to_dic(df, label2)
#     clst_df = clst_intersections(cls1, cls2, out)
#     merged = pd.merge(df, clst_df, on='Accession', how='left')
#     columns = ['Dataset', 'Accession', 'calc.pI',
#                'Number.of.PSMs.per.Protein.Group']
#     merged_columns = merged.columns.to_list()
#     inters = set(merged_columns).intersection(columns)
#     if inters and len(inters) == len(columns):
#         indexes = zip(merged['Dataset'], merged['Accession'],
#                       merged['calc.pI'],
#                       merged['Number.of.PSMs.per.Protein.Group'])
#         merged.index = pd.MultiIndex.from_tuples(indexes, names=columns)
#         for i in columns:
#             del merged[i]
#         return merged, clst_df
#     else:
#         return merged, clst_df


# def clusters_across_datasets(dfs_list):
#     """
#     Progressively find shared clusters across multiple datasets.
#
#     Args:
#         dfs_list (list): List of DataFrames with shared_cluster columns
#
#     Returns:
#         DataFrame: Aggregated shared clusters across all comparisons
#
#     Side Effects:
#         Writes 'Shared_clusters_across_dataset_comparisons.tsv'
#     """
#
#     starter = [dfs_list[0]]
#     to_add = dfs_list[1:]
#     counter = -1
#     for dfin in to_add:
#         counter += 1
#         cols = starter[counter].filter(regex=r'^shared_cluster'
#                                        ).columns.to_list()
#         if len(cols) > 1:
#             col1 = cols[-1]
#         else:
#             col1 = cols[0]
#         merged = pd.merge(starter[counter], dfin, on='Accession', how='outer')
#         col2 = dfin.filter(regex=r'^shared_cluster'
#                            ).columns.to_list()[0]
#         suffix = f'{col1}+{col2}'.replace('shared_cluster.', '')
#         ndf, pdf = get_shared_clusters(merged, col1, col2, suffix)
#         starter.append(ndf)
#     all_shared_clsts = starter[-1]
#     outname = 'Shared_clusters_across_dataset_comparisons.tsv'
#     all_shared_clsts.to_csv(f'{outname}', sep='\t', index=False)
#     return all_shared_clsts


def write_mydf(dfs_list, outname, hdbscan, cutoff, accessory_file):
    """
    Merge prediction DataFrames, compute consensus, and integrate accessory files.

    Args:
        dfs_list (list): List of prediction DataFrames with 'Accession' column
        outname (str): Output file suffix
        hdbscan (bool): Include HDBSCAN predictions
        cutoff (str): Probability cutoff for TAGM predictions
        accessory_file (DataFrame or other): Additional data to merge

    Returns:
        DataFrame: Final merged dataframe with consensus predictions
        Writes a 'Final_df{dataset}.{outname}.Supervised.ML.tsv' if applicable
    """

    df = reduce(lambda left, right: pd.merge(left, right,
                                             on='Accession',
                                             how='left'), dfs_list)
    fill_cols = ['SVM.prediction.threshold', 'KNN.prediction.threshold',
                 'RF.prediction.threshold', 'NB.prediction.threshold']
    # compute shared predictions and prepare final df
    pre_final_df = common_prediction(df, fill_cols, hdbscan, cutoff)
    # merge accessory file if passed
    if isinstance(accessory_file, pd.DataFrame):
        acc_cols = [col for col in accessory_file.columns.to_list()
                    if col != 'Accession']
        shared_cols = [col for col in pre_final_df.columns.to_list()
                       if col in acc_cols]
        if len(shared_cols) != 0:
            print(f'Merge will avoid shared columns {shared_cols} between '
                  'master_df and accessory file.',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            merge_cols = ['Accession'] + [col for col in acc_cols if
                                          col not in shared_cols]
            final_df = pd.merge(pre_final_df,
                                accessory_file.loc[:, merge_cols],
                                on='Accession', how='left')
        else:
            final_df = pd.merge(pre_final_df, accessory_file,
                                on='Accession', how='left')
    else:
        final_df = pre_final_df

    # write final df
    if 'Dataset' in final_df.columns.to_list():
        dataset = '_' + final_df['Dataset'].to_list()[0]
    else:
        dataset = ''
    fpath = os.path.join(os.getcwd(), f'Final_df{dataset}.{outname}.'
                                      f'Supervised.ML.tsv')
    if outname != 'tagm_added':
        final_df.to_csv(fpath, sep='\t', index=False)
    return final_df


def common_prediction(df, cols, hdbscan=False, cutoff=''):
    """
    Calculate consensus predictions across multiple ML methods.

    Args:
        df (DataFrame): Data with prediction columns
        cols (list): Prediction column names
        hdbscan (bool): Include HDBSCAN in consensus
        cutoff (str): TAGM cutoff threshold

    Returns:
        DataFrame: Input df with consensus prediction columns added
    """

    ndf = df.copy(deep=True)
    all_cols = ndf.columns.to_list()

    if hdbscan is True:
        if 'hdb_labels_euclidean_TMT_pred_marker' in all_cols:
            cols = cols + ['hdb_labels_euclidean_TMT_pred_marker']
        if 'hdb_labels_euclidean_TMT_pred_marker' in cols:
            ml, size, sign = 'hdbscan', 5, '+hdbscan'
        else:
            ml, size, sign = '', 4, '+'
    else:
        # check if tagm predictions are available
        tagm = list(set([x.split('.')[0] for x in all_cols if
                         x.split('.')[0].startswith('tagm')]))
        if tagm:
            ml, size, sign = 'tagmap', 5, '+tagmap'
            cols = cols + [f'tagm.map.allocation.cutoff_{cutoff}']
        # calculate without hdbscan or tagm predictions
        else:
            ml, size, sign = '', 4, '+'
    ndf.set_index('Accession', inplace=True)
    wdf = ndf.loc[:, cols]
    res_3 = find_common_terms_by_accession(wdf, cols, min_occurrences=3)
    res_4 = find_common_terms_by_accession(wdf, cols, min_occurrences=4)
    cols.remove('SVM.prediction.threshold')
    res_5 = find_common_terms_by_accession(wdf, cols, min_occurrences=2,
                                           exclude='SVM')
    merge = pd.merge(res_3, res_4, on='Accession', how='outer')

    fdf = pd.merge(df, merge, on='Accession', how='left')
    return fdf


def find_common_terms_by_accession(df, columns, min_occurrences, exclude=''):
    """
    Find compartment predictions supported by a minimum number of methods.

    Args:
        df (DataFrame): Indexed by Accession containing columns with predictions
        columns (list): Column names to check for consensus
        min_occurrences (int): Minimum support required
        exclude (str): Method to exclude from analysis (e.g., 'SVM')

    Returns:
        DataFrame: Accessions with consensus predictions and support counts
    """

    results= []
    # Iterate through each row
    if exclude == '':
        m = f'best.pred.supported{min_occurrences}+marker'
        c = f'most.common.pred.supported.{min_occurrences}+.by'
    else:
        m = f'best.pred.supported{min_occurrences}.{exclude}+marker'
        c = f'most.common.pred.supported.{min_occurrences}.{exclude}+.by'

    for idx, row in df.iterrows():
        # Count occurrences of each value in this row
        value_counts = row[columns].value_counts()
        # Filter for values appearing at least min_occurrences times
        frequent_terms = value_counts[value_counts >= min_occurrences]

        if len(frequent_terms) == 0:
            results.append({'Accession': idx,
                            m: 'unknown',
                            c: 0})
        else:
            # Find the maximum count
            max_count = frequent_terms.max()

            # Get all terms that appear the maximum number of times
            most_common = frequent_terms[frequent_terms == max_count]

            if len(most_common) == 1:
                results.append({'Accession': idx,
                                m: most_common.index[0],
                                c: max_count if most_common.index[0]
                                                != 'unknown' else 0})
            else:
                results.append({'Accession': idx,
                                m: list(most_common.index),
                                c: max_count if most_common.index[0]
                                                != 'unknown' else 0})
    res = pd.DataFrame(results)
    return res


def experiments_exist(df1, df2, df1_type, df2_type):
    """
    Validate experiment names match between two DataFrames.

    Args:
        df1 (DataFrame): First dataframe with 'Experiment' column
        df2 (DataFrame): Second dataframe with 'Experiment' column
        df1_type (str): Description of the first dataframe
        df2_type (str): Description of the second dataframe

    Raises:
        SystemExit: If experiment names don't match
    """

    if not df2.empty:
        df1_exps = list(df1['Experiment'].unique())
        df2_exps = list(df2['Experiment'].unique())
        exp_intersect = set(df1_exps).intersection(set(df2_exps))
        if len(df1_exps) == len(df2_exps) == len(exp_intersect):
            pass
        else:
            print('There is incongruence in the experiment declaration'
                  'among the psms and the pheno files\nExperiments '
                  f'declared are: {df1_type}: {df1_exps}\n{df2_type}: '
                  f'{df2_exps}\nExiting program...',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            sys.exit(-1)
    return


def tmt_sorted_df(df, tmt_channels):
    """
    Reorder DataFrame columns with TMT channels sorted by predefined order.

    Args:
        df (DataFrame): Dataframe with TMT columns (format: LABEL.EXPERIMENT)
        tmt_channels (list): Ordered list of TMT channel names

    Returns:
        DataFrame: Dataframe with columns reordered
    """

    df_cols = df.columns.tolist()
    tmt_cols = list(df.filter(regex=r'^TMT.*\d+').columns)
    remaining_cols = [col for col in df_cols if col not in tmt_cols] # ordered
    col_by_exp = {}
    for col in tmt_cols:
        label, exp = col.split('.')
        if not exp in col_by_exp.keys():
            col_by_exp[exp] = [label]
        else:
            col_by_exp[exp].append(label)
    # sorting tmt according to pre-set channel order
    new_order = []
    for exp in col_by_exp.keys():
        for label in tmt_channels:
            if label in col_by_exp[exp]:
                chname = f'{label}.{exp}'
                new_order.append(chname)
            else:
                pass
    ordered_cols = remaining_cols + new_order
    sorted_df = df[ordered_cols]
    return sorted_df

#
# def filter_non_numeric(df, dataset):
#     """
#     Validate dataframe contains numeric columns.
#
#     Args:
#         df (DataFrame): Data frame to validate
#         dataset (str): Dataset name for error message
#
#     Raises:
#         SystemExit: If no numeric columns found
#     """
#
#     # Filter out non-numeric columns and ensure all data is numeric
#     numeric_cols = df.select_dtypes(include=[np.number]).columns
#
#     if len(numeric_cols) == 0:
#         print(f"No numeric columns found in dataset {dataset}. "
#               f"Ensure the df dbtype of individual and merged df are "
#               f"float64.\nExiting program...",
#                 sep=' ', end='\n', file=sys.stdout, flush=True)
#         sys.exit(-1)

# def optimize_thresholds(y_true, y_prob, pred_type):
#     """
#     Find optimal prediction thresholds using ROC and precision-recall curves.
#
#     Combines Youden's J statistic (ROC) and weighted precision-recall to
#     determine optimal thresholds per class. Thresholds are relaxed by 10%.
#
#     IMPORTANT: Use only on training/validation data, never on test data to avoid data
#     leakage!
#
#     Args:
#         y_true (array): True labels (1D or one-hot encoded)
#         y_prob (array): Predicted probabilities (n_samples, n_classes)
#         pred_type (str): Prediction type identifier
#
#     Returns:
#         dict: Contains:
#             - 'y_pred_adjusted.threshold': Predictions with optimized thresholds
#             - '{pred_type}.thresholds': Original and relaxed threshold dataframes
#             - 'relaxed thresholds': Array of 10% relaxed thresholds
#             - 'metrics': Precision, recall, F1 per class
#     """
#     print(f"** WARNING: Optimizing thresholds on TRAINING data only!")
#     print(f"These thresholds will be applied to test data for final evaluation.")
#
#     n_classes = y_prob.shape[1]
#     thresholds = np.zeros((n_classes,))
#     precision = np.zeros((n_classes,))
#     recall = np.zeros((n_classes,))
#     f1 = np.zeros((n_classes,))
#     dic = {}
#     dic2 = {}
#     # Convert 1D array to one-hot encoded format if needed
#     if y_true.ndim == 1:
#         y_true = one_dim_2_hot_encoded(y_true=y_true, y_prob=y_prob)
#
#     for i in range(n_classes):
#         # obtaining threshold with roc curve
#         fpr, tpr, thresholds_roc = roc_curve(y_true[:, i], y_prob[:, i])
#         j_statistic = tpr - fpr
#         best_roc_threshold_idx = np.argmax(j_statistic)
#         best_roc_threshold = thresholds_roc[best_roc_threshold_idx]
#         # obtaining threshold with precision-recall pairs
#         precision_i, recall_i, thresholds_prec = precision_recall_curve(y_true[:, i],
#                                                                         y_prob[:, i])
#         # adjust the threshold to give more weight to precision or recall
#         # if recall is higher, then false negatives are minimized at the expense
#         # of potentially lower precision:
#         best_prec_threshold_idx = np.argmax(0.6*precision_i[:-1] +
#                                             0.4*recall_i[:-1])
#         best_prec_threshold = thresholds_prec[best_prec_threshold_idx]
#
#         # use combined approach to find optimal threshold:
#         thresholds[i] = (best_roc_threshold + best_prec_threshold) / 2
#         y_pred_roc = (y_prob[:, i] >= thresholds[i]).astype(int)
#         dic2[i] = list(y_pred_roc)
#         precision[i] = precision_score(y_true[:, i],
#                                        y_pred_roc,
#                                        average='binary',
#                                        zero_division=0)
#         recall[i] = recall_score(y_true[:, i],
#                                  y_pred_roc,
#                                  average='binary',
#                                  zero_division=0)
#         f1[i] = f1_score(y_true[:, i],
#                          y_pred_roc,
#                          average='binary',
#                          zero_division=0)
#         dic[i]= {'precision': precision[i],
#                  'recall': recall[i],
#                  'f1-score': f1[i]}
#     my_metrics = pd.DataFrame.from_dict(dic, orient='index')
#     # relax thresholds by 10%
#     orig_threshold_df = pd.DataFrame(thresholds, columns=['original threshold'])
#     relaxed_thresholds = thresholds * 0.9
#     relaxed_threshold_df = pd.DataFrame(relaxed_thresholds,
#                                      columns=['10% relaxed threshold'])
#
#     cat = pd.concat([orig_threshold_df, relaxed_threshold_df], axis=1).T
#
#     # y_pred adjusted with thresholds
#     y_pred_adj_df = pd.DataFrame(dic2)
#     return {'y_pred_adjusted.threshold': y_pred_adj_df ,
#             f'{pred_type}.thresholds': cat,
#             'relaxed thresholds': relaxed_thresholds,
#             'metrics':my_metrics}

# def predict_n_apply_thresholds(X_data, thresholds, model):
#     """
#     Generate predictions with custom probability thresholds.
#
#     Args:
#         X_data (array): Feature matrix for prediction
#         thresholds (array): Threshold values per class
#         model (estimator): Trained model with predict_proba method
#
#     Returns:
#         dict: {'y_prob': probability_array, 'y_pred': binary_predictions}
#     """
#
#     # a runtime warning is triggered here when an entry has no prediction at all
#     # this is handled by catching the warning but fillna with 0 later in the df
#     with warnings.catch_warnings():
#         warnings.filterwarnings(action='ignore',
#                                 category=RuntimeWarning,
#                                 message='invalid value encountered in divide')
#         y_prob = model.predict_proba(X_data)
#     y_pred = (y_prob >= thresholds).astype(int)
#     return {'y_prob':y_prob, 'y_pred':y_pred}

# def one_dim_2_hot_encoded(y_true, y_prob):
#     """
#     Convert 1D label array to one-hot encoded format.
#
#     Args:
#         y_true (array): 1D array of class labels
#         y_prob (array): Probability matrix to infer the number of classes
#
#     Returns:
#         array: One-hot encoded labels (n_samples, n_classes)
#     """
#
#     n_classes = y_prob.shape[1]  # Get the number of classes from probability matrix
#     y_true_onehot = np.zeros((len(y_true), n_classes))
#     for i in range(len(y_true)):
#         y_true_onehot[i, y_true[i]] = 1
#     y_true = y_true_onehot
#     return y_true


# def format_report(classif_report, inv_markers):
#     """
#     Format classification report string or DataFrame with marker names.
#
#     Args:
#         classif_report (str or DataFrame): sklearn classification report
#         inv_markers (dict): Mapping of numeric labels to marker names
#
#     Returns:
#         DataFrame: Formatted report with columns: marker, Precision, Recall,
#                   F1-score, Support
#     """
#
#     if isinstance(classif_report, pd.DataFrame):
#         classif_report = classif_report.reset_index(
#             ).rename(columns={'index': 'marker'})
#         classif_report['marker'] = classif_report[
#             'marker'].map(lambda x: inv_markers.get(x, x))
#         acc_df = classif_report
#     else:
#         rep = {'macro avg': 'macro_avg', 'weighted avg': 'weighted_avg',
#                'micro avg': 'micro_avg', 'samples avg': 'samples_avg'}
#         rep = dict((re.escape(k), v) for k, v in rep.items())
#         pattern = re.compile("|".join(rep.keys()))
#         class_report = pattern.sub(lambda m: rep[re.escape(m.group(0))],
#                                    classif_report)
#         cr = class_report.split('\n')[2:-1]
#         compartments = [line.split(' ') for line in cr
#                         if not line.startswith('\n')]
#         dic = {}
#         for lista in compartments:
#             values = [value.strip() for value in lista if value != '']
#             if values:
#                 key = convert_if_numeric(values[0])
#                 if values[0] != 'accuracy':
#                     dic[key] = [float(i) for i in values[1:]]
#                 else:
#                     dic[key] = [' ', ' '] + [float(i) for i in values[1:]]
#         acc_df = pd.DataFrame.from_dict(dic)
#         acc_df = acc_df.T
#         acc_df.rename(columns={0:'Precision', 1: 'Recall',
#                                2: 'F1-score', 3: 'Support'}, inplace=True)
#         acc_df.reset_index(inplace=True)
#         acc_df.rename(columns={'index': 'marker'}, inplace=True)
#         acc_df['marker'] = acc_df['marker'].map(lambda x:
#                                                      inv_markers.get(x, x))
#     return acc_df


# def convert_if_numeric(x):
#     """
#     Convert value to int if possible, otherwise return as string.
#
#     Args:
#         x: Value to convert
#
#     Returns:
#         int or str: Converted value
#     """
#
#     try:
#         return int(x)
#     except:
#         return str(x)


# def original_n_synthetic_markers(df, x_array, y_array, marker_dic, used_in):
#     """
#     Combine original markers with synthetic markers from data augmentation.
#
#     Args:
#         df (DataFrame): Original marker proteins
#         x_array (array): Synthetic features
#         y_array (array): Synthetic labels
#         marker_dic (dict): {encoded_label: compartment_name} mapping
#         used_in (str): Usage description (e.g., 'training', 'calibration')
#
#     Returns:
#         dict: Contains:
#             - 'segregated markers': Combined original and synthetic markers
#             - 'accessions': List of original (non-synthetic) accessions
#     """
#
#     # add labels to sets
#     y_df = pd.DataFrame(y_array, dtype=int, columns=['marker'])
#     y_df['compartment'] = y_df['marker'].map(lambda x: marker_dic.get(x, x))
#     # add y labels to x array
#     x_df = pd.DataFrame(x_array)
#     x_df['marker'] = y_df['marker'].to_list()
#     x_df['compartment'] = y_df['compartment'].to_list()
#     x_df['Accession'] = [f'SM-{x}' for x in range(x_df.shape[0])]
#
#     # Note: df contains original accessions only, not SM accessions
#     # create single markers df.
#     # for compatibility: move marker to compartment and add encoded marker
#     df = df.copy(deep=True)
#     df.rename(columns={'marker': 'compartment'}, inplace=True)
#     dir_dic = {v:k for k, v in marker_dic.items()}
#     df['marker'] = df['compartment'].map(lambda x: dir_dic.get(x, x))
#     #
#     cat = pd.concat([df, x_df])
#     cat = cat.copy(deep=True)
#     cat.set_index('Accession', inplace=True)
#
#     sep_markers = deduplicate_keeping_indices(cat, df['Accession'].to_list())
#     sep_markers['used in'] = used_in
#     accessions = [acc for acc in sep_markers['Accession'].to_list() if not
#                   acc.startswith('SM-')]
#     return {'segregated markers': sep_markers, 'accessions': accessions}

#
# def deduplicate_keeping_indices(df, indices_to_keep):
#     """
#     Remove duplicate rows preferring specified index values.
#
#     Args:
#         df (DataFrame): Input dataframe with potential duplicates
#         indices_to_keep (list): Index values to preserve in case of duplicates
#
#     Returns:
#         DataFrame: Deduplicated dataframe with reset index
#     """
#
#     df = df.copy(deep=True)
#     # get duplicates
#     duplicates = df.duplicated(subset=df.columns.tolist(), keep=False)
#     df['is_duplicate'] = duplicates
#     dfd = df[duplicates]
#     # get synthetic marker duplicate index names
#     sm_duplicates = dfd[~dfd.index.isin(indices_to_keep)]
#     # keep only non-duplicates sm
#     df_sm = df[~df.index.isin(sm_duplicates.index.to_list() + indices_to_keep)]
#     # from duplicates keep only those with index names present in
#     # indices_to_keep Note: not all indexes are present in indices_to_keep
#     dfd = dfd[dfd.index.isin(indices_to_keep)]
#     # concatenate all non duplicate entries
#     df_filtered_final = pd.concat([dfd, df_sm])
#     del df_filtered_final ['is_duplicate']
#     return df_filtered_final.reset_index()


def parameters_of_interest(searched_parameters, estimated_parameters):
    """
    Extract the subset of hyperparameters from grid search results.

    Args:
        searched_parameters (dict): Parameters searched in grid/random search
        estimated_parameters (estimator): Fitted grid/random search object

    Returns:
        dict: {parameter_name: [best_value]} for searched parameters
    """

    full_params = estimated_parameters.best_estimator_.get_params()
    best_params = {}
    for k in searched_parameters.keys():
        if k in full_params.keys():
            v = k.split('__')[-1]
            if isinstance(full_params[k], list):
                best_params[v] = full_params[k]
            else:
                best_params[v] = [full_params[k]]
        else:
            print('Missing hyperparameter', k)

    return best_params

def format_elapsed_time(seconds):
    """
    Format elapsed time in HH:MM:SS.ss format.

    Args:
        seconds (float): Elapsed time in seconds

    Returns:
        str: Formatted time string (e.g., '02:34:15.42')
    """

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"