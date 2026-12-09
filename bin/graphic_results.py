"""
Visualization utilities for LOPIT proteomics analysis results.

This module provides comprehensive plotting functions for visualizing LOPIT
analysis outputs including dimensionality reduction (t-SNE, UMAP, PCA),
clustering results (HDBSCAN), and protein abundance profiles.

Key Features:
- Dimensionality reduction plots (t-SNE, UMAP, PCA)
- Cluster visualization on reduced coordinates
- PCA variance explanation (scree plots)
- Correlation heatmaps (PC vs features)
- Abundance profile line plots by cluster
- TMT channel data transformation utilities
- Automated color palette management
- Non-GUI backend for server/batch processing

All plots are saved as PDF files in organized subdirectories.
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations
from lopit_utils import colors as mycolors, legend_box_location


def new_dir(experiment):
    """
    Create a subdirectory for experiment outputs.

    Creates a new directory in the current working directory if it doesn't
    already exist. Used to organize visualization outputs by analysis type.

    Args:
        experiment (str): Name of subdirectory to create (e.g., 'UMAP', 'tSNE')

    Returns:
        str: Absolute path to the created/existing directory

    Side Effects:
        - Creates directory if it doesn't exist
        - Prints message if directory already exists
    """
    new_dir = f'{experiment}'
    cwd = os.getcwd()
    dir = os.path.join(cwd, new_dir)
    if not os.path.isdir(dir):
        os.makedirs(dir)
    else:
        print('Directory already exists')
    return dir


def plot_umap(embed, experiment, dimensions):
    """
    Generate UMAP projection scatter plots for all dimension pairs.

    Creates scatter plots for all pairwise combinations of UMAP dimensions,
    colored by marker (subcellular compartment). Saves plots in UMAP subdirectory.

    Args:
        embed (DataFrame): DataFrame with UMAP coordinates and 'marker' column
        experiment (str): Experiment name for plot titles and filenames
        dimensions (list): List of UMAP dimension column names to plot
            (e.g., ['UMAP1', 'UMAP2', 'UMAP3'])

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        - Creates 'UMAP' subdirectory
        - Changes to UMAP directory
        - Saves PDF plots for each dimension pair
        - Returns to parent directory

    Notes:
        - Uses seaborn scatterplot with custom color palette
        - Point size fixed at 10
        - Legend positioned outside plot area
        - Plots named: '{experiment}_{dimX}{dimY}.plot.pdf'
    """
    newdir = new_dir(f'UMAP')
    os.chdir(newdir)
    loop_list = list(combinations(dimensions, 2))
    for coordinates in loop_list:
        x, y = coordinates
        marker = embed.marker.to_list()
        numb_colors = len(set(marker))
        plt.figure(figsize=(10, 6))
        t = sns.scatterplot(x=x, y=y, data=embed, hue=marker,
                            palette=sns.color_palette(mycolors,
                                                  numb_colors),
                            size=4, sizes=(10, 10))
        t.set(title=f'{experiment} UMAP projection')
        legend_box_location()
        plt.savefig(f'{experiment}_{x}{y}.plot.pdf')
        plt.cla()
        plt.close()
    os.chdir('..')
    return 'Done'


def plot_tsne(df, dataset, components, perplex):
    """
    Generate t-SNE projection scatter plot.

    Creates a 2D scatter plot of t-SNE coordinates, colored by marker compartments
    if available. Saves plot in tSNE subdirectory.

    Args:
        df (DataFrame): DataFrame with t-SNE columns named
            'tSNE_dim_1_2c_{perplex}' and 'tSNE_dim_2_2c_{perplex}'
        dataset (str): Dataset name for title and filename
        components (int): Number of t-SNE components (for filename)
        perplex (int/float): Perplexity value used (for column names and filename)

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        - Creates 'tSNE' subdirectory
        - Changes to tSNE directory
        - Saves PDF plot
        - Returns to parent directory

    Notes:
        - If the 'marker' column is absent, plots uniform gray points
        - If 'marker' present, colors by compartment with custom palette
        - Figure size: 10x6 inches
        - Plot named: '{dataset}_t-SNE.plot_{components}c_{perplex}.pdf'
    """

    newdir = new_dir('tSNE')
    os.chdir(newdir)
    if 'marker' not in df.columns.to_list():
        t = sns.scatterplot(x=f'tSNE_dim_1_2c_{perplex}',
                            y=f'tSNE_dim_2_2c_{perplex}', size='marker',
                            sizes=(2, 2), data=df)
        # t.set(title=f'{dataset} T-SNE projection')
    else:
        vals = df.marker.to_list()
        numb_colors = len(set(vals))  # number of compartments
        plt.figure(figsize=(10, 6))
        t = sns.scatterplot(x=f'tSNE_dim_1_2c_{perplex}',
                            y=f'tSNE_dim_2_2c_{perplex}', data=df,
                            hue='marker',
                            palette=sns.color_palette(mycolors,
                                                      numb_colors),
                            size=4, sizes=(10, 10))
    t.set(title=f'{dataset} T-SNE projection')
    legend_box_location()
    plt.savefig(f'{dataset}_t-SNE.plot_{components}c_{perplex}.pdf')
    plt.cla()
    plt.close()
    os.chdir('..')
    return 'Done'



def scree_plot(explained_variance_ratio, pc_list, dataset):
    """
    Generate PCA scree plot showing variance explained by each component.

    Creates a bar plot of percentage variance explained by each principal component.
    Useful for determining how many PCs to retain.

    Args:
        explained_variance_ratio (list/array): Variance ratios from PCA (0-1 scale)
        pc_list (list): List of PC names/numbers (e.g., ['PC1', 'PC2', ...])
        dataset (str): Dataset name for filename

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Saves PDF file: '{dataset}_screeplot.pdf' in the current directory

    Notes:
        - Converts ratios to percentages automatically
        - Bar color: cyan
        - Tick labels: size 6
        - Title: 'Component variance'
    """
    perc_explained_variance_ratio = [i * 100 for i in explained_variance_ratio]
    scree_df = pd.DataFrame(zip(pc_list, perc_explained_variance_ratio),
                         columns=['PC', 'Variance explained (%)'])
    scree_plot = sns.barplot(x='PC', y='Variance explained (%)',
                             data=scree_df, color='c')
    scree_plot.set_title('Component variance')
    scree_plot.tick_params(labelsize=6)
    scp = scree_plot.get_figure()
    scp.savefig(f'{dataset}_screeplot.pdf')
    return 'Done'


def pca_plot(df, dataset):
    """
    Generate PCA scatter plot of the first two principal components.

    Creates a simple scatter plot of PC1 vs PC2 without color coding.

    Args:
        df (DataFrame): DataFrame with 'PC1' and 'PC2' columns
        dataset (str): Dataset name for title and filename

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Saves PDF file: 'PCA_{dataset}.pdf' in the current directory

    Notes:
        - Font size: 16 for title and axis labels
        - No hue/color mapping applied
    """
    sns.scatterplot(data=df, x='PC1', y='PC2') # hue="Label")
    plt.title(f'{dataset} PCA', fontsize=16)
    plt.xlabel('PC1', fontsize=16)
    plt.ylabel('PC2', fontsize=16)
    plt.savefig(f'PCA_{dataset}.pdf')
    plt.cla()
    plt.close()
    return 'Done'


def correlation_matrix_plot(df, dataset, pc_list, weights):
    """
    Generate a heatmap of PCA component loadings (correlations with features).

    Creates an annotated heatmap showing how each TMT channel correlates with
    each principal component. Useful for interpreting what each PC represents.

    Args:
        df (DataFrame): Original data with TMT channel columns
        dataset (str): Dataset name for title and filename
        pc_list (list): List of PC names (e.g., ['PC1', 'PC2', ...])
        weights (list/array): PCA component loadings/weights for each PC

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Saves PDF file: 'correlation_matrix_{dataset}.pdf' in current directory

    Notes:
        - Heatmap shows TMT channels (rows) vs PCs (columns)
        - Colormap: 'Spectral'
        - Annotations show correlation values
        - Font size: 16 for title and axis labels
    """
    #  -- Generated correlation matrix plot for weights -- #
    # do this: informative_weights = weights_df.loc[pc of interest]
    weights_df = pd.DataFrame.from_dict(dict(zip(pc_list, weights)))
    weights_df['variable'] = df.columns.values
    weights_df = weights_df.set_index('variable')
    ax = sns.heatmap(weights_df, annot=True, cmap='Spectral')
    plt.title(f'{dataset} correlation matrix', fontsize=16)
    plt.xlabel('Principal components', fontsize=16)
    plt.ylabel('TMT channel', fontsize=16)
    plt.savefig(f'correlation_matrix_{dataset}.pdf')
    plt.cla()
    plt.close()
    return 'Done'


def boxplot(cluster_persistence, dataset):
    """
    Generate a boxplot of HDBSCAN cluster persistence scores.

    Creates a boxplot showing the distribution of persistence scores across experiments.
    Persistence indicates cluster stability.

    Args:
        cluster_persistence (DataFrame): DataFrame with columns:
            - 'experiment': Experiment names
            - 'cluster_persistence': Persistence scores
        dataset (str): Dataset name for filename

    Returns:
        str: 'done' upon successful completion

    Side Effects:
        Saves PDF file: 'Persistence_scores.by.{dataset}.plot.pdf'

    Notes:
        - Uses seaborn boxplot with hue by experiment
        - Higher persistence = more stable clusters
    """
    sns.boxplot(data=cluster_persistence,
                x=cluster_persistence.experiment,
                y=cluster_persistence.cluster_persistence,
                hue=cluster_persistence.experiment, dodge=False)
    plt.savefig(f'Persistence_scores.by.{dataset}.plot.pdf')
    plt.cla()
    plt.close()
    return 'done'


def projection(data, x, y, hue, size, sizes, dataset, palette, title):
    """
    Create a scatter plot of clusters on reduced coordinates.

    General-purpose scatter plot function for visualizing HDBSCAN clusters
    on any 2D coordinate system (t-SNE, UMAP, PCA, etc.).

    Args:
        data (DataFrame): DataFrame with coordinate and cluster columns
        x (str): Column name for x-axis
        y (str): Column name for y-axis
        hue (str): Column name for color coding (typically cluster labels)
        size (str): Column name for point sizes (typically probabilities)
        sizes (tuple): Min and max point sizes (e.g., (10, 100))
        dataset (str): Dataset name for title and filename
        palette: Seaborn color palette or list of colors
        title (str): Description for plot title (e.g., 'tSNE_projection')

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Saves PDF file: '{dataset}_hdbscan_clst_on_{title}_coords.pdf'

    Notes:
        - Figure size: 10x6 inches
        - Automatically formats axis labels (replaces _ with spaces)
        - Legend positioned outside plot area
        - Title format: '{dataset} clusters on {title} coords'
    """
    plt.figure(figsize=(10, 6))
    # sns.set_theme(style='white', font_scale=1)
    # sns.color_palette(palette=palette)#, as_cmap=True)
    sns.scatterplot(data=data, x=x, y=y, hue=hue, size=size,
                               sizes=sizes, palette=palette).set(
        title=f'{dataset} clusters on {title} coords')
    # clusters.legend(title=title.split('_')[1])
    if '_' in x:
        x, y = ' '.join(x.split('_')), ' '.join(y.split('_'))
    plt.xlabel(x, fontsize=10)
    plt.ylabel(y, fontsize=10)
    title = title.replace(' ', '_')
    legend_box_location()
    plt.savefig(f'{dataset}_hdbscan_clst_on_{title}_coords.pdf')
    plt.cla()
    plt.close()
    return 'Done'


# consider including my colors here instead of palette  #
def feature_projections(df, coord1, coord2, dataset, c_type, dic):
    """
    Generate multiple projection plots from a configuration dictionary.

    Batch plotting function that creates multiple scatter plots with different
    labeling/coloring schemes using the same coordinates.

    Args:
        df (DataFrame): DataFrame with coordinate and feature columns
        coord1 (str): Column name for x-axis coordinates
        coord2 (str): Column name for y-axis coordinates
        dataset (str): Dataset name for plots
        c_type (str): Coordinate type prefix (e.g., 'tSNE', 'UMAP')
        dic (dict): Configuration dictionary where each entry is:
            key: plot identifier
            value: tuple of (labels_col, probs_col, sizes_tuple, palette, outname)

    Returns:
        str: 'Done' upon successful completion

    Side Effects:
        Calls projection() for each dictionary entry, creating multiple PDF files

    Example:
        >>> dic = {1: ('cluster_labels', 'cluster_probs', (10, 100),
        ...            'viridis', 'clusters')}
        >>> feature_projections(df, 'x', 'y', 'exp1', 'tSNE', dic)
    """
    for i in dic.keys():
        labels, probs, sizes, palette, outname = dic[i]
        pj = projection(df, coord1, coord2, labels, probs, sizes,
                          dataset, palette, f'{c_type}_{outname}')
    return 'Done'


def name_conversion(tmt_col_names):
    """
    Convert TMT channel names to standardized numeric format.

    Standardizes various TMT naming conventions to numeric identifiers.
    Handles both dotted notation (e.g., TMT126.1) and letter suffixes (N, C).

    Args:
        tmt_col_names (list): List of TMT column names to convert

    Returns:
        dict: Mapping of original names to standardized names
            {original_name: standardized_name}

    Notes:
        Conversion rules:
        - TMT126.1 → TMT126091, TMT126.2 → TMT126092
        - N.1 → 096, N.2 → 097, C.1 → 099, C.2 → 098
        - TMT126 → TMT1260, N → 098, C → 099
        - Applies different rules based on presence of '.' in name
    """
    names = {}
    replacements1 = {'TMT126.1': 'TMT126091', 'TMT126.2': 'TMT126092',
                     'N.1': '096', 'N.2': '097', 'C.1': '099', 'C.2': '098'}
    replacements2 = {'TMT126': 'TMT1260', 'N': '098', 'C': '099'}
    for name in tmt_col_names:
        if '.' in name:
            pattern = '|'.join(replacements1.keys())
            names[name] = re.sub(pattern,
                                 lambda match: replacements1[match.group(0)],
                                 name)
        else:
            pattern = '|'.join(replacements2.keys())
            names[name] = re.sub(pattern,
                                 lambda match: replacements2[match.group(0)],
                                 name)
    return names


def mock_tag(data_list):
    """
    Generate mock TMT tag identifiers for data transformation.

    Creates sequential numeric identifiers (TMT999, TMT1000, ...) for
    each column in a list. Used for pivoting operations where unique
    identifiers are needed.

    Args:
        data_list (list): List of column names to generate tags for

    Returns:
        dict: Mapping of column names to mock TMT tags
            {column_name: 'TMTnnnn'}

    Notes:
        - Starts at TMT1000 (v=999, then v+=1)
        - Tags are sequential integers
        - Used internally by pivot() function
    """
    v = 999
    tags = {}
    for col in data_list:
        v += 1
        tags[col] = f'TMT{v}'
    return tags


def pivot(df, labels):
    """
    Transform wide-format TMT data to long format for visualization.

    Converts DataFrame from wide format (one column per TMT channel) to long
    format (single Abundance column with Tag identifier). Enables line plot
    visualization of abundance profiles.

    Args:
        df (DataFrame): Wide-format data with TMT columns and index columns
        labels (str): Column name for cluster/group labels (retained in pivot)

    Returns:
        DataFrame: Long-format data with columns:
            - Accession: Protein accession
            - Dataset: Dataset name
            - {labels}: Cluster/group labels
            - Tag: Original TMT channel name
            - Abundance: TMT abundance value

    Notes:
        - Uses mock tags internally for pivoting
        - Index columns: ['Accession', 'Dataset', labels]
        - TMT columns identified by '^TMT' regex
        - Original TMT names restored in final output
    """
    tmtcols = df.filter(regex='^TMT').columns.to_list()
    tags = mock_tag(tmtcols)
    inverted_tags = {int(tags[k][3:]): k for k in tags.keys()}
    sliced_df = df.copy(deep=True)
    sliced_df.rename(columns=tags, inplace=True)
    ldf = pd.wide_to_long(sliced_df, stubnames='TMT', j='Tag',
                          i=['Accession', 'Dataset', labels])
    ldf.reset_index(inplace=True)
    ldf['Tag'] = ldf['Tag'].map(inverted_tags)
    ldf.rename(columns={'TMT': 'Abundance'}, inplace=True)
    return ldf


def dist_abundance_profile_by_cluster(df, labels, dataset):
    """
    Generate line plots of abundance profiles across TMT channels by cluster.

    Creates faceted line plots showing how protein abundances vary across
    TMT channels within each cluster. Each facet represents one cluster.

    Args:
        df (DataFrame): DataFrame with TMT columns and cluster labels
        labels (str): Column name for cluster labels (used for faceting)
        dataset (str): Dataset name for filename

    Returns:
        None

    Side Effects:
        - Resets index and pivots data to long format
        - Saves PDF file: '{dataset}.{labels}.Tags.plot.pdf'

    Notes:
        - Uses seaborn relplot with col_wrap for faceting
        - Wrap calculated as: ceil(n_clusters / 5)
        - All proteins colored in blue (#0000CD)
        - Each line represents one protein
        - Style determined by cluster labels
        - X-axis labels rotated 45°, font size 6
        - Legend removed for clarity
        - Grid style: darkgrid with dotted lines
        - Figure size: 15x10 inches
    """
    if 'level_0' in df.columns.to_list():
        df.rename(columns={'level_0': 'level0'}, inplace=True)
    df.reset_index(inplace=True)
    new_df = pivot(df, labels)
    custom = {acc: '#0000CD' for acc in new_df.Accession.to_list()}

    plt.figure(figsize=(15, 10))
    wrap_at = int(np.ceil(len(set(df[labels].to_list()))/5))
    g = sns.relplot(
        data=new_df, x='Tag', y='Abundance', col=labels, col_wrap=wrap_at,
        hue='Accession', style=labels, kind='line', palette=custom)
    # sns.move_legend(g, loc='right', fontsize=6)
    sns.set_style('darkgrid',
                  {'grid.color': '.6', 'grid.linestyle': ':'})
    g.legend.remove()
    g.set_xticklabels(rotation=45, fontsize=6)
    plt.savefig(f'{dataset}.{labels}.Tags.plot.pdf')
    plt.cla()
    plt.close()
    return


if __name__ == '__main__':
    df_in = pd.read_csv(sys.argv[1], sep='\t', header=0, index_col=0)
    df_in.drop_duplicates(inplace=True)
