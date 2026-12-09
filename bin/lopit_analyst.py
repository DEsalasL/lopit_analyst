#!/usr/bin/env python3
import os
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import charms
import lopit_utils
import lopit_menu as lm
import mv_removal as mvr
import data_filtering as flt
import psm_diagnostics as dia
import clustering_data as clt
import data_projections as dp
import mv_imp_norm_aggr as iagg
import supervised_machine_learning as sml
from version import VERSION

"""
LOPIT Analyst - Main execution script for proteomics data analysis workflow.

This script coordinates multiple stages of LOPIT (Localization of Organelle 
Proteins by Isotope Tagging) data analysis, from data preparation through 
classical supervised machine learning predictions of protein subcellular localization.

Workflows:
    0. data_prep: Format and prepare input data (PSMs, proteins, features, phenodata)
    1. diagnostics: Run quality control diagnostics on input data
    2. filtering: Filter raw data based on quality thresholds
    3. mv_removal: Remove features with excessive missing values
    4. imputation_aggregation: Impute missing values and aggregate data
    5. clustering: Perform clustering analysis with t-SNE/UMAP and HDBSCAN
    6. sml: Supervised machine learning predictions of subcellular compartments

"""
# ====  Info  ==== #
__author__ = 'Dayana E. Salas-Leiva'
__version__ = VERSION
# ===== ====  ==== #


def prepare_input(args):  # ---  workflow 0- subparser_name: feature_prep
    """
    Prepare and format input data for LOPIT analysis workflows.

    Handles multiple data types including PSMs, protein data, protein features,
    phenotype data, merging operations, and visualization of markers on coordinates.

    Args:
        args (dict): Dictionary containing workflow arguments with keys:
            - data_type (str): Type of data to prepare ('psms', 'protein_data',
              'protein_features', 'pheno_data', 'merge', 'json_subset',
              'markers_onto_coordinates')
            - input (str): Path to input file
            - out_name (str): Output file prefix
            - verbose (bool): Enable verbose output
            Additional keys depend on the specific data_type selected

    Returns:
        DataFrame or None: Processed data frame for most data types, None for
        visualization operations

    Raises:
        SystemExit: If invalid data_type specified or required merge files missing
    """

    if args['data_type'] == 'psms':
        psms = lopit_utils.psm_matrix_prep(args['input'],
                                           args['out_name'],
                                           args['experiment_prefixes'],
                                           args['rename_columns'],
                                           args,
                                           args['use_column'],
                                           args['verbose'])
        return psms
    elif args['data_type'] == 'protein_data':
        proteins = lopit_utils.proteins_prep(args['input'],
                                             args['out_name'],
                                             args['search_engine'],
                                             args,
                                             args['verbose'])
        return proteins
    elif args['data_type'] == 'protein_features':
        features = charms.sequence_properties(args['input'],
                                              args['out_name'],
                                              args,
                                              args['verbose'])
        return features
    elif args['data_type'] == 'pheno_data':
        pheno_data = lopit_utils.phenodata_prep(args['input'],
                                                args['out_name'],
                                                args,
                                                args['verbose'])
        return pheno_data
    elif args['data_type'] == 'merge':
        if args['markers_file'] is None and args['additional_file'] is None:
            print('At least one file must be declared for merging',
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            sys.exit(-1)
        if (args['markers_file'] is not None
                and args['additional_file'] is not None):
            merged_data = lopit_utils.df_merger(args['input'],
                                                args['markers_file'],
                                                args['additional_file'],
                                                args['out_name'],
                                                args['verbose'])
        if args['markers_file'] is None and args['additional_file'] is not None:
            merged_data = lopit_utils.df_merger(args['input'],
                                                '',
                                                args['additional_file'],
                                                args['out_name'],
                                                args['verbose'])
        return merged_data

    elif args['data_type'] == 'json_subset':
        subdf = lopit_utils.json_subset(args['input'], args['json'])
        return subdf
    elif args['data_type'] == 'markers_onto_coordinates':
        # make sure needed arguments are passed
        _ = lopit_utils.args_needed(args)
        mydir = lopit_utils.create_dir('Projections__',
                                       args['out_name'])
        os.chdir(mydir)

        if args['figure_dimension'].upper() == '3D':
            interact_3d = lopit_utils.figure_rendering(args['input'],
                                                       args['x_axis'],
                                                       args['y_axis'],
                                                       args['size'],
                                                       args['color'],
                                                       args['figure_dimension'],
                                                       args['z_axis'],
                                                       args['verbose'])
            return None
        elif args['figure_dimension'].upper() == '2D':
            marker_loop = dp.create_marker_loop(args['perplexity'])
            try:
                projections = dp.projections(args['input'], '',
                                              (10, 50), marker_loop)
                interact_2d = lopit_utils.figure_rendering(args['input'],
                                                           args['x_axis'],
                                                           args['y_axis'],
                                                           args['size'],
                                                           args['color'],
                                                           args['figure_dimension'],
                                                           args['verbose'])
            except:
                interact_2d = lopit_utils.figure_rendering(args['input'],
                                                           args['x_axis'],
                                                           args['y_axis'],
                                                           args['size'],
                                                           args['color'],
                                                           args['figure_dimension'],
                                                           args['verbose'])
                return None
        else:
            a = args['figure_dimension']
            print(f'Unrecognized argument {a}')
            sys.exit(-1)
    else:
        offender = args['data_type']
        print(f'Input argument -t {offender} for data_type is not allowed.',
              sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)


def diagnosis(args):  # workflow 1- subparser: diagnostics
    """
    Run diagnostic analyses on PSM or protein data.

    Performs quality control checks and generates diagnostic plots to assess
    data quality before filtering and downstream analysis.

    Args:
        args (dict): Dictionary containing:
            - input (str): Path to input data file
            - accessory_data (str): Path to accessory/metadata file
            - out_name (str): Output file prefix
            - verbose (bool): Enable verbose output and write diagnostic files

    Returns:
        object: Diagnostic results object
    """

    density = False
    write_out = args['verbose']
    diagnostic = dia.run_diagnostics(args['input'],
                                     args['accessory_data'],
                                     density,
                                     write_out,
                                     args['out_name'])
    return diagnostic


def filter_raw_data(args):  # workflow 2- subparser: filtering
    """
    Filter raw data based on quality thresholds and taxonomic criteria.

    Removes low-quality features and unwanted taxa based on signal-to-noise
    ratios and other filtering criteria.

    Args:
        args (dict): Dictionary containing:
            - input (str): Path to input data file
            - out_name (str): Output file prefix
            - exclude_taxon (str): Taxonomy identifier to exclude from data
            - signal_noise_threshold (float): Minimum signal-to-noise ratio
            - verbose (bool): Enable verbose output

    Returns:
        DataFrame: Filtered data frame
    """

    density = False
    first_filtered_df = flt.run_data_filter(args['input'],
                                            density,
                                            args['verbose'],
                                            args['out_name'],
                                            args['exclude_taxon'],
                                            args['signal_noise_threshold'])
    return first_filtered_df


def mv_removal(args):  # workflow 3- subparser: mv_removal
    """
    Remove features or samples with excessive missing values.

    Generates heatmap visualizations of missing value patterns and removes
    columns (features) that exceed specified missing value thresholds.

    Args:
        args (dict): Dictionary containing:
            - input (str): Path to input data file
            - out_name (str): Output file prefix
            - remove_columns (str/float): Threshold for column removal (fraction)
            - verbose (bool): Enable verbose output

    Returns:
        DataFrame: Data frame with missing values removed

    Raises:
        SystemExit: If remove_columns value cannot be converted to float
    """

    if args['remove_columns'] is not None:  # boolean will become 0.0
        try:
            col_rm_threshold = float(args['remove_columns'])
        except ValueError:
            print(f"rm value is not a number: {args['remove_columns']}",
                  sep=' ', end='\n', file=sys.stdout, flush=True)
            sys.exit(-1)
        mv_removed = mvr.run_heatmap_explorer(args['input'], args['out_name'],
                                              col_rm_threshold, args['verbose'])
    else:
        mv_removed = mvr.run_heatmap_explorer(args['input'], args['out_name'],
                                              args['verbose'])
    return mv_removed


def impute_and_aggregate(args):  # workflow 4- subparser: imputation-aggregation
    """
    Impute missing values, normalize, and aggregate replicate data.

    Applies MAR (Missing At Random) and MNAR (Missing Not At Random) imputation
    methods, normalizes data, and aggregates technical/biological replicates.

    Args:
        args (dict): Dictionary containing:
            - input (str): Path to input data file
            - accessory_data (str): Path to phenotype/metadata file
            - protein_data (str): Path to protein annotation file
            - out_name (str): Output file prefix
            - mnar (str): MNAR imputation method
            - channels_mnar (list): Channels to apply MNAR imputation
            - mar (str): MAR imputation method
            - channels_mar (list): Channels to apply MAR imputation
            - interlaced_reconstitution (bool): Enable interlaced reconstitution
            - bridge_channel (str): Bridge channel used by IRS
            - verbose (bool): Enable verbose output

    Returns:
        DataFrame: Imputed, normalized, and aggregated data

    Raises:
        SystemExit: If neither MAR nor MNAR channels are declared
    """

    if args['mar'] is None and args['mnar'] is None:
        print('channels for at least imputation method must be declared',
               sep=' ', end='\n', file=sys.stdout, flush=True)
        sys.exit(-1)

    imp_aggregated = iagg.imp_agg_normalize(args['input'],
                                            args['accessory_data'],
                                            args['protein_data'],
                                            args['out_name'],
                                            args,
                                            args['mnar'],
                                            args['channels_mnar'],
                                            args['mar'],
                                            args['channels_mar'],
                                            args['interlaced_reconstitution'],
                                            args['verbose'],
                                            bridge=args['bridge_channel'])
    return imp_aggregated


def cluster_data(args):  # workflow 5- subparser: clustering
    """
        Perform dimensionality reduction and clustering analysis.

        Applies t-SNE or UMAP for dimensionality reduction, followed by HDBSCAN
        clustering to identify potential subcellular clusters.

        Args:
            args (dict): Dictionary containing:
                - input (list): List of input file paths
                - protein_features (str): Path to protein features file
                - group_combinations (list): Dataset grouping combinations
                - tsne_method (str): t-SNE implementation method
                - tsne_perplexity (int): t-SNE perplexity parameter
                - tsne_learning_rate (float): t-SNE learning rate
                - tsne_n_iter (int): Number of t-SNE iterations
                - tsne_init (str): t-SNE initialization method
                - markers_file (str): Path to marker proteins file
                - out_name (str): Output file prefix
                - hdbscan_epsilon (float): HDBSCAN epsilon parameter
                - hdbscan_min_size (int): HDBSCAN minimum cluster size
                - hdbscan_min_sample (int): HDBSCAN minimum samples
                - umap_n_neighbors (int): UMAP number of neighbors
                - umap_min_dist (float): UMAP minimum distance
                - hdbscan_on_umap (bool): Apply HDBSCAN on UMAP embedding

        Returns:
            list: One result dict per dataset (see
                clustering_data.process_all_datasets); a failed dataset
                carries an 'error' key
        """

    clusters = clt.cluster_analysis(files_list=args['input'],
                                    features=args['protein_features'],
                                    datasets=args['group_combinations'],
                                    tsne_method=args['tsne_method'],
                                    tsne_perplexity=args['tsne_perplexity'],
                                    tsne_learning_rate=args['tsne_learning_rate'],
                                    tsne_n_iter=args['tsne_n_iter'],
                                    tsne_init=args['tsne_init'],
                                    mymarkers=args['markers_file'],
                                    fileout=args['out_name'],
                                    hdbscan_epsilon=args['hdbscan_epsilon'],
                                    hdbscan_min_size=args['hdbscan_min_size'],
                                    hdbscan_min_sample=args['hdbscan_min_sample'],
                                    umap_n_neighbors=args['umap_n_neighbors'],
                                    umap_min_dist=args['umap_min_dist'],
                                    hdbscan_on_umap=args['hdbscan_on_umap'],
                                    device=args['device'])
    return clusters


def predict_compartments(args):  # workflow 7 subparser sml
    """
        Predict protein subcellular compartment localization using classical supervised ML.

        Trains and applies machine learning models to predict subcellular localization
        of proteins based on marker proteins and quantitative features. Supports
        class balancing, feature selection, model calibration, and ensemble methods.

        Args:
            args (dict): Dictionary containing:
                - input (str): Path to input data file
                - out_name (str): Output file prefix
                - markers_file (str): Path to marker proteins file
                - additional_file (str): Path to additional features file
                - categorical_columns (list): Categorical feature columns
                - continuous_columns (list): Continuous feature columns
                - continuous_to_keep (list): Continuous features to retain
                - balancing_method (str): Class balancing method
                - threshold (float): Prediction probability threshold
                - scaling (bool): Enable feature scaling
                - scaling_method (str): Feature scaling method
                - feature_selection (str): Feature selection method
                - sampling_strategy (str): Sampling strategy for imbalanced classes
                - n_jobs (int): Number of parallel jobs
                - calibration (bool): Enable probability calibration
                - augment_calibration_set (bool): Augment calibration set
                - training_fraction (float): Training set fraction
                - test_fraction (float): Test set fraction
                - calibration_fraction (float): Calibration set fraction

        Returns:
            DataFrame: Predictions with compartment assignments and probabilities

        Side Effects:
            Creates a log file with predictions and model performance metrics
        """

    log = f'{args['out_name']}.log'
    sys.stdout = open(log, 'w')
    print(f'LopitAnalyst version {VERSION}')
    print(args, file=sys.stdout, flush=True)

    main_dic = sml.prep(infile=args['input'],
                        fileout=args['out_name'],
                        markers_file=args['markers_file'],
                        additional_file=args['additional_file'],
                        cat_cols=args['categorical_columns'],
                        cont_cols=args['continuous_columns'],
                        cont_keep=args['continuous_to_keep'],
                        hyperparams=args['hyperparameters'])

    predictions = sml.prediction(main_df=main_dic['df'],
                                 balance_method=args['balancing_method'],
                                 threshold=args['threshold'],
                                 scaling=args['scaling'],
                                 scaling_method=args['scaling_method'],
                                 markers_df=main_dic['markers_df'],
                                 additional_file=main_dic['additional_file'],
                                 cat_cols=main_dic['categorical_columns'],
                                 cont_cols=main_dic['continuous_columns'],
                                 cont_keep=main_dic['continuous_to_keep'],
                                 feature_selection=args['feature_selection'],
                                 outname=args['out_name'],
                                 sampling_strategy=args['sampling_strategy'],
                                 n_jobs=args['n_jobs'],
                                 calibration=args['calibration'],
                                 augment_calibration=args['augment_calibration_set'],
                                 training_fraction=args['training_fraction'],
                                 test_fraction=args['test_fraction'],
                                 calibration_fraction = args['calibration_fraction'],
                                 svm_params=main_dic['svm_params'],
                                 rf_params=main_dic['rf_params'])
    return predictions


#   ---   Execute program   ---   #

def main():
    """
    Main entry point for LOPIT Analyst command-line interface.

    Parses command-line arguments, creates output directories, and dispatches
    to appropriate workflow functions based on the selected subparser.

    Supported subparsers:
        - data_prep: Data preparation and formatting
        - diagnostics: Quality control diagnostics
        - filtering: Data filtering
        - mv_removal: Missing value removal
        - imputation_aggregation: Imputation and aggregation
        - clustering: Clustering analysis
        - sml: Supervised machine learning predictions
    """

    #  --- user arguments ---  #
    arguments = lm.arguments()
    '''
    log = f'lopit_analyst_{arguments['subparser_name']}.log'
    sys.stdout = open(log, 'w')'''

    #   ---   subroutines   ---   #
    if arguments['subparser_name'] == 'data_prep':
        output_dir = lopit_utils.create_dir('Formatted_input_data',
                                            arguments['out_name'])
        if arguments['data_type'] != 'markers_on_coordinates':
            os.chdir(output_dir)
        _ = prepare_input(arguments)
    elif arguments['subparser_name'] == 'diagnostics':
        _ = diagnosis(arguments)
    elif arguments['subparser_name'] == 'filtering':
        _ = filter_raw_data(arguments)
    elif arguments['subparser_name'] == 'mv_removal':
        _ = mv_removal(arguments)
    elif arguments['subparser_name'] == 'imputation_aggregation':
        _ = impute_and_aggregate(arguments)
    elif arguments['subparser_name'] == 'clustering':
        results = cluster_data(arguments)
        if any('error' in r for r in results):
            sys.exit(1)
    elif arguments['subparser_name'] == 'sml':
        _ = predict_compartments(arguments)


if __name__ == '__main__':
    main()