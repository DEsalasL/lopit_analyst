import os
import re
import sys
import lopit_utils
import numpy as np
import pandas as pd
from functools import reduce

"""
CHARMS: Comprehensive protein feature integration and processing for LOPIT analysis.

This module integrates predictions from multiple sequence analysis tools to create
a unified protein feature dataset. Handles signal peptides (SP), transit peptides (TP),
transmembrane domains (TM), GPI anchors, and subcellular localization predictions.

Integrated Tools:
    - SignalP: Signal peptide prediction
    - TargetP: Subcellular targeting peptide prediction
    - Phobius: Combined signal peptide and transmembrane domain prediction
    - TMHMM: Transmembrane helix prediction
    - DeepTMHMM: Deep learning-based transmembrane helix prediction
    - DeepLoc: Subcellular localization prediction
    - GPI-anchor: GPI-anchored protein prediction

Key Features:
- Parses diverse output formats from prediction tools
- Corrects overlapping N-terminal TM and SP predictions
- Bins continuous scores into categorical ranges
- Resolves conflicts between different predictors
- Standardizes accession formats
- Creates comprehensive feature matrix for ML

Overlap Correction Logic:
    When SP and N-terminal TM predictions overlap (within first 80aa):
    1. Preferentially trust SP prediction
    2. Remove overlapping TM from TM helix list
    3. Decrement total TM count
    4. Correct TargetP predictions using Phobius when needed

Output:
    Formatted protein features file with:
    - Original predictions from all tools
    - Binned/categorical versions of continuous scores
    - Corrected predictions (SP/TM conflict resolution)
    - Unified feature matrix ready for supervised ML
"""

#   ---   headers beginning ---
headers = {
    'signalp': ['Accession', 'signalp-pred', 'signalp-other', 'SP(Sec-SPI)',
           'signalp-CS-Position'],
    'targetp': ['Accession', 'targetp-pred', 'targetp-noTP', 'targetp-SP',
                'targetp-mTP', 'targetp-CS-Position'],
    'phobius': ['Accession', 'phobius-TM', 'phobius-SP', 'phobius-prediction'],
    'tmhmm': ['Accession', 'length', 'tmhmm-Exp', 'tmhmm-First60',
         'tmhmm-PredHel', 'tmhmm-Topology'],
    'deeptmhmm': ['check source headers'],
    'gpianchored': ['Accession', 'length', 'GPI-Anchored-pred',
                    'gpi-Omega-site pos.', 'gpi-Likelihood', 'gpi-Amino-acid']}


#  ---   headers end   ---
def processing_list(list_in):
    """
    Parse input file list mapping tool types to file paths.

    Args:
        list_in (str): Path to the TSV file with columns 'Type' and 'Path'

    Returns:
        dict: {tool_type: file_path} mapping
    """

    df = pd.read_csv(list_in, header=0, sep='\t')
    dic = dict(zip(df.Type, df.Path))
    return dic


def flat_value(txt_list):
    """
    Convert position strings to tuples or preserve single values.

    Parses Phobius-style position notation (e.g., '1-25', '50') into a
    structured format for boundary analysis.

    Args:
        txt_list (list): List of position strings from the Phobius output

    Returns:
        list: List of (start, end) tuples for ranges or original values

    Notes:
        - Ranges with '-' converted to (int, int) tuples
        - Single values preserved as-is
        - Used for parsing Phobius topology predictions
    """

    possitions = []
    for i in txt_list:
        if '-' in i:
            a, b = i.split('-')
            possitions.append((int(a), int(b)))
        else:
            possitions.append(i)
    return possitions


def get_phobius_values(df, coln):
    """
    Extract and format Phobius prediction components from parsed data.

    Unpacks the 'tmp' column containing parsed Phobius predictions into
    separate columns for SP boundaries, cleavage site, and first TM domain.
    Filters first TM to only include those ≤80aa from N-terminus.

    Args:
        df (DataFrame): Phobius data with 'tmp' column containing a list of
            [sp_boundaries, cs_position, first_tm_boundaries]
        coln (str): Column name for filtered first TM (typically 'phobius-first-tm <= 80aa')

    Returns:
        DataFrame: Input df with unpacked columns:
            - phobius-sp: SP boundaries (tuple or value)
            - CS position-phobius: Cleavage site position
            - {coln}: First TM if position ≤80, else empty

    Notes:
        - Used to identify N-terminal TMs for overlap detection
    """

    original_cols = df.columns.to_list()
    col_names = ['phobius-sp', 'CS position-phobius', 'first-tm-tmp']
    df[col_names] = pd.DataFrame(df.tmp.to_list(), index=df.index)
    df[coln] = df['first-tm-tmp'].apply(lambda x:
                                        x if isinstance(x, tuple) and
                                        x[1] <= 80 else '')
    del df['first-tm-tmp']
    # -- sliced df by cols  --  #
    sel_cols = original_cols + col_names[:2] + [coln]
    ndf = df.loc[:, sel_cols].copy(deep=True)
    return ndf


def apply_filter(df, typ):
    """
    Apply filtering and parsing based on Phobius prediction type (SP or TM).

    Extracts position information from Phobius prediction strings using regex,
    then processes based on whether protein has signal peptide.

    Args:
        df (DataFrame): Phobius predictions with 'phobius-Prediction' column
        typ (str): Type of filtering - 'sp' (with signal peptide) or 'tm' (TM only)

    Returns:
        DataFrame: Processed data with parsed boundary columns
    """

    coln = 'phobius-first-tm <= 80aa'
    if typ == 'sp':
        df['tmp'] = df['phobius-Prediction'].apply(
            lambda x: flat_value(re.findall(r'\d+\-\d+|\d+\/\d+', x)[:3]))
        return get_phobius_values(df, coln)
    else:
        df['first-tm-tmp'] = df['phobius-Prediction'].apply(
            lambda x: flat_value(re.findall(r'\d+\-\d+|\d+\/\d+', x))[0])
        df[coln] = df['first-tm-tmp'].apply(lambda x:
                                            x if isinstance(x, tuple) and
                                            x[1] <= 80 else '')
        del df['first-tm-tmp']
        return df


def parse_phobius(df):
    """
    Parse and structure Phobius predictions, separating SP and TM-only proteins.

    Filters out non-predictions, splits proteins into SP-containing and TM-only
    categories, applies type-specific parsing, and merges results back.

    Args:
        df (DataFrame): Raw Phobius output with columns:
            - Accession
            - phobius-TM: Number of TM domains
            - phobius-SP: Y/N for signal peptide
            - phobius-Prediction: Topology string

    Returns:
        DataFrame: Parsed predictions with additional columns:
            - phobius-sp: SP boundaries
            - CS position-phobius: Cleavage site
            - phobius-first-tm <= 80aa: N-terminal TM if present
   """

    #  -- df containing only sp + tp predictions --  #
    nopred_cond = (df['phobius-Prediction'] != 'o') & \
                  (df['phobius-Prediction'] != 'i')
    pred_df = df[nopred_cond].copy(deep=True)

    #  --  selecting accessions with sp with and without tm --  #
    sp_df = pred_df[pred_df['phobius-SP'].str.contains('Y')].copy(deep=True)
    new_sp_df = apply_filter(sp_df, 'sp')

    #  --  selecting accession only containing tm --  #
    sp_list = new_sp_df['Accession'].to_list()
    tm_only_df = pred_df[~pred_df['Accession'].isin(sp_list)].copy(deep=True)
    new_tm_only_df = apply_filter(tm_only_df, 'tm')

    #   -- concatenating phobius results  --  #
    cat = pd.concat([sp_df, new_tm_only_df])
    merged = pd.merge(df, cat, on=['Accession', 'phobius-TM', 'phobius-SP',
                                   'phobius-Prediction'], how='outer')
    del merged['tmp']
    return merged


def tmhmm_processing(df):
    """
    Clean and categorize TMHMM transmembrane predictions.

    Removes prefix strings from TMHMM columns, converts predicted helix count
    to integer, and creates categorical 'tm' column.

    Args:
        df (DataFrame): Raw TMHMM output with columns:
            - tmhmm-Exp: Expected amino acids in TM (with 'ExpAA=' prefix)
            - tmhmm-First60: First 60aa prediction (with 'First60=' prefix)
            - tmhmm-PredHel: Number of predicted helices (with 'PredHel=' prefix)
            - tmhmm-Topology: Topology string (with 'Topology=' prefix)

    Returns:
        DataFrame: Cleaned data with a new 'tm' column:
            - 'Multiple': More than 1 TM helix
            - 'Single': Exactly 1 TM helix
            - 'None': No TM helices
            - 'ERROR': If unexpected value
    """

    df.replace(['ExpAA=', 'First60=', 'PredHel=', 'Topology='], '',
               regex=True, inplace=True)
    df = df.astype({'tmhmm-PredHel': 'int'})
    conditions = [(df['tmhmm-PredHel'] > 1),
                  (df['tmhmm-PredHel'] == 1),
                  (df['tmhmm-PredHel'] == 0)]
    choices = ['Multiple', 'Single', 'None']
    df['tm'] = np.select(conditions, choices, 'ERROR')
    return df


def add_tm_total(df):
    """
    Add a total TM count column if missing from DeepTMHMM data.

    Calculates the total number of transmembrane helices by counting elements
    in deepTMhelix list if DeepTMHMM.predicted.TMs column doesn't exist.

    Args:
        df (DataFrame): DeepTMHMM data with 'deepTMhelix' column
            (list of TM helix coordinates)

    Returns:
        DataFrame: Input df with 'DeepTMHMM.predicted.TMs' column added
            if it was missing, else original df
    """

    ndf = df.copy(deep=True)
    if 'DeepTMHMM.predicted.TMs' not in ndf.columns.to_list():
        ndf['DeepTMHMM.predicted.TMs'] = ndf['deepTMhelix'].apply(lambda x:
                                         len(x) if isinstance(x, list) else 0)
        return ndf
    else:
        return df


def guessing_headers(file_in):
    """
    Parse a Phobius output file with automatic header detection.

    Reads a Phobius file using space-separated format, skips header row,
    assigns standard column names, and parses predictions.

    Args:
        file_in (str): Path to the Phobius output file

    Returns:
        DataFrame: Parsed and cleaned Phobius predictions

    """
    names = ['Accession', 'phobius-TM', 'phobius-SP', 'phobius-Prediction']
    coltypes = ['str', 'int', 'str', 'str']
    dtypes= dict(zip(names, coltypes))
    ndf = pd.read_csv(file_in, sep=r'[ ]{1,}',
                      skiprows=0,
                      header=0,
                      engine='python',
                      names=names,
                      dtype=dtypes)
    ndf.dropna(axis=1, how='all', inplace=True)
    clean_df = parse_phobius(ndf)
    return clean_df


def sequence_properties(in_file, out_name, cmd, verbosity):
    """
    Main orchestration function for integrating all protein feature predictions.

    Reads multiple prediction tool outputs, merges them into a unified feature
    matrix, applies binning and corrections, and saves formatted results.

    Processing Steps:
        1. Parse input file list (tool types → file paths)
        2. Load each tool's predictions with appropriate parsing
        3. Merge all predictions on 'Accession' column
        4. Apply post-processing (binning, corrections)
        5. Save formatted feature matrix

    Args:
        in_file (str): Path to TSV with columns 'Type' and 'Path'
        out_name (str): Output file prefix
        cmd (dict): Command-line arguments for logging
        verbosity (bool): Enable verbose output

    Returns:
        DataFrame: Formatted protein features matrix
        - Writes '{out_name}_formatted_protein_features.tsv'
        - Writes a command line parameters file

    Raises:
        SystemExit: If any input file doesn't exist

    Supported Tool Types:
        - fasta: Protein sequences and annotations
        - signalp: Signal peptide predictions
        - targetp: Subcellular targeting predictions
        - phobius: SP and TM predictions (custom parsing)
        - tmhmm: Transmembrane helix predictions
        - deeptmhmm: Deep learning TM predictions
        - deeploc: Subcellular localization
        - gpianchored: GPI-anchor predictions
    """

    _ = lopit_utils.command_line_out('protein_features', **cmd)

    df = pd.read_csv(in_file, sep=r'\t|,', header=0, engine='python',
                     na_values=0)

    dic = dict(zip(df.Type, df.Path))
    all_dfs = []
    for key in dic.keys():
        if os.path.isfile(dic[key]):
            if key == 'fasta':
                f = read_fasta(dic[key])
            else:
                if key == 'phobius':
                    f = guessing_headers(dic[key])
                elif key == 'tmhmm':
                    f = tmhmm_processing(pd.read_csv(
                        dic[key], sep='\t', comment='#', names=headers[key],
                        na_values=np.nan, dtype={'Accession': 'str'}))
                elif key == 'deeptmhmm':
                    pf = pd.read_csv(dic['deeptmhmm'],
                                     sep='\t',
                                     header=0,
                                     na_values=np.nan)
                    pf['DeepTMHMM.predicted.TMs'] = pf[
                        'DeepTMHMM.predicted.TMs'].replace(np.nan, 0)
                    f = add_tm_total(pf)
                elif key == 'deeploc':
                    datatypes = {'ID': 'str', 'Location': 'str',
                                 'Signals': 'str', 'Cytoplasm': 'float64',
                                 'Nucleus': 'float64', 'Plastid': 'float64',
                                 'Extracellular': 'float64',
                                 'Cell membrane': 'float64',
                                 'Mitochondrion': 'float64',
                                 'Endoplasmic reticulum': 'float64',
                                 'Lysosome/Vacuole': 'float64',
                                 'Golgi apparatus': 'float64',
                                 'Peroxisome': 'float64'}
                    tmp = pd.read_csv(dic[key], sep=r'\t|,',
                                      header=0,
                                      dtype=datatypes,
                                      na_values=np.nan)
                    c = {'ID': 'Accession',
                         'Location': 'deeploc.location'}
                    tmp.rename(columns=c, inplace=True)
                    f = tmp.loc[:, ['Accession', 'deeploc.location']]
                    f.replace(np.nan, '', inplace=True)
                else:
                    if key == 'targetp':
                        dtypes = {'Accession': 'str', 'targetp-pred': 'str'}
                        f = pd.read_csv(dic[key], sep='\t', comment='#',
                                        header=None, na_values=np.nan)
                        names={i:header for i, header in enumerate(headers[key])}
                        f.rename(columns=names, inplace=True)
                        f = f.astype(dtypes)
                    else:
                        dtypes = {'Accession': 'str'}
                        f = pd.read_csv(dic[key], sep='\t', comment='#',
                                        names=headers[key], na_values=np.nan,
                                        dtype=dtypes)
                    f.replace(np.nan, 0, inplace=True)
            all_dfs.append(f)
        else:
            f = dic[key]
            print(f'unable to locate {f}.')
            sys.exit(-1)

    df_merged = reduce(lambda left, right: pd.merge(left, right,
                                                    on=['Accession'],
                                                    how='outer'), all_dfs)
    df_merged = df_merged[~df_merged['Accession'].str.contains('SEQENCE')]
    formatted_df = charm_prep(df_merged, out_name)
    return formatted_df


def read_fasta(in_file):
    """
    Parse FASTA file and extract protein accessions with annotations.

    Reads FASTA format file, splits by '>' delimiters, extracts accession
    identifiers and header annotations for each protein sequence.

    Args:
        in_file (str): Path to FASTA file

    Returns:
        DataFrame: Two columns:
            - Accession: Protein identifier (first token in header)
            - Annotation: Remaining header text after accession
    """

    dic = {}
    with open(in_file) as I:
        data = I.read().split('>')[1:]
        for sequence in data:
            i = sequence.split('\n')
            accession = i[0].split(' ')[0]
            header = i[0].replace(accession, '')
            dic[accession] = header
    df = pd.DataFrame.from_dict(dic, orient='index',
                                columns=['Annotation'])
    df.index.name = 'Accession'
    df.reset_index(inplace=True)
    return df


def charm_prep(df, out):
    """
    Post-process integrated features: bin scores and correct SP/TM overlaps.

    Applies categorical binning to continuous prediction scores, computes
    derived features, corrects SP/TP predictions using Phobius, and resolves
    overlapping N-terminal TM with SP predictions.

    Processing Steps:
        1. Bin SignalP scores into 4 ranges (0-0.25, 0.26-0.50, etc.)
        2. Bin TargetP SP scores into 4 ranges
        3. Calculate TargetP TP probability (1 - noTP)
        4. Bin TargetP TP scores into 4 ranges
        5. Extract GPI-anchor likelihood if predicted
        6. Correct TargetP predictions using Phobius SP calls
        7. Resolve SP/TM overlaps (via guess_boundaries)
        8. Save formatted results

    Args:
        df (DataFrame): Merged predictions from all tools
        out (str): Output file prefix

    Returns:
        DataFrame or None: Corrected feature matrix if targetp+phobius present,
            else original df
        - Writes '{out}_formatted_protein_features.tsv'

    Correction Logic:
        If targetp='noTP' but phobius='Y' (SP detected):
        → Change targetp-pred.corr to 'SP'
        → Triggers guess_boundaries() for overlap resolution
    """

    df['SP_ranges'] = pd.cut(df['SP(Sec-SPI)'], bins=4,
                             labels=['0-0.25', '0.26-0.50',
                                     '0.51-0.75', '0.76-1.0'])
    df['TP-SP_ranges'] = pd.cut(df['targetp-SP'], bins=4,
                             labels=['0-0.25', '0.26-0.50',
                                     '0.51-0.75', '0.76-1.0'])
    df['targetp_TP'] = 1 - df['targetp-noTP']
    df['TP_ranges'] = pd.cut(df['targetp_TP'], bins=4,
                             labels=['0-0.25', '0.26-0.50',
                                     '0.51-0.75', '0.76-1.0'])
    if 'GPI-Anchored-pred' in df.columns.to_list():
        df['gpi-anchored'] = df.loc[
            df['GPI-Anchored-pred'] == 'GPI-Anchored', 'gpi-Likelihood']
        df['gpi-anchored'] = df['gpi-anchored'].fillna(0)

    req = ['phobius-SP', 'targetp-pred']
    if set(req).issubset(set(df.columns.to_list())):
        ndf = guess_boundaries(df)
        ndf.to_csv(f'{out}_formatted_protein_features.tsv', sep='\t',
                   index=False)
        return
    else:
        df.to_csv(f'{out}_formatted_protein_features.tsv', sep='\t',
                   index=False)
        return df

def overlap(X1, Y1, X2, Y2):
    """
    Check if two genomic/protein regions overlap.

    Determines if two ranges [X1, Y1] and [X2, Y2] have any overlapping
    positions. Used to detect conflicts between SP and TM predictions.

    Args:
        X1 (int or Series): Start position of the first region (SP)
        Y1 (int or Series): End position of the first region (SP)
        X2 (int or Series): Start position of the second region (TM)
        Y2 (int or Series): End position of the second region (TM)

    Returns:
        bool or Series: True if regions overlap, False otherwise

    Overlap Logic:
        Two ranges [X1, Y1] and [X2, Y2] overlap if:
        - Y1 >= X2 (the first region ends at or after the second starts)
        AND
        - Y2 >= X1 (the second region ends at or after the first starts)
    """

    return (Y1 >= X2) & (Y2 >= X1)


def tp_guesser(x):
    """
    Extract cleavage site position from TargetP prediction string.

    Parses TargetP 'CS-Position' field to extract the numeric cleavage site
    location. Handles multiple TargetP output formats and missing values.

    Args:
        x (str or numeric): TargetP CS-Position field value

    Returns:
        int or str: Cleavage site position (integer) or 0 if missing/invalid

    """
    regex = re.compile('[:| .(,]')
    cs = regex.split(x)[3] if isinstance(x, str) else x
    cs = cs.split('-')[0] if isinstance(x, str) else x
    if cs == '?' or cs == '':
        cs = 0
    return cs


def tm_guesser(x):
    regex = re.compile('[(|),]')
    cs = regex.split(x) if isinstance(x, str) else x
    if isinstance(cs, list):
        cs = [int(cs[1]), int(cs[2])]
    elif isinstance(cs, tuple):
        cs = [int(cs[0]), int(cs[1])]
    else:
        cs = [0, 0]
    return cs


def tm_correction(x):
    regex = re.compile(r'[\D+]')
    s = regex.split(x) if isinstance(x, str) else x
    if isinstance(x, str):
        cs = [int(i) for i in s if i != '']
        cs = [tuple(cs[i:i + 2]) for i in range(0, len(cs), 2)]
        if len(cs) > 1:
            cs = cs[1:]
        else:
            cs = 0
    else:
        cs = 0
    return cs


def guess_boundaries(df):
    """
    Resolve overlapping N-terminal transmembrane and signal peptide predictions.

    Implements sophisticated logic to correct conflicts when TM and SP predictions
    overlap in the N-terminal region (first 80 amino acids). Prioritizes SP
    predictions and removes overlapping TM helices from the TM list.

    Args:
        df (DataFrame): Feature matrix with predictions from:
            - targetp-CS-Position: TargetP cleavage site
            - targetp-pred: TargetP prediction
            - phobius-sp: Phobius SP boundaries
            - phobius-SP: Phobius SP yes/no
            - deeptmhmm-first-tm <= 80aa: First TM boundaries
            - deepTMhelix: List of TM helices
            - DeepTMHMM.predicted.TMs: Total TM count

    Returns:
        DataFrame: Corrected feature matrix with new columns:
            - targetp-pred.corr: Corrected TargetP prediction
            - deepTMhelix.corr: Corrected TM helix list (first TM removed if overlap)
            - DeepTMHMM.predicted.TMs.corr: Corrected TM count

    Biological Rationale:
        Signal peptides (SP) in N-terminus can be mistaken for TM helices
        by TM predictors. This function resolves this ambiguity by:
        1. Trusting SP predictors over TM predictors for N-terminal regions
        2. Removing TM predictions that overlap with predicted SP
        3. Ensuring accurate TM counts for membrane protein classification
    """

    #  sp info from targetp
    df['Y1'] = df['targetp-CS-Position'].apply(tp_guesser).fillna(0).astype(int)
    df['X1'] = df['Y1'].apply(lambda x: 0 if x == 0 else 1)

    # sp info from phobius
    df['Z1W1'] = df['phobius-sp'].apply(tm_guesser)
    zdf = pd.DataFrame(df['Z1W1'].to_list(), columns=['Z1', 'W1'])
    xdf = pd.merge(df, zdf, left_index=True, right_index=True, how='left')

    # update X1 and Y1 with Z1 and W1 respectively
    xdf['X1'] = np.where((xdf['targetp-pred'] == 'noTP') &
                         (xdf['phobius-SP'] == 'Y'),
                         xdf['Z1'], xdf['X1'])
    xdf['Y1'] = np.where((xdf['targetp-pred'] == 'noTP') &
                         (xdf['phobius-SP'] == 'Y'),
                         xdf['W1'], xdf['Y1'])

    # correct missing sp/tp predictions from tp with phopius-sp info
    xdf['targetp-pred.corr'] = np.where((xdf['targetp-pred'] == 'noTP') &
                                        (xdf['phobius-SP'] == 'Y'),
                                        'SP', xdf['targetp-pred'])

    # tm info from deeptmhmm
    if 'deeptmhmm-first-tm <= 80aa' in xdf.columns.to_list():
        xdf['X2Y2'] = xdf['deeptmhmm-first-tm <= 80aa'].apply(tm_guesser)
        ndf = pd.DataFrame(xdf['X2Y2'].to_list(), columns=['X2', 'Y2'])
        ddf = pd.merge(xdf, ndf, left_index=True, right_index=True, how='left')

        # check overlapping entries that are not 0
        condition = ((ddf['X1'] == 0) & (ddf['X2'] == 0) &
                     (ddf['Y1'] == 0) & (ddf['Y2'] == 0))
        # subdf without empty values
        subdf = ddf[~condition].copy(deep=True)
        subdf['overlap'] = overlap(subdf['X1'], subdf['Y1'],
                               subdf['X2'], subdf['Y2'])
        subdf['overlap'] = subdf['overlap'].replace({True: 1, False: 0})
        rec_df = pd.merge(ddf, subdf.loc[:, 'overlap'],
                          left_index=True, right_index=True,
                          how='left')
        rec_df['overlap'] = rec_df['overlap'].fillna(0)
        # remove n-terminal TM predictions that overlap with SP from TM list
        rec_df['dummy_deepTMhelix'] = rec_df['deepTMhelix'].apply(tm_correction)
        rec_df['deepTMhelix.corr'] = np.where(rec_df['overlap'] == 1,
                                          rec_df['dummy_deepTMhelix'],
                                          rec_df['deepTMhelix'])

        # remove n-terminal TM predictions that overlap with SP predictions
        rec_df['DeepTMHMM.predicted.TMs.corr'] = round(
            (rec_df['DeepTMHMM.predicted.TMs'] - rec_df['overlap']))

        # remove unnecessary columns
        rec_df.drop(['X1', 'Y1', 'X2', 'Y2', 'X2Y2', 'Z1', 'W1', 'Z1W1',
                 'overlap', 'dummy_deepTMhelix', 'deeptmhmm-first-tm <= 80aa'],
                axis=1, inplace=True)

        return rec_df
    else:
        xdf.drop(['X1', 'Y1', 'Z1', 'W1', 'Z1W1'], axis=1, inplace=True)
        return xdf


#   ---  Execute   ---   #

if __name__ == '__main__':
    file_in = sys.argv[1]  # 'Sequence_properties.tsv => keys + file paths)
    outname = sys.argv[2]
    if os.path.isfile(file_in):
        charms_path = os.path.split(file_in)[0]
        os.chdir(charms_path)
        args = 'dictionary with all arguments'
        features_df = sequence_properties(file_in, outname, args)
    os.chdir('../..')
    



