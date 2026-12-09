# Lopit analyst
A program for analysing TMT labeled proteomics data that have been pre-processed with Proteome Discoverer 3.1+ (Thermo Scientific)

# Installation
CUDA/GPU requirements:
- Cuda 12+
- NVIDIA driver 450.80.02+
- Volta architecture or better (compute capability >=7.0)
- Python 3.12+


### 1. clone git repository
```
git clone https://github.com/DEsalasL/lopit_analyst.git
```
after cloning, go into the directory called lopit_analyst and install using 
conda

### 2. Install using conda
```
conda create -n lopit_analyst -f environment.yml
```

#Usage

## 1 Input files
Required files:
Outputs from PD 3.1
-	**Psm file**: PD file suffixed with ‘PSMs.txt’
-	**Protein file**: PD file suffixed with ‘Proteins.txt’
#### Prepared by user:
-	**Phenotypic file**: It is a file containing information regarding the experiment and it must contain the following columns: ‘Sample.name’, ‘Experiment.name’, ‘Tag’, ‘Tag.name’, ‘Gradient.type’, ‘Peptide.amount’.  Peptide.amount column indicates the amount of total peptide for each channel before pooling the sample for mass spectrometry (e.g., PL_pData.tsv). 
#### Optional files:
-	**Markers** (optional for step 5 but mandarory for step 6): file containing marker accessions to be used during supervised machine learning. This file must contain ALL accessions that appear in the predicted proteome files used for protein identification in PD. This is because any detected protein found in the proteomics experiment is reported by PD in the psm file.  These accessions should correspond to predicted nuclear, mitochondrial, plastid and/or symbiont proteins (fasta files) either single or either combination.  There are two acceptable formats:
1) Two columns: ‘Accession’, ‘marker’. Step5 only takes this type of format, but you can provide it to Step6 for exploratory predictions.
2) Multiple columns indicating dataset combinations (consistent with those of Step 5): 'Accession', 'PL1PL2', 'PLNPLO', etc.  This file is only accepted by Step6 and will provide custom classification for each dataset combination.
- Note: any accession that is not labelled as marker must be labeled as ‘unknown’ (case sensitive)
-	**Proteins Feature** : tsv file containing the paths to outputs of Signal Peptide (e.g., Pmarinus.hq.2022_02_02.pred_res_2023_06_20.tsv), Target Peptide (e.g., Pmarinus.hq.2022_02_02_targetp2.tsv), deepTMHMM (e.g., Pmarinus.deeptmhmm.tmhmm.first-tm.tsv), Deeploc (e.g., Perkinsus_marinus.deeploc.140424.tsv), phobius (e.g., Pmarinus.hq.2022_02_02.Phobius.short.out). Format: two tab separated columns: ‘Type’, ‘Path’. See file called Sequence_properties.tsv
    #### Note: 
    - Outputs must contain each accession’s information in a single line  (aka short outputs)
    - deepTMHM file must be preprocessed and contain two columns (e.g., Pmarinus.deeptmhmm.tmhmm.first-tm.tsv)
    - the program will accept one, two or several of the Signal Peptide, Target Peptide, deepTMHMM, Deeploc, phobius inputs. These inputs must be in ‘short’ format (all the information for one accession must be in a single line)
-	**Annotation**: file containing all known annotations for each accession. Please make sure headers do no contain spaces, dots (‘.’) or any special character (e.g., Pmarinus.eval0.001.PTHR17-Score.tsv)
-	**Tagm**: tsv file containing TAGM classification (e.g., classification for 4-way experiment combination PLNPLOPL2PL1.TAGM-MAP.out.tsv)

## 2 Environment activation
```source activate <environment_name>``` 

Specific instructions only for Waller lab users:
```
source $HOME/.conda_source
export PATH=$PATH:/home/<user>/Lopit_Analyst_Source  #  replace user by your own username
conda activate lopit_analyst
```
## 3. Workflow description:
  - Preparation of input files (data_prep), 
  - Step 1. Diagnostics (diagnostics)
  - Step 2. Removal of contaminants, low quality psms, etc (filtering)
  - Step 3. Removal of missing values (mv_removal)
  - Step 4. Missing value imputation and psm aggregation (imputation_aggregation)
  - Step 5. Dimensionality reduction and clustering (clustering)
  - Step 6. Supervised machine learning classification (sml)

# Study case:
To illustrate how to use the program,  the Perkinsus marinus dataset is used. The example dataset PD3.1_14082024_example is available from the authors on request.  
### Experiment description:
#### PL1 and PL2.  
Trophozoites were lysed by nitrogen cavitation (hypotonic conditions: ~300 mOsm). The lysed material was separated in membrane and soluble fractions; the PL1 membrane fraction was separated with a self-established density gradient of iodixanol (16 % w:v) and the PL2 one was separated with a pre-formed density gradient. Fractions of each experiment were collected, pooled and each experiment was labeled with a TMT10plex.
#### PLO. 
Trophozoites were lysed by nitrogen cavitation (isotonic conditions ~750 mOsm). The lysed material was separated with a pre-formed density gradient. Odd and even fractions of the resolving gradient were pooled into two 10plexes called PLO1 and PLO2, using 10 of the 11 channels of a TMT11plex; the 11 channel was reserved for the bridging sample containing approximately equal proportion of peptides taken from each fraction across the gradient.
#### PLN. 
Same experimental design as PLO, but the homogenisation and gradient media were supplemented with K+ and Mg2+ salts.
Note that given the PLO and PLN experimental design they need to be bioinformatically reconstituted using ‘Internal Reference Scaling’ into single experiments each (PLO and PLN.
### Proteome discoverer (3.1) processing of raw mass spectra:
The raw mass spectra were searched against 17278 non-redundant predicted protein sequences from a newly obtained genome of P. marinus ATCC 50983. Culture was axenic, hence additional taxa contaminant protein files were provided (other than cRAP). Peptide-to-spectrum match was performed using Mascot with FDR validation via Percolator. Only PSMs at FDR ≤ 1 % were retained. Peptide grouping, protein inference, and protein grouping were carried out under strict parsimony. TMT quantification was done with 20 ppm mass tolerance and the most confident centroid for the reporter ion peak detection. TMT abundances were reported as signal-to-noise ratios. No filters were applied. 



# Preparation of input files 
Recipes for preparing Perkinsus marinus input files
- Source files (example dataset PD3.1_14082024_example) are available from the authors on request
## Preparing PSMs file:
```
lopit_analyst.py data_prep --data_type psms \
                           --input PL12NO_PSMs.txt \
                           --out_name Pmar \
                           --rename_columns 'PL1:TMT131-TMT131N;PL2:TMT131-TMT131N' \
                           --use_column 'File.ID' \
                           --experiment_prefixes 'PL1-F1;PL2-F2;PLN1-F3;PLN2-F4;PLO1-F5;PLO2-F6'
```
### Outputs produced:
Within newly created ‘Formatted_input_data_Pmar’ directory:
- If '--rename_columns' passed:  Pmar_formatted_PSMs.matrix_w_re-declared_channels.tsv
- If '--rename_columns' not passed: Pmar_unformatted_PSMs.matrix.tsv
#### Note:
1)	To understand the format needed in ‘rename_columns’ and ‘experiment_prefixes’ type:
lopit_analyst.py data_prep -h
2)	The following recipes will format files and deposit them in a directory prefixed by ‘Formatted_input_data’ and suffixed with the output string you specify (in example:  ‘Pmar’)
3)	The formatted files will be prefixed with the output string you specify (in example:  ‘Pmar’)

## Preparing phenotypic file:
```
lopit_analyst.py data_prep --data_type pheno_data \
                           --input PL_pData.tsv \
                           --out_name Pmar
```
### Outputs produced: 
Within newly created ‘Formatted_input_data_Pmar’ directory:
- Pmar_formatted_phenodata.tsv

## Format of protein information:
```
lopit_analyst.py data_prep --data_type protein_data \
                           --input PL12NO_Proteins.txt \
                           --out_name Pmar \
                           --search_engine Mascot
```
### Outputs produced: 
Within newly created ‘Formatted_input_data_Pmar’ directory:
- Pmar_formatted_protein_data.tsv

## Format of sequence features:
```
lopit_analyst.py data_prep --data_type protein_features \
                           --input Sequence_properties.tsv  \
                           --out_name Pmar
```
Note: the 'targetp-pred.corr' column is 'SP' where TargetP predicts 'noTP' and Phobius predicts a signal peptide ('phobius-SP' is 'Y'); otherwise it equals 'targetp-pred'.
### Outputs produced: 
Within newly created ‘Formatted_input_data_Pmar’ directory:
- Pmar_formatted_protein_features.tsv

-------------

### Important: 
The Following command lines assume you are in the same directory where the Formatted_input_data_Pmar directory was created. If not, you must provide absolute paths to the files

# Step 1 Diagnostics
This step will provide several diagnostic plots that can be used to make decisions about downstream data processing.
```
lopit_analyst.py diagnostics --input Formatted_input_data_Pmar/Pmar_formatted_PSMs.matrix_w_re-declared_channels.tsv \
                             --accessory_data Formatted_input_data_Pmar/Pmar_formatted_phenodata.tsv \
                             --out_name Pmar
```
### Outputs produced:
Within newly created ‘Step1__Diagnostics_ Pmar’ directory:
#### Plots:
##### All_diagnostic_hist.pdf:
-	Distribution of precursor mass errors and mass accuracy (PSMs delta masses)
-	Distribution of precursor ion intensities (Intensity)
-	Percentage of isolation interference (Isolation interference)
-	Percentage of SPS fragments that were matched to peptide fragments for a given PSM (SPS mass matches)
-	Distribution of the average signal-to-noise ratio of reporter ion peaks (Average reporter SN ratio)
-	Time used by the mass spectrometer to accumulate precursor ions in an ion trap (Ion injection time)
-	Variability in the precursor mass accuracy across the run time (Retention time vs delta M)
-	Distribution of the TMT reporter ion intensities (PSMs)
-	Distribution of raw TMT abundances (notch artifact)
##### P.All.Exp_PeptideAbund.trend.pdf:
-	Sum of TMT abundances by channel plotted against the peptide amount labelled.
##### TMT.Abundance.by.Exp.pdf:
-	TMT abundances by experiment
##### Labeling efficiency
Excel files with labeling efficiency calculations by experiment.
#### Main output:
Parsed_PSM.headers.Pmar.tsv 

# Step2 data basic filtering of low-quality PSMs
This step will **retain** unambiguous PSMs, PSMs that match a unique protein group, PSMs of rank = 1, PSMs of rank = 1 by search engine, target and decoy PSMs matched to a given spectrum and ranked by their score PSMs identified for MS2-spectra, and PSMs with injection time < 50 ms. Simultaneously, it will **remove** PSMs annotated as contaminants, ambiguous entries (containing ';') and string provided to the ‘--exclude_taxon’ flag both in the field 'Marked as', PSMs with isolation interference > 50%, PSMs with fewer than half SPS precursors matched, PSMs with low S/N, entries == "NoQuanLabels"

```
lopit_analyst.py filtering --input Step1__Diagnostics_Pmar/Parsed_PSM.headers.Pmar.tsv \
                           --out_name Pmar \
                           --exclude_taxon other
```
#### Note: 
The flag '--exclude_taxon' corresponds to a known contamination source in the file (host, symbiont, etc). Such taxon(taxa) must have been specified before running PD [If there were multiple contaminants, they must have been specified with a single handle (e.g., other_taxa)]. In the example, the argument ‘other’ is passed as the data comes from an axenic culture and no additional taxa are expected in the PSMs file to bypass this requirement (if unsure, check PSMs column called ‘Marked.as’). **WARNING:** not specifying this flag correctly will lead to an inaccurate filtering.

### Outputs produced: 
Within newly created ‘Step2__First_filter_Pmar’ directory:
#### Plots:
##### Comparative_plots.filter1.pdf:
-	Tag abundance by experiment pre and post filtering
-	TMT avundance by experiment pre and post filtering
### Main output:
- Filtered data file: mv_calculated_full_df.tsv
- Master protein accessions report pre and post filtering by experiment: Filtering_1-report.tsv


# Step 3. Removal of missing values (mv_removal)
This step allows the exploration of the patterns of missing values by experiment and allows to set a threshold to remove TMT channels with missing values. Note that none of the machine learning methods used in this workflow can handle missing values (MVs). Hence, MVs should be either removed and/or imputed using an adequate strategy. This means that when a condition is met some columns or rows of the data are deleted when they contain missing values and others will be imputed (e.g., mean, minimum, zero or model-based methods). This step will only remove PSMs with missing values in cases when there are PSMs with complete data for the same peptide sequence and remove TMT channels that are above a user specified threshold.
```
lopit_analyst.py mv_removal --input Step2__First_filter_Pmar/mv_calculated_full_df.tsv \
                            --out_name Pmar \
                            --remove_columns 0.1
```
#### Note: 
Remove-columns will eliminate TMT channels that contain the specified proportion (in this case 0.1 =  10%). This flag is optional, and it could be as astringent as desired (values between 0 - 1)

### Outputs produced: 
Within newly created ‘Step3__Missing_data_figures_Pmar’: pre and post PSMs removal plots
- Comparative_heatmaps_pre.pdf and Comparative_heatmaps_post.pdf
- Comparative_mv_cluster_tree_pre.pdf and Comparative_mv_cluster_tree_post.pdf
- Comparative_mv_correlation_heatmap_pre.pdf and Comparative_mv_correlation_heatmap_post.pdf
- Comparative_mvals_boxplots_pre.pdf and Comparative_mvals_boxplots_post.pdf
- Comparative_pie_charts_of_missing_values-pre.pdf
- Total_MV_by_TMT_channel_and_total_protein_groups

Within newly created ‘Step3__DF_ready_for_mv_imputation_Pmar’:
- Filtered_df-ready-for-imputation.protein.tsv
- Filtered_df-ready-for-imputation.peptide.tsv

# Step 4. Missing value imputation and psm aggregation (imputation_aggregation)
Data can be missing completely at random (MCAR), missing at random (MAR), and/or  missing not at random (MNAR). To determine how MVs occur is necessary to know how the data were generated. This workflow uses MinDet (deterministic minimal value using quantiles a minimal values) for MNAR and KNN (K-Nearest Neighborg) for MAR.
#### How to deal with MVs:
### MNAR:
Some organelles may be present in a specific density range(s), which means that fractions outside that range may completely lack of such an organelle proteins. For example, the highest density fraction may be devoid of organelles that will be in the lowest density fractions or the soluble fraction, and the soluble fraction (cytosol) in a HyperLopit experiment may exclude organelles from the insoluble fractions.
### MAR: 
Generally, missing values in proteomics are due to the stochastic nature of data-dependent acquisition methods and imperfect detection efficiency of mass spectrometers, and when TMT labeling is involved, then quantification data, poor labelling efficiency in some channels, as well as insufficient intensity and poor ion statistic may lead to MVs. Note that the MVs  probability depends on peptide abundance.

- In the Perkinsus data, channels TMT126 (high density fraction) and TMT131N (cytosolic fraction) are expected to be MNAR. The remaining channels are expected to be MAR.  Note that after MV imputation, PSMs will be aggregated accordingly to their master protein accessions and experiment, 
 and given the experimental design we need to reconstitute the experiments PLO1 and PLO2, and PLN1 and PLN2 into single PLO and PLN experiments.  Aggregation uses PSMs median values.
- KNN and MinDet are fitted on all PSMs of one experiment, without labels and before any train/test split, so the imputation is transductive.

### Interlaced reconstitution (IRS):
`--interlaced_reconstitution` joins two plexes of an experiment into one experiment by internal reference scaling (IRS). Each reconstituted experiment needs exactly two plexes whose names share a prefix and end in 1 and 2 (PLN1 and PLN2 above). The bridge channel is set with `-b/--bridge_channel` (default TMT131C) and must be measured in both plexes. Every row of a plex is multiplied by the geometric mean of the two bridge values divided by that plex's own bridge value. The bridge channels are then removed and each row is renormalised so that the TMT channels of both plexes together sum to 1.
- IRS assumes the bridge channel of each plex holds the same pooled reference, so the bridge ratio estimates only the technical bias between plexes.
- Rows found in only one plex are dropped; their number is printed per plex.
- Factors for rows with little evidence (few PSMs, low bridge intensity) are noisy. The range of the factors, the rows with a non-finite factor (zero or missing bridge value), the rows with a factor of 0 (zero bridge value in the other plex, which sets this plex's values in that row to 0) and, at protein level, the rows from a single PSM are printed per plex.


\#missing value imputation and aggregation of PSMs by master protein accession (protein level):
```
lopit_analyst.py imputation_aggregation --input Step3__DF_ready_for_mv_imputation_Pmar/Filtered_df-ready-for-imputation.protein.tsv  \
                                        --out_name Pmar_protein_level \
                                        --accessory_data Formatted_input_data_Pmar/Pmar_formatted_phenodata.tsv \
                                        --protein_data Formatted_input_data_Pmar/Pmar_formatted_protein_data.tsv \
                                        --mnar MinDet \
                                        --channels_mnar 'PL1-PL2-PLN1-PLN2-PLO1-PLO2:TMT126,TMT131N' \
                                        --mar knn \
                                        --channels_mar 'PL1-PL2-PLN1-PLN2-PLO1-PLO2:remainder' \
                                        --interlaced_reconstitution 'PLN:PLN1,PLN2;PLO:PLO1,PLO2'
```
### Outputs produced: 
Within newly created ‘Step4__PSM_Normalization_Pmar_protein_level’:
#### Plots:
- Comparative_boxplots.jpg
- Comparative_boxplots-with_reconstitution.jpg
- VennDiagramPL1-PL2-PLN1-PLN2-PLO1-PLO2.pdf (protein overlap between experiments; the name joins the sorted experiment names)
#### Main output: 
Missing value imputed PSMs and PSMs aggregated by accession separated by experiment: 
- df_for_clustering_PL1.tsv, df_for_clustering_PL2.tsv, df_for_clustering_PLN.tsv, df_for_clustering_PLO.tsv


\#missing value imputation and aggregation of PSMs by accession and PMS sequence (peptide level):
```
lopit_analyst.py imputation_aggregation --input Step3__DF_ready_for_mv_imputation_Pmar/Filtered_df-ready-for-imputation.peptide.tsv \
                                        --out_name Pmar_peptide_level \
                                        --accessory_data Formatted_input_data_Pmar/Pmar_formatted_phenodata.tsv \
                                        --protein_data Formatted_input_data_Pmar/Pmar_formatted_protein_data.tsv \
                                        --mnar MinDet \
                                        --channels_mnar 'PL1-PL2-PLN1-PLN2-PLO1-PLO2:TMT126,TMT131N' \
                                        --mar knn \
                                        --channels_mar 'PL1-PL2-PLN1-PLN2-PLO1-PLO2:remainder' \
                                        --interlaced_reconstitution 'PLN:PLN1,PLN2;PLO:PLO1,PLO2'
```
### Outputs produced: 
Within newly created ‘Step4__PSM_Normalization_Pmar_peptide_level’:
#### Plots:
- Comparative_boxplots.jpg
- Comparative_boxplots-with_reconstitution.jpg
- VennDiagramPL1-PL2-PLN1-PLN2-PLO1-PLO2.pdf (protein overlap between experiments: each peptide counts as its protein)
#### Main output: 
Missing value imputed PSMs and PSMs aggregated by accession-psms (peptide level) separated by experiment: 
- df_for_clustering_PL1.tsv, df_for_clustering_PL2.tsv, df_for_clustering_PLN.tsv, df_for_clustering_PLO.tsv
#### Notes:
1)	Format needed in ‘--channels_mnar’, ‘--channels_mar’, and ‘--interlaced_reconstitution’ flags is explained in help menu (lopit_analyst.py imputation_aggregation -h)
2)	Interlaced reconstitution only applies to experiments such as the one described for Perkinsus marinus
3)	missing value imputation and aggregation of PSMs by accession and PMS sequence will take 2 or 3 times more time than missing value imputation and aggregation of PSMs by master protein accession to be completed. 


# Step 5. Dimensionality reduction and clustering (clustering)
This step carries out dimensionality reduction via PCA, t-SNE and UMAP on the TMT expression data, and unsupervised clustering with HDBSCAN (Euclidean and Manhattan distances) on the TMT expression data and on the 2-dimensional UMAP coordinates. There are several flags that are specific to each method. For more information type: lopit_analyst.py clustering -h

\# Missing value imputation and aggregation of PSMs by master protein accession:
```
lopit_analyst.py clustering --input Step4__PSM_Normalization_Pmar_protein_level/df_for_clustering \
                            --out_name Pmar_protein_level \
                            --group_combinations all \
                            --tsne_method exact \
                            --tsne_perplexity 50 \
                            --hdbscan_epsilon 0.025 \
                            --hdbscan_min_size 6 \
                            --umap_min_dist 0.25 \
                            --markers_file Pmar_385markers.19359.12112024.capitalized.tsv \
                            --protein_features Formatted_input_data_Pmar/Pmar_formatted_protein_features.tsv
```
### Outputs produced: 
Within newly created ‘Step5__Clustering_Pmar_protein_level’ (‘Step5__Clustering_<out_name>’), one directory per experiment combination (e.g., PL1PL2), containing 12 files:
- PCA/PCA_results_<combination>.tsv: PCA coordinates (PC1, PC2, ...)
- tSNE/tSNE_results_<combination>.tsv: 2-dimensional t-SNE coordinates
- UMAP/UMAP_results_<combination>.tsv: 2-dimensional UMAP coordinates (UMAP_dim1_2c, UMAP_dim2_2c) and the multi-dimensional UMAP computed on the PCA coordinates (one dimension per PCA component)
- HDBSCAN/HDBSCAN_CPU_results_<combination>.TMT.tsv and HDBSCAN/HDBSCAN_CPU_results_<combination>.UMAP_2-coord.tsv: HDBSCAN labels (cluster1, cluster2, ..., and 'unknown' for noise), membership probabilities and outlier scores for each distance, on the TMT expression data and on the 2-dimensional UMAP coordinates
- HDBSCAN/Summary_<combination>_TMT.tsv and HDBSCAN/Summary_<combination>_UMAP.tsv: adjusted Rand index (ARI) between the Euclidean and Manhattan clusterings, number of clusters for each distance (noise excluded), and relative validity. 'Proteins in clusters' counts the rows that are in a cluster under both distances; the ARI is computed on these rows
- HDBSCAN/Hdb_persistence_df_<combination>_TMT.tsv and HDBSCAN/Hdb_persistence_df_<combination>_UMAP.tsv: persistence of each cluster (first column `cluster`: cluster1, cluster2, ...) for each distance; noise has no persistence
- HDBSCAN/Hdb_stats_<combination>_TMT.tsv and HDBSCAN/Hdb_stats_<combination>_UMAP.tsv: descriptive statistics of the cluster persistence for each distance
- All_results_<combination>.markers_mapped.tsv: the input data with the PCA, t-SNE, UMAP and HDBSCAN results, the 'marker' column ('unknown' for proteins that are not markers) and, for each HDBSCAN clustering on the TMT expression data, the predominant marker of each cluster (columns ending in '_pred_marker'). Without --markers_file the file is All_results_<combination>.no_markers_mapped.tsv

With --hdbscan_on_umap true, HDBSCAN also runs on the multi-dimensional UMAP coordinates and adds 4 files: HDBSCAN/HDBSCAN_CPU_results_<combination>.UMAP_multiple_coordinates.tsv, and the Summary, Hdb_persistence_df and Hdb_stats files ending in _UMAP_mult_coord.tsv; All_results then also carries the predominant markers of these clusters.

If a combination fails, the remaining combinations are still processed, the output folder of the failed combination is renamed to <combination>_FAILED (<combination>_FAILED_2, _3, ... if that name is taken), the PROCESSING SUMMARY printed at the end reports how many combinations completed PCA, t-SNE and UMAP (a step counts only once its results file is written), names the failed combinations, and the program exits with code 1.

\# Missing value imputation and aggregation of PSMs by master protein accession and psm sequence (peptide level):
```
lopit_analyst.py clustering --input Step4__PSM_Normalization_Pmar_protein_level/df_for_clustering \
                            --out_name Pmar_peptide_level \
                            --group_combinations all \
                            --tsne_method exact \
                            --tsne_perplexity 50 \
                            --hdbscan_epsilon 0.025 \
                            --hdbscan_min_size 6 \
                            --umap_min_dist 0.25 \
                            --markers_file Pmar_385markers.19359.12112024.capitalized.tsv \
                            --protein_features Formatted_input_data_Pmar/Pmar_formatted_protein_features.tsv
```
### Outputs produced: 
Within newly created ‘Step5__Clustering_Pmar_peptide_level’: same outputs as above but by peptide. Each peptide ('accession@sequence') takes the marker of its accession. A markers file row whose key is itself an 'accession@sequence' key matches only the identical peptide key, and takes precedence over a row for the bare accession. The number of marker accessions absent from the data is printed.

#### Notes:
1)	--hdbscan_min_size is required. --hdbscan_min_sample defaults to the value of --hdbscan_min_size.
2)	--group_combinations: join the experiments of a combination with a dash and separate combinations with commas, e.g., 'PL1,PLN-PLO' processes PL1 and PLNPLO. 'all' (the default) processes every combination of the input experiments.
3)	t-SNE always runs openTSNE Barnes-Hut (theta 0.5) on CPU, whatever --device is. With --tsne_method barnes_hut the learning rate is 250 and the number of iterations 5000, whatever --tsne_learning_rate and --tsne_n_iter say; exact and fft run the same Barnes-Hut algorithm with --tsne_learning_rate and --tsne_n_iter.
4)	PCA is an uncentred truncated singular value decomposition (TruncatedSVD) that keeps the smallest number of components explaining 99% of the variance (at most min(rows, columns) - 1). PCA and the multi-dimensional UMAP always run; --hdbscan_on_umap true only adds HDBSCAN on the multi-dimensional UMAP coordinates, which is memory and time consuming.
5)	--device gpu runs PCA and UMAP with RAPIDS cuML when an NVIDIA GPU is available, and on CPU (scikit-learn TruncatedSVD, umap-learn) otherwise or when the GPU run fails; --device cpu forces PCA and UMAP onto the CPU.
6)	UMAP is seeded, but its coordinates are not identical across machines, between GPU and CPU, or across library versions. HDBSCAN results can differ slightly between Linux and Windows and between hdbscan versions.
7)	--protein_features is read and its accessions are checked against the input; the features are not added to the clustering outputs.
8)	Input will take the shared prefix of the files obtained in the previous step. In this case is ‘df_for_clustering’
9)	if you are using an input that was not obtained with the current wokflow, you input must contain the following columns: 'Accession', 'calc.pI', 'Dataset', 'Number.of.PSMs.per.Protein.Group', and all expression data starting with the word TMT (e.,g.,'TMT126', 'TMT134N_1', 'TMT134N_2'... etc) 


# Step 6. Supervised machine learning classification (sml)
Three supervised machine learning methods are implemented: Support vector machine (SVM), Random Forest (RF), and ensemble by stacking SVM and RF as base estimators, with RF as metaestimator. For each method the best hyperparameters for a given dataset are obtanined and used for training and classification. A common prediction is also generated for stand-alone predictions with SVM and RF
- How to specify the columns to be used in the analysis:
   1) You must provide a txt file containing the names of the continous columns in the input file (--continuous_columns Pmarinus.continuous_cols.txt).
      The workflow also allows the inclusion of categorical data, but unfortunately, the methods implemented here do not seem work well with such data and you should not include it, if you do so, do it at your own risk.
   2) You can either use all of the specified continuous columns or apply a the '--feature_selection' flag to select the most informative continuous columns in your data.
- Scaling:
  You must set '--scaling False' if you are using solely TMT data that was preprocessed with the lopit_analyst_workflow (as it produces normalized TMT data). However, you must set '--scaling True' if you want to use calc.pI (isoelectric point). 
- Markers:
  1) As the number of proteins in the organelles vary, usually, a variable or unbalanced number of markers per organelle is available for machine learning. Such unbalance could lead to biases during the classification process. Hence, the workflow allows the user to balance training set via generation of synthetic markers (e.g., ‘Borderline’, or ‘Smote’) and to select the desired strategy (e.g., minority, not_minority, not_majority, all, auto, keep_ratio). For information on the strategies see https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
  2) The workflow splits the provided markers according to user-specified fractions:
     - training and test sets to yield classifications with uncalibrated probabilities, or
     - training, calibration, and test sets to yield classifications with calibrated probabilities. To enable this behavior set '--calibration True' and provide the corresponding fraction value for each set.  Depending on the number or markers per organelle, you might have very few markers for calibration and in such a case calibration will be unrealiable. For this reason, the workflow allows you to generate synthetic markers by setting '--augment_calibration_set True'.
- Parallel processing:
  To enable paralell processing you can pass the number of CPUs to be used for the process. For example, n_jobs 1 or n_jobs 2 will allow you to use 1 or 2 CPUs, respectively. You can also use -2 to use all but 1 available CPUs. However, you must be careful when declaring n_jobs -2 as you might interfere with other concurrent processes in the system.

** Note: for each method you will find a directory containing the metrics needed to judge whether you should or not trust the predicted classification.**

\# SML by master protein accession:
```
lopit_analyst.py sml --input Step5__Clustering_Pmar_protein_level/PL1PL2PLNPLO/All_results_PL1PL2PLNPLO.markers_mapped.tsv \
                     --out_name Pmar_protein_level_smote \
                     --markers_file  Pmar_385markers.19359.12112024.capitalized.tsv \
                     --balancing_method Smote \
                     --sampling_strategy auto \
                     --threshold 0.99 \
                     --scaling True \
                     --continuous_columns Pmarinus.continuous_cols.txt \
                     --n_jobs -2  \
                     --out_name $output_dir\protein_smote_0.99 \
                     --calibration True  \
                     --test_fraction 0.2 \
                     --training_fraction 0.5 \
                     --calibration_fraction 0.3 \
                     --augment_calibration_set True \
                     --additional_file Pmarinus.eval0.001.PTHR17-Score.tsv
```
### Outputs produced: 
Within newly created ‘Step6__SML_predictions_Pmar_protein_level’:
A new directory for each directory in Step5 is created containing:
### Maing output:
- Final_df_<experiment_combination>.SML.Supervised.ML.tsv
### Additional outputs
- 
- Assessment metrics by experiment (precision, recall, f1-score, support):
  SVM.<experiment_combination>.assessment.metrics.xlsx, 
  RF.<experiment_combination>.assessment.metrics.xlsx, 
  STACK.<experiment_combination>.assessment.metrics.xlsx (STACK corresponds to the ensemble of SVM and RF(RF))

- Detailed probabilities for each method:
  <experiment_combination>.probabilities.xlsx

\# SML by master protein accession and psms sequence:
```
lopit_analyst.py sml --input Step5__Clustering_Pmar_accpsm/PL1PL2PLNPLO/All_results_PL1PL2PLNPLO.tsv \
                     --out_name Pmar_protein_level_smote \
                     --markers_file  Pmar_385markers.19359.12112024.capitalized.tsv \
                     --balancing_method SmoteNC \
                     --sampling_strategy auto \
                     --threshold 0.99 \
                     --scaling True \
                     --continuous_columns Pmarinus.continuous_cols.txt \
                     --n_jobs -2  \
                     --out_name $output_dir\protein_smote_0.99 \
                     --calibration True  \
                     --test_fraction 0.2 \
                     --training_fraction 0.5 \
                     --calibration_fraction 0.3 \
                     --augment_calibration_set True \
                     --additional_file Pmarinus.eval0.001.PTHR17-Score.tsv
```
### Outputs produced: 
Within newly created ‘Step6__SML_predictions_Pmar_accpsm’: same outputs as above but by accession-psm
### Note:
if you are using an input that was not obtained with the current wokflow:
1)	Your input must contain the following columns: 'Accession', and all the expression data starting with the word TMT (e.,g.,'TMT126', 'TMT134N_1', 'TMT134N_2'... etc).  The input file must be inside a directory within a main directory (emulating the directory architecture that is generated by Step5 of this workflow). Subdirectory names must correspond to the dataset combination associated with the input file within them (e.g., PLOPLN1, PL1, PLNPL2, etc) and the name of the file must have a common handle separated by 'underscore' from the dataset combination (e.g., Final_df_PLOPLN1.tsv, Final_df_PL1.tsv, Final_df_PLNPL2.tsv, etc).
2)	Your markers file can be global or local (see markers file format 
      section). This file is important when dealing with prediction of multiple 
      lopit maps
### IMPORTANT:
**If SML classifications are overpredicting classes**:

This is likely an indicative that you are not providing enough markers as there might be unaccounted clusters to be classified. how to solve this? use hierarchical clustering and color the clusters by similarity, then generate parallel plots and see the abundance distribution profiles for these and identify if there is more than one 'population' of abundance distribution profiles. if that's the case, then it means that you need to tease appart these different abundance distribution profiles and redo the sml classification with a new set of markers that considers markers for the newly identified population of profiles.
