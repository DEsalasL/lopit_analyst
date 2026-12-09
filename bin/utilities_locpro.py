import os
import sys
import torch
import random
import numpy as np
import pandas as pd
from param import DataFrame
from typing import Dict, Any
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTENC, SMOTE, BorderlineSMOTE
from sklearn.model_selection import (train_test_split,
                                     RepeatedStratifiedKFold,
                                     StratifiedKFold)
from sklearn.preprocessing import (OneHotEncoder, StandardScaler,
                                   RobustScaler, MinMaxScaler, MaxAbsScaler)
from imblearn.metrics import classification_report_imbalanced
from sklearn.metrics import classification_report, confusion_matrix

seed=79
np.random.seed(seed)
random.seed(seed)


# -------------------------------------------------------------------------- #
class Data_prep:
    """
        class to prepare continuous and categorical data for organelle
        classification
        Methods
    -------
        balance_data: creates training, test and evaluation datasets using
        smote-nc to generate synthetic markers
        data_for_prediction: separates and scales data for prediction
    """

    def __init__(
            self,
            device: str,
            df: DataFrame,
            markers: DataFrame,
            target_column: str,
            dataset_name: str,
            scaling_method: str,
            smote_type: str,
            sampling_strategy: str,
            train_size: float,
            test_size: float,
            calibration_size: float = None,
            calibration: bool = False,
            augment_calibration: bool = False,
            weights: DataFrame | None = None,
            continuous_variables: list = None,
            categorical_variables: list = None,
            continuous_to_keep: list = None,
            feature_ingineering: list = None,
            feature_selection: int|None = None,
            scaling: bool = True,
            debug: bool = False,
            verbose: bool = False,
            random_seed: int = seed):

        self.train_val_test_set_markers = None
        self.markers_accessions = None
        self.df_encoded = None
        self.unique_markers = None
        self.mydevice = device
        self.df = df
        self.wdf = None
        self.target_column = target_column
        if continuous_variables is not None:
            self.continuous_v = self.df[continuous_variables]
        else:
            self.continuous_v = None
        if continuous_to_keep is not None:
            if isinstance(continuous_to_keep, list):
                self.continuous_to_keep = continuous_to_keep
            else:
                self.continuous_to_keep = [continuous_to_keep]
        else:
            self.continuous_to_keep = None

        if categorical_variables is not None:
            self.categorical_v = self.df[categorical_variables]
        else:
            self.categorical_v = None
        if feature_ingineering is not None:
            self.feature_engineering_v = self.df[feature_ingineering]

        if calibration:
            self.calibration = calibration
        else:
            self.calibration = None

        self.augment_calibration = augment_calibration

        # set sizes
        self.train_size = train_size
        self.test_size = test_size
        self.calibration_size = calibration_size

        # train sets
        self.train_indices = None
        self.X_train = None
        self.X_train_array = None
        self.X_train_smote = None
        self.X_train_smote_scaled = None

        self.y_train = None
        self.y_train_smote = None
        self.y_train_array = None
        self.y_train_smote_scaled = None
        self.train_smote_indices = None

        # validation sets
        self.val_indices= None
        self.X_val= None
        self.X_val_scaled = None
        self.X_val_array = None

        self.y_val = None
        self.y_val_array = None

        # test sets
        self.test_indices = None
        self.X_test = None
        self.X_test_scaled = None
        self.X_test_array = None

        self.y_test = None
        self.y_test_array = None

        # predicted sets
        self.for_prediction_unscaled = None
        self.for_prediction_unscaled_df = None
        self.for_prediction_scaled = None
        self.for_prediction_scaled_df = None

        # markers sets
        self.markers = markers.set_index("Accession")
        self.numeric_markers = None
        self.markers_count = None

        # weights
        self.weights = None #weights.set_index("Accession")

        # scaler
        self.scaling = scaling
        scaler = {'StandardScaler': StandardScaler(),
                  'MinMaxScaler': MinMaxScaler(),
                  'MaxAbsScaler': MaxAbsScaler(),
                  'RobustScaler': RobustScaler()}

        self.scaler = scaler[scaling_method]

        # columns information
        self.categorical_encoder = None
        self.categorical_columns = None
        self.cat_cols = None
        self.categorical_feature_names = None
        self.target_encoders = {}
        self.feature_selection = feature_selection
        self.selected_cols = None
        self.continuous_indices = None
        self.categorical_indices = None

        # data augmentation
        self.smote_type = smote_type
        self.sampling_strategy = sampling_strategy

        # miscellaneous
        self.dataset_name = dataset_name
        self.debug = debug
        self.verbose = verbose
        self.random_seed = random_seed

    ## ---  prepare markers   --- ##
    def prepare(self)-> dict[str, DataFrame | Any]:

        # ** STEP 1. Get markers
        self.markers = self.markers[self.markers.marker != "unknown"].copy()

        self.markers_count = self.markers[self.target_column
                                    ].value_counts().reset_index()
        self.markers_count.columns = [self.target_column, 'count']

        print(f"There are {self.markers.shape[0]} declared markers in the dataset.")
        not_enough_markers = self.markers_count[self.markers_count['count'] < 10]
        if not not_enough_markers.empty:
            print("WARNING: At least 10 markers per class are required.\n"
                  "Exiting the program.\n"
                  f"offenders:\n {not_enough_markers}\n")
            sys.exit(0)

        # Sort unique markers to ensure consistent ordering across runs
        self.unique_markers = sorted([m for m in self.markers[
            self.target_column].unique().tolist() if m != "unknown"])
        self.markers_accessions = self.markers.index.tolist()

        # convert marker labels to numerical labels #
        self.numeric_markers = {val: index for index, val in
                                enumerate(self.unique_markers)}
        self.markers[self.target_column] = self.markers[
            self.target_column].map(self.numeric_markers)

        print('markers_count:\n', self.markers_count)
        self.markers_count[self.target_column] = self.markers_count[
            self.target_column].map(self.numeric_markers)

        # ** STEP 2. split into training and test sets:
        # working df contains all data that corresponds to the markers
        common_indices = self.df.index.intersection(self.markers.index)
        if len(common_indices) == 0:
            print('ERROR: No common indices found between data and markers.')
            sys.exit(1)

        # Filtering both dataframes to common indices only
        self.wdf = self.df.loc[common_indices, self.df.columns.tolist()].copy()
        self.markers = self.markers.loc[common_indices].copy()

        self.wdf = self.df.loc[self.markers.index, self.df.columns.tolist()]
        f= self.df.index.tolist()
        g = self.wdf.index.tolist()
        t = set(f).intersection(g)
        print('self.df index', len(f))
        print('self.wdf index', len(g))
        print('intersection self.df and self.wdf indices', len(t))


        original_indices = self.wdf.index.tolist()
        X_array = self.wdf.to_numpy()
        y_array = self.markers[self.target_column].to_numpy(np.longlong)

        if self.calibration is not None:
            cal_test = self.test_size + self.calibration_size
            splits_1 = train_test_split(X_array, y_array, original_indices,
                                        test_size=cal_test,
                                        random_state=self.random_seed,
                                        stratify=y_array)

            (self.X_train, X_tmp, self.y_train, y_tmp,
             self.train_indices, tmp_indices) = splits_1

            # recalculating proportions for test and calibration sets
            test = self.test_size / cal_test
            splits_2 = train_test_split(X_tmp, y_tmp, tmp_indices,
                                        test_size=test,
                                        random_state=self.random_seed,
                                        stratify=y_tmp)

            (self.X_val, self.X_test, self.y_val, self.y_test,
             self.val_indices, self.test_indices) = splits_2

            m = f"A total of {self.markers.shape[0]} initial markers "
            m+= "have been split into:\n    - training before synthetic "
            m+= f"markers: {self.X_train.shape[0]}\n    - calibration markers: "
            m+= f"{self.X_val.shape[0]}\n    - test markers: "
            m+= f"{self.X_test.shape[0]}\n"
            print(m)
        else: # calibration is None
            splits = train_test_split(X_array, y_array, original_indices,
                                      test_size=self.test_size,
                                      random_state=self.random_seed,
                                      stratify=y_array)

            (self.X_train, self.X_test, self.y_train, self.y_test,
             self.train_indices, self.test_indices) = splits
            self.X_val, self.y_val, self.val_indices = np.array([]), np.array([]), []

            m = f"A total of {self.markers.shape[0]} initial markers "
            m += "have been split into:\n    - training before synthetic "
            m += f"markers: {self.X_train.shape[0]}\n    - test markers: "
            m += f"{self.X_test.shape[0]}\n"
            print(m)

        # ** STEP 3. Encode categorical variables
        if self.categorical_v is None:
            cols_2_encode = []
        elif isinstance(self.categorical_v, pd.DataFrame):
            cols_2_encode = self.categorical_v.columns.tolist()
        else:
            cols_2_encode = [self.categorical_v.name]

        # encoding workflow
        encoded_df = self.encode_post_split(cat_cols=cols_2_encode,
                                            train_indices=self.train_indices)

        self.train_val_test_set_markers = encoded_df[encoded_df.index.isin(
                                                     self.markers_accessions)]

        # get names of newly encoded categorical columns
        if self.categorical_v is not None:
            encoded_df_cols = self.train_val_test_set_markers.columns.to_list()

            if isinstance(self.categorical_v, pd.DataFrame):

                self.cat_cols = [x for i in self.categorical_v.columns.tolist() for x in
                             encoded_df_cols if x.startswith(i)]
            else:

                self.cat_cols = [x for i in [self.categorical_v.name] for x in
                            encoded_df_cols if x.startswith(i)]
        else:
            self.cat_cols = []

        # reconstituted df with encoded data of both training and test data
        X_encoded_df = self.train_val_test_set_markers.drop(self.target_column,
                                                            axis=1)
        y_nonencoded_df = self.train_val_test_set_markers[self.target_column]

        # update train, val and test variables with corresponding encoded data

        up_vars = {'train_indices': self.train_indices,
                   'test_indices': self.test_indices}

        array_mappings = {
            'train_indices': ['X_train_array', 'y_train_array'],
            'test_indices': ['X_test_array', 'y_test_array']}

       # if self.calibration is not None:
        up_vars.update({'val_indices': self.val_indices})
        array_mappings.update({'val_indices': ['X_val_array', 'y_val_array']})

        # create train, val and test arrays and update index order
        for k, v in up_vars.items():
            # create variables in up_vars values and update indices
            x, y, updated_indices = self.get_arrays_and_indices(X_df=X_encoded_df,
                                                                y_df=y_nonencoded_df,
                                                                X_indices=v)
            setattr(self, array_mappings[k][0], x) # update X arrays
            setattr(self, array_mappings[k][1], y)  # update y array
            setattr(self, k, updated_indices) # update indices

            # verify the new value
            # new_value = getattr(self, k)
            # print(f'{k} updated to:', new_value)

        # ** STEP 4. Get synthetic markers for TRAIN dataset #
        print(f'{'-' * 60}\nData augmentation of TRAINING set via '
              f'SMOTE\n{'-' * 60}')
        X, y, i = self.synthetic_data(x=self.X_train_array,
                                    y=self.y_train_array,
                                    indices=self.train_indices,
                                    n=7,
                                    categorical_cols=self.cat_cols,
                                    smote_type=self.smote_type,
                                    sampling_strategy=self.sampling_strategy,
                                    ret_array=True,
                                    set_type='train')

        self.X_train_smote, self.y_train_smote = X, y
        self.train_smote_indices = i

        # ** Get synthetic markers for calibration set if requested

        if self.augment_calibration:
            print(f'{'-' * 60}\nData augmentation of CALIBRATION set '
                  f'via SMOTE\n{'-' * 60}')
            Z, w, ii = self.synthetic_data(x=self.X_val_array,
                                           y=self.y_val_array,
                                           indices=self.val_indices,
                                           n=7,
                                           categorical_cols=self.cat_cols,
                                           smote_type=self.smote_type,
                                           sampling_strategy=self.sampling_strategy,
                                           ret_array=True,
                                           set_type='calib')
            self.X_val_array, self.y_val_array = Z, w
            self.X_val, self.y_val = Z, w
            self.val_indices = ii

        m = "Final number of markers:\n"
        m += f"    - training original plus synthetic markers: "
        m += f"{self.X_train_smote.shape[0]}\n"
        if self.calibration is not None:
            if self.augment_calibration:
                m += f"    - calibration markers plus synthetic markers: {self.X_val.shape[0]}\n"
            else:
                m += f"    - calibration markers: {self.X_val.shape[0]}\n"
        m += f"    - test markers: {self.X_test.shape[0]}\n"
        print(m)

        # ** STEP 5. Prepare unseen data for prediction
        a, b = self.prep_data_for_prediction()
        self.for_prediction_unscaled_df, self.for_prediction_unscaled = a, b

        return {
                # original unprocessed data
                "X_train": self.X_train,
                "y_train": self.y_train,
                "X_val": self.X_val,
                "y_val": self.y_val,
                "X_test": self.X_test,
                "y_test": self.y_test,
                # encoded and SMOTE balanced TRAIN data
                "X_train_smote": self.X_train_smote,
                "y_train_smote": self.y_train_smote,
                "train_smote_indices": self.train_smote_indices,
                # encoded but non-SMOTE balanced TEST data
                "X_val_array": self.X_val_array,  # encoded data (NO SMOTE balanced)
                "y_val_array": self.y_val_array,  # == self.y_val
                "val_indices": self.val_indices,
                "X_test_array": self.X_test_array,  # encoded data (NO SMOTE balanced)
                "y_test_array": self.y_test_array,  # == self.y_test
                "test_indices": self.test_indices,
                # encoded unseen data
                "for_prediction_unscaled": self.for_prediction_unscaled,
                "for_prediction_unscaled_df": self.for_prediction_unscaled_df,
                # reverse markers
                'markers_rev': {v: k for k, v in self.numeric_markers.items()},
                # columns
                'continuous_columns': self.continuous_v.columns.tolist(),
                'categorical_columns': self.cat_cols,
                'continuous_to_keep': self.continuous_to_keep,
                'feature_selection': self.feature_selection}


    @staticmethod
    def get_arrays_and_indices(X_df, y_df, X_indices):
        # subset df -> then convert df to array and update the index order
        # subset of X_df
        X_df_new = X_df[X_df.index.isin(X_indices)].copy(deep=True)
        X_array = X_df_new.to_numpy(np.float32)

        # subset of y_df
        y_df_new = y_df[y_df.index.isin(X_indices)].copy(deep=True)
        y_array = y_df_new.to_numpy(np.longlong)

        # update index order
        indices_in_order = X_df_new.index.tolist()

        return X_array, y_array, indices_in_order


    def scale_data(self):
        # Scale data
        # Train data: scale, fit, and transform
        # DECISION MADE:
        # Fit with the original encoded X_train_array to avoid possible
        # mismatches in data distributions as the real data distribution
        # might be different from that of smote data

        # Get indices of continuous columns
        if self.cat_cols:
            # Get all column names from the combined dataframe
            all_columns = self.continuous_v.columns.tolist() + self.cat_cols
            continuous_indices = [i for i, col in enumerate(all_columns)
                                  if col not in self.cat_cols]
            categorical_indices = [i for i, col in enumerate(all_columns)
                                   if col in self.cat_cols]
        else:
            continuous_indices = list(range(self.X_train_array.shape[1]))
            categorical_indices = []

        self.continuous_indices = continuous_indices
        self.categorical_indices = categorical_indices

        # fitting the scaler only on continuous columns of train
        self.scaler.fit(self.X_train_array[:, continuous_indices])

        # transform on SMOTE data
        self.X_train_smote_scaled = self.scale_array(self.X_train_smote)

        if self.calibration:
            # validation data: scale and transform
            self.X_val_scaled = self.scale_array(self.X_val_array)
        else:
            self.X_val_scaled = np.array([])

        # Test data: scale and transform
        self.X_test_scaled = self.scale_array(self.X_test_array)

        # Unseen data: scale data for prediction
        a, b = self.data_for_prediction()
        self.for_prediction_scaled_df, self.for_prediction_scaled = a, b

        return {
                # TRAIN encoded, smote and scaled data
                "X_train_smote_scaled": self.X_train_smote_scaled,
                "y_train_smote": self.y_train_smote,
                "train_smote_indices": self.train_smote_indices,
                # VALIDATION encoded, non-smote and scaled data
                "X_val_scaled": self.X_val_scaled,
                "y_val_array": self.y_val_array,  # == self.y_val
                "val_indices": self.val_indices,  # indices of y_val data
                # TEST encoded, non-smote and scaled data
                "X_test_scaled": self.X_test_scaled,
                "y_test_array": self.y_test_array,  # == self.y_test
                "test_indices": self.test_indices, # indices of y_test data
                # UNSEEN encoded and scaled data
                "for_prediction_scaled": self.for_prediction_scaled, # scaled array
                "for_prediction_scaled_df": self.for_prediction_scaled_df} # scaled df

    def tensor_prep(self,
                    X_train: np.ndarray,
                    y_train: np.ndarray,
                    X_val: np.ndarray,
                    y_val: np.ndarray,
                    X_test: np.ndarray,
                    y_test: np.ndarray,
                    for_prediction: np.ndarray
                    ) -> Dict[str, torch.Tensor]:

        tensors = {}

        # create dataset tensors
        if self.scaler is not None:
            x_keys = ["X_train_smote_scaled", "X_val_scaled",
                      "X_test_scaled", "for_prediction_scaled"]
            y_keys = ["y_train_smote_scaled", "y_val_scaled",
                      "y_test_scaled"]
        else:
            x_keys = ["X_train_smote", "X_val_array",
                      "X_test_array", "for_prediction_unscaled"]
            y_keys = ["y_train_smote", "y_val_array",
                      "y_test_array"]

        for i in zip(x_keys, [X_train, X_val, X_test, for_prediction]):
            key, data_value = i
            if data_value is not None:
                tensors[key] = torch.tensor(data_value, dtype=torch.float32).to(self.mydevice)
            else:
                tensors[key] = None

        for i in zip(y_keys, [y_train, y_val, y_test]):
            key, data_value = i
            if data_value is not None:
                if hasattr(data_value, 'values'):
                    # Pandas DataFrame/Series
                    tensor_data = data_value.values.ravel()
                else:
                    # Numpy array
                    tensor_data = data_value.ravel()
            else:
                tensor_data = None

            tensors[key] = torch.tensor(tensor_data, dtype=torch.float32).unsqueeze(1).to(
                            self.mydevice)
        return tensors

    def scale_array(self, array_to_scale):
        continuous_part = array_to_scale[:, self.continuous_indices]
        scaled_continuous = self.scaler.transform(continuous_part)

        if self.categorical_indices:
            categorical_part = array_to_scale[:, self.categorical_indices]
            # Reconstruct the full array maintaining original column order
            scaled_array = np.zeros_like(array_to_scale)
            scaled_array[:, self.continuous_indices] = scaled_continuous
            scaled_array[:, self.categorical_indices] = categorical_part
            return scaled_array
        else:
            return scaled_continuous

    def weighted_tensor(self):
        print("placeholder for yet uncoded weighted tensor")


    def synthetic_data(self, x, y, indices, n,
                       categorical_cols, smote_type,
                       sampling_strategy,
                       set_type,
                       ret_array=False):
        # reinitialize np seed
        np.random.seed(self.random_seed)
        print(f'Smote sampling strategy: {sampling_strategy}')
        # Create mapping from row hash to actual index name
        original_hashes = {tuple(row): indices[i] for i, row in enumerate(x)}

        # use smaller k_neighbors to avoid overly similar synthetic samples
        unique_classes, class_counts = np.unique(y, return_counts=True)
        min_class_size = min(class_counts)
        optimal_k = max(1, min(n, min_class_size - 1))

        # sampling strategy with target ratios:

        if sampling_strategy == 'keep ratio':
            sampling_dic = dict(zip(unique_classes, class_counts))
            sampling = {k: v*2 for k, v in sampling_dic.items()}
        else:
            sampling = sampling_strategy

        m = f"Using k_neighbors={optimal_k} for synthetic samples as "
        m+= f"smallest class size is {min_class_size}"
        print(m)
        if min_class_size < 3:
            print("The smallest class is too small for SMOTE."
                  "Size should be at least 3.\nExiting program...")
            sys.exit(1)
        #
        if categorical_cols:
            print('Method: SMOTENC')
            categorical_idxs = [list(self.train_val_test_set_markers).index(col)
                                for col in categorical_cols
                                if col in self.train_val_test_set_markers.columns]
            smote = SMOTENC(categorical_features=categorical_idxs,
                            k_neighbors=optimal_k,
                            random_state=self.random_seed,
                            sampling_strategy=sampling)
        else:
            if smote_type == 'BorderlineSmote':
                print('Method: BorderlineSMOTE')
                smote = BorderlineSMOTE(k_neighbors=optimal_k,
                                        random_state=self.random_seed,
                                        sampling_strategy=sampling)
            else: # Smote
                print('Method: SMOTE')
                smote = SMOTE(random_state=self.random_seed,
                              k_neighbors=optimal_k,
                              sampling_strategy=sampling)
        try:
            X_smote, y_smote = smote.fit_resample(x, y)

            y_smote_indices, indices_dic =  self.smote_indices(X_smote=X_smote,
                                                               set_type=set_type,
                                                               original_order=original_hashes)

        except ValueError as e:
               m = f"Error during SMOTE: {e}\n"
               m += f"x.shape: {x.shape}\n"
               m += f"y.shape: {y.shape}\n"
               print(m)
               sys.exit(1)
        if ret_array:
            return X_smote, y_smote, y_smote_indices
        else:
            cont_cols = self.continuous_v.columns.to_list()
            cont_n_cat = cont_cols + categorical_cols
            X_smote_df = pd.DataFrame(X_smote, columns=cont_n_cat)
            y_smote_df = pd.DataFrame(y_smote, columns=[self.target_column])
            return X_smote_df, y_smote_df, y_smote_indices


    @staticmethod
    def smote_indices(X_smote, original_order, set_type):
        X_smote_indices = []
        X_smote_indices_dic = {}

        count = -1
        for i, sample in enumerate(X_smote):
            sample_hash = tuple(sample)

            if sample_hash in original_order:
                # Original sample
                orig_accession = original_order[sample_hash]
                X_smote_indices_dic[orig_accession] = sample
                X_smote_indices.append(orig_accession)
            else:
                count += 1
                # Synthetic sample
                accession = f"SM-{set_type}-{count}"
                X_smote_indices_dic[accession] = sample
                X_smote_indices.append(accession)
        return X_smote_indices, X_smote_indices_dic


    def encode_post_split(self, cat_cols, train_indices=None):
        """
        OneHotEncoder on training data. encoding applied to test data.
        """

        # Split into continuous and categorical parts
        if cat_cols is not None:
            cont_df = self.wdf[self.continuous_v.columns.tolist()].copy()
            cat_df = self.wdf.drop(self.continuous_v.columns.tolist(), axis=1).copy()
        else:
            cont_df = self.wdf.copy()
            cat_df = pd.DataFrame()

        if train_indices is not None and cat_cols:
            # Get training data for fitting the encoder
            train_cat_data = cat_df.loc[cat_df.index.intersection(train_indices)]

            if train_cat_data.empty:
                raise ValueError("No training data found for categorical encoding")

            # Initialize OneHotEncoder
            self.categorical_encoder = OneHotEncoder(
                    drop=None,  # Keep all categories
                    sparse_output=False,  # Return dense array
                    handle_unknown='ignore')  # Ignore unseen categories in non-train data

            # Fit encoder on TRAINING categorical data only
            self.categorical_encoder.fit(train_cat_data[cat_cols])
            self.categorical_columns = cat_cols.copy()

            # Transform ALL data using the fitted encoder
            encoded_array = self.categorical_encoder.transform(cat_df[cat_cols])

            # Column names
            self.categorical_feature_names = (self.categorical_encoder
                                              .get_feature_names_out(cat_cols))
            # Create DataFrame with encoded features
            encoded_cat_df = pd.DataFrame(encoded_array,
                                          columns=self.categorical_feature_names,
                                          index=cat_df.index).astype(int)

            # Keep non-categorical columns and add encoded categorical columns
            non_cat_cols = [col for col in cat_df.columns if col not in cat_cols]
            if non_cat_cols:
                non_cat_df = cat_df[non_cat_cols]
                tmp_encoded = pd.concat([non_cat_df, encoded_cat_df], axis=1)
            else:
                tmp_encoded = encoded_cat_df

            m = f"OneHotEncoder created {len(self.categorical_feature_names)} "
            m += f"categorical features\n"
            m += "Categorical encoder stored for prediction data"
            print(m)
            # Merge continuous and encoded categorical data
            self.df_encoded = pd.merge(cont_df, tmp_encoded,
                                       left_index=True,
                                       right_index=True,
                                       how='left')
            # consolidate main and markers dfs:
            df_w_markers = pd.merge(self.df_encoded,
                                    self.markers,
                                    left_index=True,
                                    right_index=True,
                                    how='left')
            return df_w_markers
        else:
            # No encoding needed
            self.categorical_encoder = None
            self.categorical_columns = []
            self.categorical_feature_names = []

            if not cat_cols:
                tmp_encoded = cont_df
                df_w_markers = pd.merge(tmp_encoded,
                                        self.markers,
                                        left_index=True,
                                        right_index=True,
                                        how='left')
                return df_w_markers
            else:
                raise SystemExit("Training data encoding preparation failed")


    def miniprep(self, pre_encoded_df):
        wdf = pre_encoded_df.copy(deep=True)
        X_train_0 = wdf[wdf.index.isin(self.train_indices)]
        X_test_0 = wdf[wdf.index.isin(self.test_indices)]
        # copy target colum to separate dataframes
        y_train = X_train_0[self.target_column].copy(deep=True)
        y_test = X_test_0[self.target_column].copy(deep=True)

        # remove target colum from main dataframes
        X_train_final = X_train_0.drop(columns=[self.target_column]).copy(deep=True)
        X_test_final = X_test_0.drop(columns=[self.target_column]).copy(deep=True)
        return X_train_final, y_train, X_test_final, y_test


    def encode_prediction_data(self, prediction_df):
        """
        Apply the same categorical encoding to prediction data using the stored encoder.
        """
        if self.categorical_encoder is None:
            if self.verbose:
                m = "No categorical encoder found - returning original data"
                print(m)
            return prediction_df.copy()

        # Split into continuous and categorical parts
        cont_cols = self.continuous_v.columns.tolist()
        cont_df = prediction_df[cont_cols].copy() if cont_cols else (
                               pd.DataFrame(index=prediction_df.index))

        # Get categorical data
        cat_df = prediction_df.drop(cont_cols, axis=1).copy() if (
            cont_cols) else prediction_df.copy()

        # Check if categorical columns exist in prediction data
        missing_cat_cols = [col for col in self.categorical_columns
                            if col not in cat_df.columns]
        if missing_cat_cols:
            raise ValueError(f"Missing categorical columns "
                             f"in prediction data: {missing_cat_cols}")

        # Transform categorical data using the stored encoder
        try:
            encoded_array = self.categorical_encoder.transform(
                                 cat_df[self.categorical_columns])

            # Create DataFrame with encoded features
            encoded_cat_df = pd.DataFrame(encoded_array,
                                          columns=self.categorical_feature_names,
                                          index=cat_df.index).astype(int)

            # Keep non-categorical columns
            non_cat_cols = [col for col in cat_df.columns
                            if col not in self.categorical_columns]
            if non_cat_cols:
                non_cat_df = cat_df[non_cat_cols]
                encoded_df = pd.concat([cont_df,
                                             non_cat_df,
                                             encoded_cat_df], axis=1)
            else:
                encoded_df = pd.concat([cont_df, encoded_cat_df],
                                       axis=1)
            if self.verbose:
                m = f"Encoded {prediction_df.shape[0]} prediction "
                m += f"samples using stored encoder"
                print(m)
            return encoded_df

        except Exception as e:
            raise ValueError(f"Error encoding prediction data: {e}")


    def prep_data_for_prediction(self):
        # Get raw prediction data and remove all info for markers
        raw_prediction_data = self.df[~self.df.index.isin(
                                      self.markers_accessions)].copy(deep=True)

        # Apply categorical encoding using the stored encoder
        for_prediction_unscaled_df = self.encode_prediction_data(raw_prediction_data)

        for_prediction_unscaled = for_prediction_unscaled_df.to_numpy()

        # drop target colum
        if self.target_column in for_prediction_unscaled_df.columns:
            for_prediction_unscaled_df = for_prediction_unscaled_df.drop(self.target_column, axis=1)

        return for_prediction_unscaled_df,for_prediction_unscaled

    def data_for_prediction(self):

        # Apply categorical encoding using the stored encoder
        # Debug: Check feature counts
        if self.debug or self.verbose:
            m = (f"Training features expected by scaler:"
                 f" {self.scaler.n_features_in_}\n")
            m += (f"Prediction features available: "
                  f"{self.for_prediction_unscaled.shape[1]}\n")
            m += f"Feature names: {list(
                self.for_prediction_unscaled.columns)}\n"
            print(m)

        # Ensure feature count matches what scaler expects
        if hasattr(self.scaler, 'n_features_in_'):
            expected_features = self.scaler.n_features_in_
        elif hasattr(self.scaler, 'scale_'):
            expected_features = len(self.scaler.scale_)
        else:
            expected_features = getattr(
                self.scaler, 'center_', []).shape[0] if (
                hasattr(self.scaler, 'center_')) else 0

        if self.for_prediction_unscaled_df.shape[1] != expected_features:
            SystemExit(f"Feature count mismatch! Prediction data has "
                       f"{self.for_prediction_unscaled_df.shape[1]} features, "
                       f"but scaler expects {expected_features} features. "
                       f"This suggests target encoding or feature "
                       f"processing differs between training and prediction.")

        # convert to array and apply scaling
        array_to_predict = self.for_prediction_unscaled_df.to_numpy()
        for_prediction_scaled = self.scale_array(array_to_predict)

        # create scaled dataframe keeping unscaled columns and index names
        for_prediction_scaled_df = pd.DataFrame(for_prediction_scaled,
                                       columns=self.for_prediction_unscaled_df.columns,
                                       index=self.for_prediction_unscaled_df.index)

        return for_prediction_scaled_df, for_prediction_scaled


# -------------------------------------------------------------------------- #


def new_markers(markers_df,
                marker_col,
                predicted_df,
                original_marker_threshold,
                new_marker_threshold):

    # keep columns of interest
    subset = predicted_df.loc[:, ['Best prediction prob',
                                  'prediction']].copy(deep=True)
    # original markers selection
    markers = markers_df[markers_df[marker_col] != 'unknown'].copy(deep=True)
    mdf = subset[subset.index.isin(markers.Accession)]
    nmdf = mdf[mdf['Best prediction prob'] >= original_marker_threshold]
    nmdf.reset_index(inplace=True)

    print(f'{'='*60}')
    print('Original markers retained for second prediction round:')
    print(f'    Total markers in first round: {markers.shape[0]}')
    print(f'    Retained markers (threshold >= {original_marker_threshold}): '
          f'{nmdf.shape[0]}')

    # newly classified entries that qualify as markers
    npred_df = subset[~subset.index.isin(markers.Accession)]
    new_markers = npred_df[npred_df['Best prediction prob'] >=
                           new_marker_threshold]
    new_markers.reset_index(inplace=True)

    qualifiying_accs = new_markers.shape[0]
    if qualifiying_accs > 0:
        m = (f"New qualifying markers (threshold >="
             f"{new_marker_threshold}): {qualifiying_accs}")
        print(f'{m}\n{'=' * 60}')
        # concat dfs
        df = pd.concat([nmdf, new_markers])
        df.rename(columns={'prediction': marker_col}, inplace=True)
        all_markers = df.loc[:, ['Accession', marker_col]]

        # get all accessions
        accessions = pd.DataFrame(markers_df.Accession.to_list(),
                                  columns=['Accession'])
        merged = pd.merge(accessions, all_markers, on='Accession', how='left')
        merged[marker_col] = merged[marker_col].fillna('unknown')
        return merged
    else:
        return None

def match_arrays_with_indices(df_columns, xy_indices, x_array, y_array,
                              proba_array, markers_map):
    df = pd.DataFrame(x_array, index=xy_indices, columns=df_columns)
    prob_array = pd.DataFrame(proba_array, index=xy_indices)
    prob_array.rename(columns=markers_map, inplace=True)
    df['Best prediction prob'] = prob_array.max(axis=1)
    df['prediction'] = prob_array.idxmax(axis=1)
    df['marker'] = y_array
    df['marker'] = df['marker'].map(markers_map)
    merged = pd.merge(df, prob_array, left_index=True,
                      right_index=True, how='outer')
    merged.index.name = 'Accession'
    return merged


def predictions_df(odf, probs, preds, markers_map, thresholds):
    # reverse dictionary for mapping back classes
    # df for probabilities by accession
    df_prob = pd.DataFrame(probs, index=odf.index)
    df_prob.rename(columns=markers_map, inplace=True)
    df_prob['Best prediction prob'] = df_prob.max(axis=1)
    # df for predicted classes by accession
    df_pred = pd.DataFrame(preds, index=odf.index,
                           columns=['tmp prediction'])
    df_pred['tmp prediction'] = df_pred['tmp prediction'].map(markers_map)

    # merge probabilities with predictions
    mydf = pd.merge(df_prob, df_pred, left_index=True,
                    right_index=True, how='outer')
    #
    mydf['prediction'] = np.where(mydf['Best prediction prob'] >=
                                  mydf['tmp prediction'].map(thresholds),
                                  mydf['tmp prediction'], 'unknown')
    mydf.drop(columns=['tmp prediction'], inplace=True)
    mydf['marker'] = 'unknown'
    mydf.to_csv('Predictions_for_unseen_data.tsv', sep='\t', index=True)
    merged = pd.merge(odf, mydf, left_index=True, right_index=True, how='inner')
    merged.index.name = 'Accession'
    return merged


def my_report(y_true, y_pred, y_prob,
              markers_map, model_name, dataset_name):

    report_imb = classification_report_imbalanced(y_true=y_true,
                                                  y_pred=y_pred,
                                                  output_dict=True,
                                                  zero_division=0)
    class_data = {k: v for k, v in report_imb.items()
                  if isinstance(v, dict) and k.isdigit()}

    report_df = pd.DataFrame.from_dict(class_data, orient='index')
    if report_df.columns[0] == '' or pd.isna(report_df.columns[0]):
        report_df.rename(columns={report_df.columns[0]: 'Class'})

    report_df.reset_index(inplace=True)
    report_df['index'] = report_df['index'].astype(int)
    colnames = {'index': 'Class', 'pre': 'Precision',
                'rec': 'Recall', 'spe': 'Specificity',
                'f1': 'F1-score', 'geo': 'Geometric-mean',
                'iba': 'Index of balanced accuracy',
                'sup': 'Support'}
    report_df.rename(columns=colnames, inplace=True)

    report_df['Class'] = report_df['Class'].map(markers_map)
    numeric_cols = [col for col in report_df.columns if col != 'Class']
    agg_dict = {col: 'mean' for col in numeric_cols[:-1]}
    agg_dict[report_df.columns[-1]] = 'sum'
    report_df.loc['avg / total'] = report_df[numeric_cols].agg(agg_dict)
    report_df.loc['avg / total', 'Class'] = 'avg / total'
    report_df.to_csv(f"F1-Scores_report.{model_name}."
                     f"{dataset_name}.tsv",
                     sep="\t", index=False)

    # confusion matrix
    plot_multiclass_confusion_matrix(y_true=y_true,
                                     y_pred=y_pred,
                                     markers_map=markers_map,
                                     normalize=True,
                                     model_name=model_name,
                                     dataset_name=dataset_name)

    # multiclass reliability diagrams
    plot_multiclass_calibration_curve(y_true=y_true,
                                      y_prob=y_prob,
                                      markers_map=markers_map,
                                      model_name=model_name,
                                      dataset_name=dataset_name,
                                      n_bins=10)
    return report_df


def classification_report_with_mapping(y_true, y_pred, markers_dict, report_name):
    """
    Generate a classification report with proper label mapping using a dictionary of markers
    """
    # make sure target names are ordered accordingly to labels
    unique_labels = sorted(set(y_true) | set(y_pred))
    target_names = [markers_dict[label] for label in unique_labels]
    # Generate classification report
    report = classification_report(y_true, y_pred,
                                   target_names=target_names,
                                   output_dict=True,
                                   zero_division=0)

    # Convert to DataFrame for better formatting
    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(f"{report_name}_classification_report.csv")
    return df_report


def plot_multiclass_confusion_matrix(y_true, y_pred,
                                     markers_map, normalize,
                                     model_name, dataset_name):
    if normalize:
        cf_matrix = confusion_matrix(y_true, y_pred, normalize='true')
        title = (f'Normalized_Confusion_Matrix.{model_name}.'
                 f'{dataset_name}')

    else:
        cf_matrix = confusion_matrix(y_true, y_pred)
        title = f'Confusion_Matrix.{model_name}.{dataset_name}'


    df_cm = pd.DataFrame(cf_matrix)
    df_cm.rename(columns=markers_map, inplace=True)
    df_cm.index = df_cm.columns.tolist()
    df_cm.index.name = 'True (rows)/Predicted (columns)'
    df_cm.to_csv(f"{title}.tsv", sep='\t', index=True)

    # plot
    n_classes = cf_matrix.shape[0]
    size = min(12, max(6, n_classes * 0.6))
    figsize = (size, size)
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(cf_matrix, interpolation='nearest',
                   cmap='Blues', aspect='equal')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    tick_marks = np.arange(n_classes)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)

    label_fontsize = max(6, min(10, 120 // n_classes))
    ax.set_xticklabels(df_cm.columns.tolist(), rotation=90, fontsize=label_fontsize)
    ax.set_yticklabels(df_cm.columns.tolist(), fontsize=label_fontsize)

    text_fontsize = max(4, min(8, 100 // n_classes))
    thresh = cf_matrix.max() / 2.

    for i in range(n_classes):
        for j in range(n_classes):
            if normalize:
                text = f'{cf_matrix[i, j]:.1f}' if cf_matrix[i, j] >= 0.1 else ''
            else:
                text = str(cf_matrix[i, j]) if cf_matrix[i, j] > 0 else ''

            if text:
                ax.text(j, i, text,
                        ha="center", va="center",
                        color="white" if cf_matrix[i, j] > thresh else "black",
                        fontsize=text_fontsize)

    # Grid lines
    ax.set_xticks(np.arange(n_classes + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_classes + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=0.35)
    ax.tick_params(which="minor", size=0)

    ax.set_xlabel('Predicted label', fontsize=10)
    ax.set_ylabel('True label', fontsize=10)
    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(f"{title}.svg", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    return None

def create_dir(dirname, outname):
    cwd = os.getcwd()
    dir = os.path.join(cwd, f'{dirname}_{outname}')
    if not os.path.isdir(dir):
        os.makedirs(dir)
    else:
        print('Directory exists')
    return dir


def cross_validation_strategy(y_train, random_seed):
    unique_classes, class_counts = np.unique(y_train,
                                             return_counts=True)
    min_class_size = min(class_counts)

    if min_class_size >= 15:
        cv_strategy = RepeatedStratifiedKFold(n_splits=5,
                                              n_repeats=3,
                                              random_state=random_seed)
    elif min_class_size >= 3:
        cv_strategy = StratifiedKFold(n_splits=3,
                                      random_state=random_seed,
                                      shuffle=True)
    else:
        cv_strategy = StratifiedKFold(n_splits=2,
                                      random_state=random_seed,
                                      shuffle=True)
    return cv_strategy


def plot_multiclass_calibration_curve(y_true, y_prob, markers_map,
                                      model_name, dataset_name, n_bins=10):

    n_classes = len(markers_map)
    # Create figure with subplots
    fig_size = min(15, max(8, n_classes * 2))
    cols = min(5, n_classes)
    rows = (n_classes + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(fig_size, rows * 5))
    if n_classes == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    # Plot calibration curve for each class
    for class_idx, class_name in markers_map.items():
        # Create binary problem for this class
        y_binary = (y_true == class_idx).astype(int)
        y_prob_class = y_prob[:, class_idx]

        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_binary, y_prob_class, n_bins=n_bins)

        # Plot on corresponding subplot
        ax = axes[class_idx]

        # Plot perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')

        # Plot model calibration (if calibration was not requested model is uncalibrated)
        ax.plot(mean_predicted_value, fraction_of_positives,
                marker='o', linewidth=2, label=f'{class_name} calibration')

        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(f'Calibration Curve: {class_name}')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                  ncol=2, fontsize='small')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    # Hide unused subplots
    for idx in range(n_classes, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(f'Multiclass Calibration Curves - {model_name} - {dataset_name}',
                 fontsize=14, y=0.98)
    plt.tight_layout(rect=(0, 0.05, 1, 0.95))

    # Save the plot
    filename = f"Calibration_Curves.{model_name}.{dataset_name}.svg"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    return None


# ------------------


