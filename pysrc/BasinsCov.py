#!/user/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import scipy.linalg as la
from pysrc.TSCL import TSCL_model
import pandas as pd



class BasinCovariance:
    def __init__(self, n, m, Sigma_X, Sigma_Y, Sigma_XY, ensure_pd_method="higham"):
        """
        Initialize the BasinCovariance class. Used to calculate the covariance between two basins
        :param n: The number of grid points in basin 1
        :param m: Number of grid points in basin 2
        :param Sigma_X: The covariance matrix of basin 1
        :param Sigma_Y: covariance matrix of basin 2
        :param Sigma_XY: The covariance matrix between basin 1 and basin 2
        :param epsilon: Ensure the matrix is positive definite by increasing epsilon
        """
        self.n = n
        self.m = m
        self.Sigma_X = Sigma_X
        self.Sigma_Y = Sigma_Y
        self.Sigma_XY = Sigma_XY
        self.Sigma = self.ensure_positive_definite(method=ensure_pd_method)

    def ensure_positive_definite(self, method="jitter", tol=1e-6):
        """
        Ensures that a covariance matrix is Positive Definite (PD).

        Args:
            matrix (np.array): The input covariance matrix (must be symmetric).
            method (str): Method to fix the matrix.
                - 'jitter': Adds the minimal necessary noise to the diagonal.
                            (Fastest, alters variance slightly).
                - 'clip':   Clips negative eigenvalues to a small positive number.
                            (Preserves structure better than jitter, changes variance).
                - 'higham': Uses Higham's Nearest Correlation Matrix algorithm.
                            (Slowest, strictly preserves diagonal variance).
            tol (float): Tolerance value (epsilon) to ensure strict positive definiteness.

        Returns:
            np.array: The fixed, positive definite covariance matrix.
        """
        matrix = np.block([
            [self.Sigma_X, self.Sigma_XY],
            [self.Sigma_XY.T, self.Sigma_Y]
        ])

        matrix = TSCL_model().ensure_pd(matrix=matrix, method=method, tol=tol)

        return matrix


    def sample_noise(self, G):
        """
        Generate noise variable samples using Cholesky decomposition and standard normal distribution samples.
        :param G: The number of samples to be generated
        :return: Noise variable sample
        """
        try:
            # Try using Cholesky decomposition
            F = la.cholesky(self.Sigma, lower=True)
        except np.linalg.LinAlgError:

            print("Cholesky failed, as the matrix is not positive definite.")


        # Generate standard normal distribution samples
        epsilon = np.random.normal(0, 1, (G, self.n + self.m))

        # Convert to the required noise variable
        Z = np.dot(epsilon, F.T)

        # Split the noisy samples into basin 1 and basin 2
        Z_basin1 = Z[:, :self.n]
        Z_basin2 = Z[:, self.n:]


        return Z_basin1, Z_basin2

    def compute_basin_avg(self, Z_basin1, Z_basin2):
        """
        Calculate the watershed averages S1 and S2 for each sample.
        :param Z_basin1: Noise samples from basin 1
        :param Z_basin2: Noise samples of basin 2
        :return: watershed averages S1 and S2
        """
        S1 = np.mean(Z_basin1, axis=1)
        S2 = np.mean(Z_basin2, axis=1)

        return S1, S2

    def estimate_covariance(self, G):
        """
        Estimate the covariance between watershed averages using the Monte Carlo method.

        :param G: number of samples
        :param L: Total number of samples
        :return: Estimated covariance
        """
        # Generate noise samples
        Z_basin1, Z_basin2 = self.sample_noise(G)

        # Calculate the watershed average for each sample
        S1, S2 = self.compute_basin_avg(Z_basin1, Z_basin2)

        # Calculate sample mean
        S1_bar = np.mean(S1)
        S2_bar = np.mean(S2)

        # Calculate sample covariance
        cov_matrix = np.cov(S1, S2)
        cov_est = cov_matrix[0, 1]
        corr_est = np.corrcoef(S1, S2)[0, 1]

        return cov_est, corr_est

class single_BasinCovariance:
    def __init__(self, n, Sigma_X, ensure_pd_method="higham"):
        """
        Initialize the BasinCovariance class. Used to calculate the variance of a single basin

        :param n: The number of grid points in basin 1
        :param Sigma_X: covariance matrix of basin 1
        :ensure_pd_method: Ensure matrix is positive definite
        """
        self.n = n
        self.Sigma_X = Sigma_X
        self.Sigma = self.ensure_positive_definite(method=ensure_pd_method)

    def ensure_positive_definite(self, method="jitter", tol=1e-6):
        """
        Ensures that a covariance matrix is Positive Definite (PD).

        Args:
            matrix (np.array): The input covariance matrix (must be symmetric).
            method (str): Method to fix the matrix.
                - 'jitter': Adds the minimal necessary noise to the diagonal.
                            (Fastest, alters variance slightly).
                - 'clip':   Clips negative eigenvalues to a small positive number.
                            (Preserves structure better than jitter, changes variance).
                - 'higham': Uses Higham's Nearest Correlation Matrix algorithm.
                            (Slowest, strictly preserves diagonal variance).
            tol (float): Tolerance value (epsilon) to ensure strict positive definiteness.

        Returns:
            np.array: The fixed, positive definite covariance matrix.
        """
        matrix =self.Sigma_X

        matrix = TSCL_model().ensure_pd(matrix=matrix, method=method, tol=tol)

        return matrix

    def sample_noise(self, G):
        """
        Generate noise variable samples using Cholesky decomposition and standard normal distribution samples.

        :param G: The number of samples to be generated
        :return: Noise variable sample

        """
        try:
            # Try using Cholesky decomposition
            F = la.cholesky(self.Sigma, lower=True)
        except np.linalg.LinAlgError:

            print("Cholesky failed, as the matrix is not positive definite.")


        # Generate standard normal distribution samples
        epsilon = np.random.normal(0, 1, (G, self.n))

        # Convert to the required noise variable
        Z = np.dot(epsilon, F.T)

        # Split the noisy samples into basin 1 and basin 2
        Z_basin1 = Z[:, :self.n]

        return Z_basin1

    def compute_basin_avg(self, Z_basin1):
        """
        Calculate the watershed average values S1 and S2 for each sample.

        :param Z_basin1: Noise samples of basin 1
        :return: Mean values of the watershed S1 and S2
        """
        S1 = np.mean(Z_basin1, axis=1)

        return S1

    def estimate_covariance(self, G):
        """
        Estimate the covariance between basin averages using the Monte Carlo method.

        :param G: Number of samples
        :param L: Total number of samples
        :return: Estimated covariance
        """
        # Generate noise samples
        Z_basin1 = self.sample_noise(G)

        # Calculate the basin average for each sample
        S1= self.compute_basin_avg(Z_basin1)


        # Calculate sample covariance
        cov_est = np.cov(S1)
        if cov_est<0:
            print("计算的样本协方差小于0")
        corr_est = 1

        return cov_est, corr_est


def generate_specific_basin_pairs(basin1, basin2, output_file=None):
    """
    Generate 1-1, 1-2, and 2-2 coordinate pair data based on two input basin datasets.

    Parameters:
    basin1 (pd.DataFrame): DataFrame containing coordinates for Basin 1, must include 'Latitude' and 'Longitude' columns.
    basin2 (pd.DataFrame): DataFrame containing coordinates for Basin 2, must include 'Latitude' and 'Longitude' columns.
    output_file (str): (Optional) File path to save the resulting CSV.

    Returns:
    pd.DataFrame: DataFrame containing all the generated pair results.
    """

    # 1. Extract required columns and sort by coordinates to ensure stable and predictable results
    pts_1 = basin1[['Latitude', 'Longitude']].sort_values(['Latitude', 'Longitude'])
    pts_2 = basin2[['Latitude', 'Longitude']].sort_values(['Latitude', 'Longitude'])

    # Define a helper function specifically for cross-pairing and labeling
    def make_cross_block(df_A, df_B, label):
        # Generate Cartesian product
        block = df_A.merge(df_B, how='cross', suffixes=('_Row', '_Col'))
        block['PairLabel'] = label
        # Extract and arrange the 5 required columns
        return block[[
            'Latitude_Row', 'Longitude_Row',
            'Latitude_Col', 'Longitude_Col',
            'PairLabel'
        ]]

    all_blocks = []

    # 2. Generate the three types of pairing blocks sequentially
    print(f"Generating 1-1 pairs: {len(pts_1)} x {len(pts_1)} = {len(pts_1) ** 2} rows")
    all_blocks.append(make_cross_block(pts_1, pts_1, '1-1'))

    print(f"Generating 1-2 pairs: {len(pts_1)} x {len(pts_2)} = {len(pts_1) * len(pts_2)} rows")
    all_blocks.append(make_cross_block(pts_1, pts_2, '1-2'))

    print(f"Generating 2-2 pairs: {len(pts_2)} x {len(pts_2)} = {len(pts_2) ** 2} rows")
    all_blocks.append(make_cross_block(pts_2, pts_2, '2-2'))

    # 3. Concatenate all data blocks
    final_df = pd.concat(all_blocks, ignore_index=True)

    # Rename columns to match the original code conventions
    final_df.columns = ['lat 1', 'lon 1', 'lat 2', 'lon 2', 'Basin_Pair']

    # 4. Save to CSV if an output file path is provided
    if output_file:
        final_df.to_csv(output_file, index=False, float_format='%.1f')
        print(f"\nSuccess! Saved a total of {len(final_df)} pairs to {output_file}")

    return final_df


def generate_single_basin_pairs(basin, basin_id=1, output_file=None):
    """
    Generate self-paired coordinate data for a single basin (e.g., 1-1).

    Parameters:
    basin (pd.DataFrame): DataFrame containing coordinates, must include 'Latitude' and 'Longitude' columns.
    basin_id (int or str): The identifier for this basin, used to generate the label (default is 1).
    output_file (str): (Optional) File path to save the resulting CSV.

    Returns:
    pd.DataFrame: DataFrame containing the paired results.
    """

    # 1. Extract required columns and sort by coordinates
    pts = basin[['Latitude', 'Longitude']].sort_values(['Latitude', 'Longitude'])

    # 2. Generate Cartesian product (self-merge)
    print(f"Generating pairs: {len(pts)} x {len(pts)} = {len(pts) ** 2} rows")
    block = pts.merge(pts, how='cross', suffixes=('_Row', '_Col'))

    # 3. Apply the label
    label = f"{basin_id}-{basin_id}"
    block['PairLabel'] = label

    # 4. Extract and arrange the 5 required columns
    final_df = block[[
        'Latitude_Row', 'Longitude_Row',
        'Latitude_Col', 'Longitude_Col',
        'PairLabel'
    ]].copy()

    # Rename columns to match the standard format
    final_df.columns = ['lat 1', 'lon 1', 'lat 2', 'lon 2', 'Basin_Pair']

    # 5. Save to CSV if an output file path is provided
    if output_file:
        final_df.to_csv(output_file, index=False, float_format='%.1f')
        print(f"\nSuccess! Saved a total of {len(final_df)} pairs to {output_file}")

    return final_df


def est_sigle_bain(basin_coord, t):
    """
    Estimate the variance and correlation of a single basin
    """
    n = len(basin_coord)
    basin_unique = generate_single_basin_pairs(basin=basin_coord)
    basin_unique["months_since_start"] = t
    predict_basin = TSCL_model(data=basin_unique, outfile=None).feature_data().predict_H2O()

    Sx = predict_basin["covariance"].values.reshape(n, n)
    basin_cov = single_BasinCovariance(n, Sx)

    # Set Monte Carlo parameters
    final_G = 20000  # Convergent sampling number
    num_repeats = 50  # Number of repeated trials (recommended 30-50 times)

    print(f"Start calculation: Repeat {num_repeats} times under G={final_G}...")

    results_var = []

    for q in range(num_repeats):
        var, corr = basin_cov.estimate_covariance(G=final_G)
        results_var.append(var)
        if (q + 1) == num_repeats:
            print(f"{q + 1}/{num_repeats} trials have been completed")


    print("=====================================================")

    final_var_mean = np.mean(results_var)
    final_var_std = np.std(results_var)

    df_var_result = pd.DataFrame({
        "Var_Mean": final_var_mean,
        "Var_Std": final_var_std
    })

    print(f"The predicted covariance is: {final_var_mean}\n")
    print(f"The predicted standard deviation is: {final_var_std}\n")

    print("=====================================================")

    return df_var_result

def est_basin_pair(basin_coord1,basin_coord2,t):
    """
    Estimate the covariance and correlation between two basins
    """

    n = len(basin_coord1)
    m = len(basin_coord2)

    basin_unique = generate_specific_basin_pairs(basin1=basin_coord1,basin2=basin_coord2)
    basin_unique["months_since_start"] = t
    predict_basin = TSCL_model(data=basin_unique, outfile=None).feature_data().predict_H2O()
    predict_basin["Basin_Pair"] = basin_unique["Basin_Pair"]

    Sx = predict_basin[predict_basin["Basin_Pair"] == "1-1"]["covariance"].values.reshape(n, n)
    Sy = predict_basin[predict_basin["Basin_Pair"] == "2-2"]["covariance"].values.reshape(m, m)
    Sxy = predict_basin[predict_basin["Basin_Pair"] == "1-2"]["covariance"].values.reshape(n, m)
    basin_cov = BasinCovariance(n, m, Sx, Sy, Sxy)

    # Set Monte Carlo parameters
    final_G = 20000  # Convergent sampling number
    num_repeats = 50  # Number of repeated trials (recommended 30-50 times)

    print(f"Start calculation: Repeat {num_repeats} times under G={final_G}...")

    results_cov = []
    results_corr = []

    for q in range(num_repeats):
        cov, corr = basin_cov.estimate_covariance(G=final_G)
        results_cov.append(cov)
        results_corr.append(corr)
        # if (q + 1) % 10 == 0:
        if (q + 1) == 50:
            print(f"{q + 1}/{num_repeats} trials have been completed")

    final_corr_mean = np.mean(results_corr)
    final_corr_std = np.std(results_corr)

    df_corr_result = pd.DataFrame({
        "Corr_Mean": final_corr_mean,
        "Corr_Std": final_corr_std
    })



    final_cov_mean = np.mean(results_cov)
    final_cov_std = np.std(results_cov)

    df_cov_result = pd.DataFrame({
        "Cov_Mean": final_cov_mean,
        "Cov_Std": final_cov_std
    })

    print(f"The predicted covariance is: {final_cov_mean}\n")
    print(f"The predicted standard deviation is: {final_cov_std}")

    print("=====================================================")

    return df_corr_result, df_cov_result






if __name__ == "__main__":


    pass




