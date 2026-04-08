#!/user/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import h2o
import scipy.linalg as lin
import warnings
from scipy.interpolate import interp1d, RegularGridInterpolator
class TSCL_model:

    def __init__(self, data=None, outfile=None):
        self.__inputdata = data
        self.__correlation = None
        self.__covariance =None
        self.__savefile = outfile



    @staticmethod
    def read_pca_data():
        loaded_pca = np.load("../model/Variance/pca_data.npy", allow_pickle=True).item()

        pcs = loaded_pca['pcs']
        eof = loaded_pca['eof']
        evr = loaded_pca['pca_EVR']
        mean = loaded_pca['pca_mean']

        return pcs, eof, evr, mean

    @staticmethod
    def read_raw_data():

        raw_data = pd.read_pickle('../model/Variance/raw_data.pkl')

        return raw_data

    # def PCAtoVariance(self, lat, lon, months_since_start):
    #     """
    #     Reconstructing Variance from the PCA Model
    #     """
    #     pcs, eof, pca_EVR, pca_mean = self.read_pca_data()
    #
    #     time_idx = (months_since_start - 1).astype(int)
    #     grid_index = (120 * ((lat - 1.5) / 3 + 30) + ((lon - 1.5) / 3 + 60)).astype(int)
    #
    #     """Note: If the reconstructed variance is negative, take its as zero."""
    #     var = []
    #     for i in range(len(time_idx)):
    #         var.append(pcs.T[time_idx[i], :] @ eof[:, grid_index[i]] + pca_mean[grid_index[i]])
    #
    #     var = np.array(var)
    #
    #     var[var < 0] = 0
    #
    #     return var

    def PCAtoVariance(self, lats, lons, months_since_start):
        """
        Batch processing for interpolated variance reconstruction.
        Inputs `lats`, `lons`, `months_since_start` must be 1D NumPy arrays of the same length.
        """
        # Ensure inputs are NumPy arrays
        lats = np.asarray(lats)
        lons = np.asarray(lons)
        months_since_start = np.asarray(months_since_start)

        pcs, eof, pca_EVR, pca_mean = self.read_pca_data()

        pcs = pcs.T

        # 1. Define coordinate grids (3-degree steps).
        # Added 0.1 to ensure the endpoint is included.
        lats_grid = np.arange(-88.5, 88.5 + 0.1, 3)
        lons_grid = np.arange(-178.5, 178.5 + 0.1, 3)

        # Grid dimensions (expected: 60x120)
        num_lats = len(lats_grid)
        num_lons = len(lons_grid)

        # 2. Batch 1D time interpolation for PCs
        # pc_t shape will be (N, K), where K is the number of PCs
        time_grid = np.arange(pcs.shape[0])
        interp_func_pc = interp1d(time_grid, pcs, axis=0, kind='linear')
        pc_t = interp_func_pc(months_since_start - 1)

        # 3. Batch 2D spatial interpolation for EOFs and Mean
        # Reshape to (K, lat, lon). Ensure the order matches your data generation ('C' or 'F').
        eof_2d = eof.reshape(-1, num_lats, num_lons)
        mean_2d = pca_mean.reshape(num_lats, num_lons)

        interp_func_eof = RegularGridInterpolator(
            (lats_grid, lons_grid), eof_2d.transpose(1, 2, 0), method="cubic",
            bounds_error=False, fill_value=None
        )
        interp_func_mean = RegularGridInterpolator(
            (lats_grid, lons_grid), mean_2d, method="cubic",
            bounds_error=False, fill_value=None
        )

        # Combine into (N, 2) coordinate pairs for batch querying
        query_points = np.column_stack((lats, lons))

        # eof_spatial shape: (N, K); mean_spatial shape: (N,)
        eof_spatial = interp_func_eof(query_points)
        mean_spatial = interp_func_mean(query_points)

        # 4. Batch reconstruct variance
        # Fast row-wise dot product using einsum
        var = np.einsum('ij,ij->i', pc_t, eof_spatial) + mean_spatial

        # Cap negative values to 1e-6 using array broadcasting
        var[var<0] = 1e-6

        return var

    @staticmethod
    def angular_distance_deg(lat1, lon1, lat2, lon2):
        """
        Calculate the spherical central angle distance between two points (in degrees) using the haversine formula:
          d = 2 * arcsin( sqrt( sin²(Δφ/2) + cosφ1·cosφ2·sin²(Δλ/2) ) )
        Input lat1, lon1, lat2, lon2 must be either scalars or broadcastable ndarrays of equal length.
        Returns a scalar or ndarray (in degrees).
        """
        # Forced conversion to a numpy array or scalar radian value
        a1 = np.radians(lat1)
        b1 = np.radians(lon1)
        a2 = np.radians(lat2)
        b2 = np.radians(lon2)

        da = a2 - a1
        db = b2 - b1
        h = np.sin(da / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(db / 2) ** 2
        return (2 * np.arcsin(np.sqrt(h))) * 180 / np.pi

    def feature_data(self):
        """
        Generate preprocessed input data from predata (pandas data type).
        Output: out (pandas data type)
            Column names:
            'lat 1', 'lon 1', 'lat 2', 'lon 2',
            'factor1', 'factor2', 'dist_deg',
            'months_since_start','month_sin1','month_cos1'
        Input：predata
            Column names:
            'lat 1', 'lon 1', 'lat 2', 'lon 2', 'months_since_start'
            note：'months_since_start'is calculated starting from March 2002. For example,
            if ‘months_since_start’ = 1, it represents April 2002.
        """
        df = self.__inputdata

        # Extract the current month's value (1..12) and assign a periodic code.
        m = df["months_since_start"].values
        month_sin = np.sin(2 * np.pi * (m / 10))
        month_cos = np.cos(2 * np.pi * (m / 10))

        df['factor1'] = self.PCAtoVariance(lat=df['lat 1'].values, lon=df['lon 1'].values, months_since_start=m)
        df['factor2'] = self.PCAtoVariance(lat=df['lat 2'].values, lon=df['lon 2'].values, months_since_start=m)
        df['dist_deg'] = self.angular_distance_deg(df['lat 1'], df['lon 1'], df['lat 2'], df['lon 2'])
        df['month_sin'] = month_sin
        df['month_cos'] = month_cos

        self.__inputdata = df[[
            'lat 1', 'lon 1', 'lat 2', 'lon 2',
            'factor1', 'factor2', 'dist_deg', 'months_since_start', 'month_sin', 'month_cos'
        ]].copy()

        return self

    def predict_H2O(self, Symmetry=True):
        """
        Predict results using the trained model
        """
        predata = self.__inputdata

        # Attempt to connect to a running local H2O instance (default port 54322)
        try:
            h2o.connect(ip="localhost", port=54322)
            # After connecting successfully, close it.
            h2o.cluster().shutdown(prompt=False)
            print("The old H2O instance running on this machine has been shut down.")
        except Exception:
            print("There are no running H2O instances on this machine.")

        # 1. Start H2O (if not already running)
        h2o.init(port=54322)

        # 2. Upload the MOJO ZIP file to obtain an H2OGenericEstimator.
        # mojo_path = "../model/CorrelationModel/AutoML_model.zip"
        mojo_path = f"../model/Correlation/CorrelationModel.zip"
        mojo_model = h2o.upload_mojo(mojo_path)

        # 3. Import new data to be predicted (containing only the x_cols feature columns)
        new_df = h2o.H2OFrame(predata)
        x_cols = ['lat 1', 'lon 1', 'lat 2', 'lon 2', 'factor1', 'factor2', 'dist_deg',
                  'months_since_start', 'month_sin', 'month_cos']
        h2o_new = new_df[x_cols]

        # start = time.perf_counter()

        # 4. Prediction by Generic Model
        pred = mojo_model.predict(h2o_new)

        if Symmetry:
            Symmetry_df = predata.copy()
            Symmetry_df[['lat 1', 'lon 1', 'lat 2', 'lon 2', 'factor1', 'factor2']] = \
                Symmetry_df[['lat 2', 'lon 2', 'lat 1', 'lon 1', 'factor2', 'factor1']].to_numpy()

            new_df = h2o.H2OFrame(predata)

            x_cols = ['lat 1', 'lon 1', 'lat 2', 'lon 2', 'factor1', 'factor2', 'dist_deg',
                      'months_since_start', 'month_sin', 'month_cos']

            h2o_new = new_df[x_cols]

            pred1 = mojo_model.predict(h2o_new)

            pred = (pred + pred1) / 2

            # outfile = outfile+"_symmetry.csv"

        # 5. Convert back to pandas (if you need to process it with pandas later)
        pred_df = pred.as_data_frame(use_multi_thread=True)[["predict"]]
        print(pred_df.head())

        predata['correlation'] = pred_df['predict']

        # Constrain
        predata.loc[predata["dist_deg"] > 40, "correlation"] = 0
        predata.loc[abs(predata["correlation"]) > 1, "correlation"] = 0
        predata.loc[(predata["lat 1"] == predata["lat 2"]) & (predata["lon 1"] == predata["lon 2"]), "correlation"] = 1

        predata["covariance"] = predata['correlation'].values*np.sqrt(predata["factor1"].values*predata["factor2"].values)

        # end = time.perf_counter()

        # print(f"running time：{end - start:.6f} seconds")

        if self.__savefile != None:
            predata.to_csv(f"{self.__savefile}", index=False)
        else:
            return predata

        self.__correlation = predata["correlation"]
        self.__covariance = predata["covariance"]

        h2o.cluster().shutdown(prompt=False)

        return self

    def getCorrelation(self):

        return self.__correlation

    def getCovariance(self):

        return self.__covariance


    def ensure_pd(self, matrix, method='jitter', tol=1e-6):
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
        matrix = np.array(matrix)

        # 0. Symmetry Check
        # Ensure the matrix is perfectly symmetric to avoid numerical issues
        matrix = (matrix + matrix.T) / 2

        # 1. Fast Check: If it's already PD, return immediately
        try:
            np.linalg.cholesky(matrix)
            print("The original covariance matrix is Positive Definite")
            return matrix
        except np.linalg.LinAlgError:
            print("The original covariance matrix is not Positive Definite")
            pass  # Matrix is not PD, proceed to fix it

        # =================================================================
        # Method 1: Jitter (Diagonal Loading)
        # logic: matrix_new = matrix + (|min_eig| + tol) * I
        # =================================================================
        if method == 'jitter':
            # Calculate eigenvalues to find the smallest one
            eigvals = np.linalg.eigvalsh(matrix)
            min_eig = np.min(eigvals)

            # If the smallest eigenvalue is negative or too close to zero
            if min_eig < tol:
                # Calculate the exact amount of noise needed
                # We add absolute value of the negative eigenvalue plus a small tolerance
                noise_to_add = abs(min_eig) + tol

                # Add noise to the diagonal
                print(f"[Jitter] Min eigenvalue: {min_eig:.4e}. Adding noise: {noise_to_add:.4e}")
                matrix_fixed = matrix + np.eye(matrix.shape[0]) * noise_to_add
                return matrix_fixed

            return matrix

        # =================================================================
        # Method 2: Eigenvalue Clipping (Spectral Decomposition)
        # logic: Reconstruct matrix using max(eigenvalues, tol)
        # =================================================================
        elif method == 'clip':
            # Decompose the matrix
            eigvals, eigvecs = lin.eigh(matrix)

            # Clip eigenvalues: replace any value < tol with tol
            eigvals = np.maximum(eigvals, tol)

            # Reconstruct the matrix
            matrix_fixed = (eigvecs * eigvals) @ eigvecs.T

            # Ensure symmetry again after reconstruction
            return (matrix_fixed + matrix_fixed.T) / 2

        # =================================================================
        # Method 3: Higham's Algorithm (Nearest Correlation Matrix)
        # logic: Cov -> Corr -> Higham -> Cov (Preserves Diagonal)
        # =================================================================
        elif method == 'higham':
            return self._fix_via_higham(matrix, tol=tol)

        else:
            raise ValueError("Method must be 'jitter', 'clip', or 'higham'")


    @staticmethod
    def _fix_via_higham(cov_matrix, tol=1e-8, max_iter=500):
        """
        Robust Higham's algorithm with eigenvalue-shift fallback.
        """
        # 1. Extract and cover the standard deviation
        d = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-12))
        d_matrix = np.outer(d, d)
        d_matrix[d_matrix == 0] = 1e-10

        # 2. Convert to a correlation coefficient matrix and force symmetry
        corr = cov_matrix / d_matrix
        corr = (corr + corr.T) / 2

        # 3. iterative solution
        Y = corr.copy()
        d_s = np.zeros_like(Y)

        for _ in range(max_iter):
            R = Y - d_s
            evals, evecs = lin.eigh(R)
            evals = np.maximum(evals, tol)
            X = (evecs * evals) @ evecs.T
            d_s = X - R
            Y = X.copy()
            np.fill_diagonal(Y, 1.0)

            if np.linalg.norm(Y - X) < tol:
                break
        else:
            # ==========================================
            # [Trigger fallback mechanism]: Diagonal injection method (Eigenvalue Shift)
            # ==========================================
            warnings.warn(f"Higham has not converged! Trigger diagonal injection to forcibly repair ..")

            # Extract the feature values of Y that are currently not fixed
            min_eig = np.min(lin.eigvalsh(Y))

            # If there are still negative eigenvalues, add enough positive numbers to the diagonal to 'top' it up to a positive number
            if min_eig < tol:
                # Add a number slightly larger than the minimum negative eigenvalue
                shift_val = abs(min_eig) + tol
                Y = Y + shift_val * np.eye(Y.shape[0])
                diag_Y = np.sqrt(np.diag(Y))
                Y = Y / np.outer(diag_Y, diag_Y)

        # 4. Restore to covariance matrix and ensure strict symmetry
        fixed_cov = Y * d_matrix
        return (fixed_cov + fixed_cov.T) / 2

    @staticmethod
    def save_PCA(file="../result/PCA/raw_data.pkl",top_number=30):
        """PCA analysis for variance and save this result"""
        """
        param:
        file: Data location of the original spatiotemporal variance matrix;
        top_number: the number of EOF–PC pairs to retain;
        """

        pivot_filled = pd.read_pickle(file)


        mean = np.mean(pivot_filled.values, axis=0)
        U, S, Vt = np.linalg.svd(pivot_filled.values - mean, full_matrices=False)
        pcs = (U * S).T[0:top_number, :]
        eofs = Vt[0:top_number, :]
        explained_variance = (S ** 2) / (pivot_filled.values.shape[0] - 1)
        pca_EVR = explained_variance / explained_variance.sum()

        time_index = pivot_filled.index.tolist()
        pca_time = pd.DataFrame(pcs.T, index=time_index)

        full_months = pd.date_range(start='2002-04', end='2023-12', freq='MS').strftime('%Y-%m')
        df = pca_time.reindex(full_months, fill_value=np.nan)
        df = df.sort_index()

        df = df.interpolate(method='linear', axis=0)

        pcs = df.values.T

        pca_data = {
            'pcs': pcs,
            'eof': eofs,
            'pca_EVR': pca_EVR,
            'pca_mean': np.mean(pivot_filled.values, axis=0)
        }

        recon = np.mean(pivot_filled.values, axis=0) + pca_time.values @ eofs

        diff = pivot_filled.values - recon
        diff_max = np.max(abs(diff))
        print(np.any(recon < 0))
        error = np.sqrt(np.mean((diff) ** 2))

        print("The max difference between the original and reconstruction is: ", diff_max)
        print("The error is: ", error, " (MSE)")


        np.save('../model/PCA/pca_data.npy', pca_data)

        print("The data has been saved in ../model/PCA")




if __name__=="__main__":


    pass
