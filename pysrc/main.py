#!/user/bin/env python3
# -*- coding: utf-8 -*-
import TSCL
import pandas as pd
import extractdata
import h2omodel
import BasinsCov

def demo_re_data(datafolder, outfolder, begin='2002-03', end='2023-12', radius_deg=40.0, num=150):
    """
    Extract features and training dataset
    param:
    datafolder: The folder where the data is located. Note: The naming of the file name is fixed as CovMat_EWHA_GS300_from_ITSG_Grace2018_{month_str}.csv. If modifications are required, the source code must be manually edited
    outfolder: Data output folder, with the data name being combined_dataset{num}.csv
    begin: Data starting time
    end: Data ending time
    radius_deg: Effective maximum angular distance, in degrees
    num: Monthly sampling count at the central point
    """
    extractdata.re_extract(begin=begin,end=end,radius_deg=radius_deg,num=num,inputfolder=datafolder,outfolder=outfolder)
    extractdata.SaveCenterfile(num=num,folder=outfolder)

def demo_trainingCC(num):
    """
    Training correlation model
    param:
    num: Monthly sampling count at the central point
    """
    h2omodel.h2o_model(sample_num=num)

def demo_reconVar(file="../result/PCA/raw_data.pkl",top_number=30):
    """Reconstruction variance by PCA analysis
    param:
    file: Data location of the original spatiotemporal variance matrix;
    top_number: the number of EOF–PC pairs to retain;
    """
    TSCL.TSCL_model().save_PCA(file=file,top_number=top_number)


def demo_predCov(predata,outfile):
    """
    Covariance function infers covariance
    param:
    predata: Input data is of DataFrame type, with five features: lon 1, lat 1, lon 2, lat 2, and t. Note that t represents the number of months since March 2003;
    outfile: The file path saved after inferring
    Note: Since it is predictive data, no matrix positive definiteness correction has been performed. If necessary, you can call TSCL.TSCL_model().ensure_pd()
    """
    TSCL.TSCL_model(data=predata,outfile=outfile).feature_data().predict_H2O()

def demo_single_basinCov(basin_coord,t):
    """
    Estimate the variance of a single basin
    param:
    basin (pd.DataFrame): DataFrame containing coordinates for Basin, must include 'Latitude' and 'Longitude' columns.
    t (float or int): The predicted time point. The benchmark time is March 2003 (i.e., t=0)
    """
    var_result = BasinsCov.est_sigle_bain(basin_coord=basin_coord,t=t)

    print("The variance of basin is: %s\n",var_result["Var_Mean"].values)

    pass

def demo_Two_basinCov(basin_coord1,basin_coord2,t):
    """
    Estimate the variance of a single basin
    param:
    basin1 (pd.DataFrame): DataFrame containing coordinates for Basin 1, must include 'Latitude' and 'Longitude' columns.
    basin2 (pd.DataFrame): DataFrame containing coordinates for Basin 2, must include 'Latitude' and 'Longitude' columns.
    t (float or int): The predicted time point. The benchmark time is March 2003 (i.e., t=0)
    """
    corr_result, cov_result = BasinsCov.est_basin_pair(basin_coord1=basin_coord1,basin_coord2=basin_coord2,t=t)

    print("=====================================================")

    print("The correlation coefficient between the two basins is: %s\n",corr_result["Corr_Mean"].values)

    print("=====================================================")

    print("The covariance between the two basins is: %s\n", cov_result["Cov_Mean"].values)


if __name__ == "__main__":
    predata = pd.read_csv("../text.csv")
    demo_predCov(predata=predata,outfile="../pretest.csv")