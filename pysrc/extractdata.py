#!/user/bin/env python3
# -*- coding: utf-8 -*-
import os
import argparse
import calendar
import datetime

import numpy as np
import pandas as pd
import random

from tqdm import tqdm

'''
extract the characteristics of covariance between any two grid points:
        'lat 1', 'lon 1', 'lat 2', 'lon 2',
        '(co-)variance of EWH in unit [m2]',
        'factor1','factor2', 'dist_deg', 'corr_coef'
        'months_since_start', 'month_sin', 'month_cos'
'''

def angular_distance_deg(lat1, lon1, lat2, lon2):
    """
    Calculate the spherical center angular distance (in degrees) between two points using the Haversine formula:
    d = 2 * arcsin( sqrt( sin²(Δφ/2) + cosφ1·cosφ2·sin²(Δλ/2) ) )
    Enter either lat1, lon1, lat2, or lon2 as scalars or as equally long broadcastable ndarrays.
    Return a scalar or ndarray in degrees.
    """
    a1 = np.radians(lat1)
    b1 = np.radians(lon1)
    a2 = np.radians(lat2)
    b2 = np.radians(lon2)

    da = a2 - a1
    db = b2 - b1
    h = np.sin(da / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(db / 2) ** 2
    return (2 * np.arcsin(np.sqrt(h))) * 180 / np.pi


def monthListByMonth(begin, end):
    """
    Return a list of all months from start (month) to end (month), in the format of a datetime.date object (taking the 1st day of the current month).
    :param begin: 'YYYY-MM'， Like '2002-04'
    :param end: 'YYYY-MM'， As of December 2023
    : return: Python list containing all the first days of each month (timestamp. date)
    """

    y0, m0 = [int(x) for x in begin.split('-')]
    y1, m1 = [int(x) for x in end.split('-')]


    begin_date = datetime.date(y0, m0, 1)
    last_day = calendar.monthrange(y1, m1)[1]
    end_date   = datetime.date(y1, m1, last_day)

    daylist = []
    cur = begin_date
    while cur <= end_date:
        if cur.day == 1:
            daylist.append(cur)
        cur = cur + datetime.timedelta(days=1)

    return daylist


def centerV0(num=100):
    """
    随机生成 num 个“中心”点的纬度与经度索引：
      lats = 1.5 + 3 * （-29..29 中随机取 num 个带放回的整数）
      lons = 1.5 + 3 * （-59..59 中随机取 num 个不带放回的整数）
    返回 (lats_array, lons_array)，shape 都是 (num,)，元素都是 float。
    """
    # lat 取 -29..29 的整数（带放回采样）
    lat_ints = [random.randint(-29, 29) for _ in range(num)]
    lats = 1.5 + 3 * np.array(lat_ints, dtype=float)

    # lon 取 -59..59 的整数（不带放回采样，需要 num <= 119）
    if num > 119:
        raise ValueError("num 太大，超出可用 lon 值范围。")
    lon_ints = random.sample(list(range(-59, 60)), num)
    lons = 1.5 + 3 * np.array(lon_ints, dtype=float)

    return lats, lons

def center(num=100, seed=None, savefile=False):
    """
    The sampling center point is used to compress the training samples
    """
    lat_vals = 1.5 + 3 * np.arange(-30, 30, dtype=float)
    lon_vals = 1.5 + 3 * np.arange(-60, 60, dtype=float)

    total = lat_vals.size * lon_vals.size  # 7200
    if num > total:
        raise ValueError(f"Num is too large: a maximum of {total} unique points can be taken.")

    rng = np.random.default_rng(seed)
    flat_idx = rng.choice(total, size=num, replace=False)

    nlon = lon_vals.size
    lat_idx = flat_idx // nlon
    lon_idx = flat_idx % nlon

    lats = lat_vals[lat_idx]
    lons = lon_vals[lon_idx]

    if savefile == True:
        os.makedirs("../result", exist_ok=True)
        np.savetxt(f"../result/sampled_coords_{num}.csv", np.column_stack((lats, lons)),
                   header="latitude,longitude", delimiter=",", fmt="%.1f", comments="")
    else:
        pass

    return lats, lons


def extract_for_center(df, a0, b0, radius_deg, var_map, month_str):
    """
    Extract all points within the radius range of radius_deg from the center (a0, b0) in df and attach temporal features.
    :param df: pandas.DataFrame， Contains columns ['lat 1 ',' lon 1 ',' lat 2 ',' lon 2 ',' (co -) variance of EWH in unit [m2] ']
    :param a0,b0: float， Latitude and longitude index of central grid points
    :param radius_deg: float， Spherical center angular radius (degrees)
    :param var_map: dict， The key is a (lat, lon) binary, and the value is the variance (float) of the grid point
    :param month_str: str， Format 'YYYY-MM', indicating which month all rows in the current table belong to
    :return: pandas.DataFrame， Includes the following:
    ['lat 1','lon 1','lat 2','lon 2','(co-)variance of EWH in unit [m2]',
    'factor','dist_deg','corr_coef','months_since_start','month_sin','month_cos']
    """

    # ———— 1. Calculate the 'time feature' first————

    try:
        date_i = datetime.datetime.strptime(month_str, "%Y-%m").date()
    except Exception:
        raise ValueError(f"month_str 应该是 'YYYY-MM' 格式，但收到的是 {month_str!r}")

    # Reference time: March 1, 2002
    base = datetime.date(2002, 3, 1)

    # Calculate how many months have passed since the base
    months_since_start = (date_i.year - base.year) * 12 + (date_i.month - base.month)

    # Extract the monthly value (1. 12) and perform periodic coding
    m = date_i.month
    month_sin = float(np.sin(2 * np.pi * (m / 10)))
    month_cos = float(np.cos(2 * np.pi * (m / 10)))

    # ———— 2. Calculate whether it is within the radius_deg radius————
    parts = []
    for lat_col, lon_col, other_lat, other_lon in [
        ('lat 1', 'lon 1', 'lat 2', 'lon 2'),
        ('lat 2', 'lon 2', 'lat 1', 'lon 1'),
    ]:
        # Find all rows where the center point at (lat_com, lon_com) is equal to (a0, b0)
        cond = (df[lat_col] == a0) & (df[lon_col] == b0)
        sub = df[cond].copy()

        sub['lat_i'] = sub[other_lat]
        sub['lon_i'] = sub[other_lon]

        # Calculate the angular distance between these rows (center → neighboring points)
        sub['dist_deg'] = angular_distance_deg(
            a0, b0,
            sub['lat_i'].values, sub['lon_i'].values
        )

        # Keep only rows with dist_deg<=radius_deg
        parts.append(sub[sub['dist_deg'] <= radius_deg])

    # Merge the results of two types of 'center in column 1' and 'center in column 2'
    if parts:
        result = pd.concat(parts, ignore_index=True)
    else:
        # If all parts are empty, return an empty DataFrame, even if the time feature is concatenated later, it will not collapse
        cols = ['lat 1','lon 1','lat 2','lon 2','(co-)variance of EWH in unit [m2]',
                'lat_i','lon_i','dist_deg']
        result = pd.DataFrame(columns=cols)

    # ———— 3. Calculate corr_coef and factor -——
    # var_center：中心点的方差（标量）
    # var_center = var_map.get((a0, b0), np.nan)
    # 把 var_center 塞到所有行
    # result['var_center'] = float(var_center)
    # corr_coef = Cov(X,Y) / sqrt(Var(X)*Var(Y))

    result['factor1'] = result.apply(lambda row: var_map.get((row['lat 1'], row['lon 1']), np.nan), axis=1)
    result['factor2'] = result.apply(lambda row: var_map.get((row['lat 2'], row['lon 2']), np.nan), axis=1)
    result['corr_coef'] = result['(co-)variance of EWH in unit [m2]'] / np.sqrt(result['factor1'] * result['factor2'])
    # result['corr_coef'] = result['(co-)variance of EWH in unit [m2]'] / result['var_center']


    out = result[[
        'lat 1', 'lon 1', 'lat 2', 'lon 2',
        '(co-)variance of EWH in unit [m2]',
        'factor1','factor2', 'dist_deg', 'corr_coef'
    ]].copy()

    # ———— 4. Add three columns of "time characteristics" in the out -——

    # Because all lines of this entire month's data use the same months_stance_start, mont.sin, and mont_cos
    out.insert(len(out.columns), 'months_since_start', months_since_start)
    out.insert(len(out.columns), 'month_sin',        month_sin)
    out.insert(len(out.columns), 'month_cos',        month_cos)

    return out


def re_extract(begin, end, radius_deg, num, inputfolder="../ITSG_GS300", outfolder="../result/date800"):
    """
    For each month between [begin, end] (format 'YYYY-MM'), respectively:
    1) Read the covariance matrix CSV for the corresponding month;
    2) Extract data within the radius_deg range based on all random center points and include temporal features;
    3) Write the results to the specified directory: ../result/date<num>/

    """

    # 1. Generate a list of all months that need to be traversed
    month_dates = monthListByMonth(begin, end)

    # 2. Randomly select num center points
    centers = center(num)

    # 3. For monthly cycles
    for day in month_dates:
        month_str = day.strftime('%Y-%m')
        print(f"\n>>> Processing month: {month_str}")

        # Read CSV file
        '''notice: the file name should be change to your file name among the {csv_path}'''
        csv_path = f'{inputfolder}/CovMat_EWHA_GS300_from_ITSG_Grace2018_{month_str}.csv'
        if not os.path.isfile(csv_path):
            print(f"File not found: {csv_path}, skip this month")
            continue
        print(">>> About to read CSV. csv_path =", csv_path)
        print("    type(csv_path) =", type(csv_path))
        df = pd.read_csv(csv_path)

        # 3.2 Construct var_map, only take the diagonal (lat1==lat2 && lon1==lon2) part
        diag = df[(df['lat 1'] == df['lat 2']) & (df['lon 1'] == df['lon 2'])]
        var_map = dict(
            zip(
                zip(diag['lat 1'], diag['lon 1']),
                diag['(co-)variance of EWH in unit [m2]']
            )
        )

        # 3.3 Call extract_for_center for each center point and collect the results
        all_centers = []
        for a0, b0 in zip(centers[0], centers[1]):
            # Ensure that a0 and b0 are Python scalars, not an entire line of ndarray
            a0_val = float(a0)
            b0_val = float(b0)

            out_i = extract_for_center(df, a0_val, b0_val, radius_deg, var_map, month_str)
            all_centers.append(out_i)

        # 3.4 Splicing the corresponding results of all center points
        if all_centers:
            df_out = pd.concat(all_centers, ignore_index=True)
        else:
            df_out = pd.DataFrame()

        # 3.5 Ensure that the output directory exists
        folder = outfolder
        if not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)

        # 3.6 save as CSV
        out_path = f'{folder}/center_{month_str}.csv'
        df_out.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

def grid_variance(begindate,enddate,input_folder = "../ITSG_GS300", out_folder = "../result/gridSTDdata"):
    """
    save variance file
    """

    month_dates=monthListByMonth(begin=begindate,end=enddate)

    for month in month_dates:
        month_str= month.strftime('%Y-%m')

        csv_path = input_folder + f'/CovMat_EWHA_GS300_from_ITSG_Grace2018_{month_str}.csv'
        if not os.path.isfile(csv_path):
            print(f'File not found: {csv_path}, skip this month')
            continue

        print('>>>About to read csv files')
        print(f'month={month_str}')

        df = pd.read_csv(csv_path)
        diag = df[(df['lat 1']==df['lat 2'])&(df['lon 1']==df['lon 2'])]

        folder=out_folder

        out_path = f'{folder}/var_{month_str}.csv'
        diag[['lat 1', 'lon 2', '(co-)variance of EWH in unit [m2]']].to_csv(out_path,index=False)

def SaveCenterfile(num, folder = "../result"):
    # ====Configure Area====
    folder_path = folder + f"/data{num}"
    output_file = os.path.join(folder, f'combined_dataset{num}.csv')
    log_file = os.path.join(folder_path, 'merge_log.txt')  # Error log file path

    # ====File List====
    csv_files = sorted([f for f in os.listdir(folder_path) if f.startswith('center_') and f.endswith('.csv')])
    first_file = True
    skipped_files = []

    # ====Clear old logs====
    with open(log_file, 'w') as log:
        log.write("CSV Merge Log (Error File List) \n")

    # ====Merge the main process====
    for file in tqdm(csv_files, desc='Merging CSV files', unit='file'):
        file_path = os.path.join(folder_path, file)
        try:
            df = pd.read_csv(file_path)

            df.to_csv(output_file, mode='w' if first_file else 'a', index=False, header=first_file)
            first_file = False

        except Exception as e:
            skipped_files.append(file)
            with open(log_file, 'a') as log:
                log.write(f"{file}{file} read failed: {str(e)}\n")

    # ====Summary Report====
    print(f"Merge completed, a total of {len(csv_files)} files were attempted.")
    print(f"Successfully merged: {len(csv_files) - len(skipped_files)}")
    print(f"Skip error files: {len (skipped_files)}, please refer to: {log_file} for details")



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--begindate',  required=True, help="起始月，格式 'YYYY-MM'，例如 2002-04")
    p.add_argument('--enddate',    required=True, help="结束月，格式 'YYYY-MM'，例如 2023-12")
    p.add_argument('--radius_deg', type=float, required=True, help="搜索半径（度）")
    p.add_argument('--num',        type=int,   required=True, help="随机中心点数量")
    return p.parse_args()


if __name__ == '__main__':
    re_extract('2002-03', '2023-12', radius_deg=40.0, num=150)



    pass


