#!/usr/bin/env python
import os
import h2o
import pandas as pd
from h2o.estimators import (
    H2ODeepLearningEstimator,
    H2OGradientBoostingEstimator,
    H2ORandomForestEstimator,
)
from h2o.automl import H2OAutoML

def h2o_model(sample_num=None, MSE=None, outfolder="../result",datafoler="../data"):
    """
    Train the h2o model and solidify the model
    """
    # 0. 常量
    DATA_PATH     = f"{datafoler}/combined_dataset{sample_num}.csv"
    # ICE_ROOT      = "/home/ud202480136/tmp"  # H2O temporary directory, switching to local SSD will be faster
    MAX_HEAP      = "100G"                   # Do not exceed ~90% of the physical memory
    DL_EPOCHS     = 20
    GBM_TREES     = 200
    DRF_TREES     = 200
    AUTO_MAX_MODELS = 5
    AUTO_MAX_SECS = 12*3600

    # 1. Start H2O - Allocate large memory and use multiple threads
    h2o.init(
        port=54325,
        max_mem_size=MAX_HEAP,
        nthreads=-1,
        # ice_root=ICE_ROOT
    )
    
    # 2.loading training data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"DATA_PATH not found: {DATA_PATH}")
    
    hf = h2o.import_file(DATA_PATH)
    

    # 3. Feature & Label
    x_cols = [
        'lat 1','lon 1','lat 2','lon 2',
        'factor1', 'factor2','dist_deg',
        'months_since_start','month_sin','month_cos'
    ]
    y_col = 'corr_coef'


    hf[y_col] = hf[y_col].asnumeric()
    
    na_count = hf['corr_coef'].isna().sum()
    total_rows = hf.nrows
    print(f"The number of missing values in the feature of corr_coef is:：{int(na_count)}")
    print(f"Total number of rows: {total_rows}")
    
    hf = hf[~hf['corr_coef'].isna()]

    # 4. Split into train/valid/test
    train, valid, test = hf.split_frame(ratios=[0.7, 0.15], seed=42)

    # 5. Configuration model
    models = {
        "DeepLearning": H2ODeepLearningEstimator(
            hidden=[256,128,256,64, 128],
            activation="RectifierWithDropout",
            input_dropout_ratio=0.1,
            epochs=DL_EPOCHS,
            stopping_rounds=5,
            stopping_metric="RMSE",
            stopping_tolerance=0.001,
            score_interval=1,
            score_validation_samples=50000,
            seed=42,
            nfolds=5
        ),

        "GBM": H2OGradientBoostingEstimator(
            ntrees=GBM_TREES,
            max_depth=8,
            learn_rate=0.01,
            stopping_rounds=5,
            stopping_metric="RMSE",
            stopping_tolerance=1e-4,
            score_tree_interval=5,
            validation_frame=valid,
            seed=42,
            nfolds=5
        ),

        "RandomForest": H2ORandomForestEstimator(
            ntrees=DRF_TREES,
            max_depth=15,
            stopping_rounds=5,
            stopping_metric="RMSE",
            stopping_tolerance=0.001,
            score_tree_interval=5,
            validation_frame=valid,
            seed=42,
            nfolds=5
        ),

        "AutoML": H2OAutoML(
            max_models=AUTO_MAX_MODELS,
            max_runtime_secs=int(AUTO_MAX_SECS),
            stopping_rounds=5,
            stopping_metric="MSE",
            stopping_tolerance=MSE,
            seed=42,
            nfolds=0
        )
    }

    # 6. Training & Evaluation
    results = []
    for name, model in models.items():
        print(f"\n=== Training {name} ===")
        model.train(
            x=x_cols,
            y=y_col,
            training_frame=train,
            validation_frame=valid
        )
        if name == "AutoML":
            leader = model.leader
            leaderboard = model.leaderboard
            print(leaderboard)
            perf = leader.model_performance(test_data=test)
        else:
            perf = model.model_performance(test_data=test)

        # 保存 MOJO
        if not os.path.exists(f"{outfolder}/mojos_{sample_num}"):
            os.makedirs(f"{outfolder}/mojos_{sample_num}")
        mojo_zip = (leader if name=="AutoML" else model).save_mojo(path=f"{outfolder}/mojos_{sample_num}", force=True)
        print(f"Saved MOJO to {mojo_zip}")

        results.append({
            "Model": name,
            "MSE":  perf.mse(),
            "RMSE": perf.rmse(),
            "R2":   perf.r2()
        })

    # 7. Output comparison table
    perf_df = pd.DataFrame(results).set_index("Model")
    print("\n== 模型性能比较 ==")
    print(perf_df)
    perf_df.to_csv(f"{outfolder}/mojos_{sample_num}/model_performance.csv")

    # 8. Close H2O
    h2o.cluster().shutdown(prompt=False)


if __name__=='__main__':

    sample = 100
    h2o_model(sample_num=sample)
    pass
