import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

MINMAX_COLS = ["PCR_01", "PCR_02", "PCR_03", "PCR_04", "PCR_05",
               "PCR_08", "PCR_09", "PCR_10"]
STANDARD_COLS = ["PCR_06", "PCR_07"]
GROUP_1 = ["O+", "B+"]

def prepare_data(training_data, new_data):
    train = training_data.copy()
    new = new_data.copy()

    # 1. Feature engineering
    # SpecialProperty = True for blood types O+ / B+
    train["SpecialProperty"] = train["blood_type"].isin(GROUP_1)
    new["SpecialProperty"] = new["blood_type"].isin(GROUP_1)
    # Replace blood_type with the new feature
    train = train.drop(columns=["blood_type"])
    new = new.drop(columns=["blood_type"])

    # 2. Imputation (statistics from train only)
    # Imputation values computed on train only
    weight_median = train["weight"].median()
    PCR_03_mean = train["PCR_03"].mean()
    PCR_08_mean = train["PCR_08"].mean()
    # weight: median
    train["weight"] = train["weight"].fillna(weight_median)
    new["weight"] = new["weight"].fillna(weight_median)

    # PCR_03, PCR_08: mean
    train["PCR_03"] = train["PCR_03"].fillna(PCR_03_mean)
    new["PCR_03"] = new["PCR_03"].fillna(PCR_03_mean)

    train["PCR_08"] = train["PCR_08"].fillna(PCR_08_mean)
    new["PCR_08"] = new["PCR_08"].fillna(PCR_08_mean)

    # 3. Normalization (fit on train, transform new)
    minmax = MinMaxScaler(feature_range=(-1, 1))
    minmax.fit(train[MINMAX_COLS])
    new[MINMAX_COLS] = minmax.transform(new[MINMAX_COLS])
    # Bell-shaped PCRs: standardization
    stdScaler = StandardScaler()
    stdScaler.fit(train[STANDARD_COLS])
    new[STANDARD_COLS] = stdScaler.transform(new[STANDARD_COLS])

    return new