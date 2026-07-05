"""
automate_Riyan-Sandi-Prayoga.py

Script otomatisasi preprocessing dataset Heart Disease.
Konversi dari tahapan eksperimen manual pada Eksperimen_Riyan-Sandi-Prayoga.ipynb.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def cap_outliers_iqr(data, columns):
    """Menangani outlier dengan metode IQR capping."""
    data = data.copy()
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        data[col] = np.clip(data[col], lower, upper)
    return data


def preprocess_data(df, target_col="target", test_size=0.2, random_state=42,
                     save_dir="namadataset_preprocessing"):
    """
    Melakukan preprocessing penuh terhadap dataset Heart Disease:
    1. Hapus duplikat
    2. Tangani missing value
    3. Capping outlier (IQR)
    4. Split train-test
    5. Standarisasi fitur
    6. Simpan hasil ke CSV

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test
    """
    # 1. Hapus duplikat
    df_clean = df.drop_duplicates().reset_index(drop=True)

    # 2. Tangani missing value (isi median untuk numerik)
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # 3. Capping outlier pada fitur numerik utama
    outlier_cols = ["trestbps", "chol", "thalach", "oldpeak"]
    outlier_cols = [c for c in outlier_cols if c in df_clean.columns]
    df_clean = cap_outliers_iqr(df_clean, outlier_cols)

    # 4. Pisahkan fitur & target, lalu split
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 5. Standarisasi fitur
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    # 6. Simpan hasil preprocessing
    os.makedirs(save_dir, exist_ok=True)

    train_final = X_train_scaled.copy()
    train_final[target_col] = y_train.values
    test_final = X_test_scaled.copy()
    test_final[target_col] = y_test.values

    train_final.to_csv(os.path.join(save_dir, "heart_train_preprocessing.csv"), index=False)
    test_final.to_csv(os.path.join(save_dir, "heart_test_preprocessing.csv"), index=False)

    print(f"Preprocessing selesai. File disimpan di folder '{save_dir}':")
    print(" - heart_train_preprocessing.csv")
    print(" - heart_test_preprocessing.csv")

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    RAW_PATH = os.path.join("..", "namadataset_raw", "dataset.csv")
    df = pd.read_csv(RAW_PATH)
    preprocess_data(df)
