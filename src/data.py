"""Dataset loading and preprocessing functions for the Titanic lab."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


def load_data(url: str = TITANIC_URL) -> pd.DataFrame:
    """Load the Titanic CSV dataset."""
    return pd.read_csv(url)


def explore_data(df: pd.DataFrame) -> None:
    """Print the same basic dataset information inspected in the notebook."""
    print("\nFirst five rows:")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print("\nStatistical summary:")
    print(df.describe())
    print("\nCategorical columns:")
    print(df.select_dtypes(include="object").columns.tolist())
    print("\nNumerical columns:")
    print(df.select_dtypes(include=["int64", "float64"]).columns.tolist())


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and percentages for each column."""
    report = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().sum() / len(df)) * 100,
    })
    return report


def fill_age_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing Age values replaced by the mean."""
    result = df.copy()
    result["Age"] = result["Age"].fillna(result["Age"].mean())
    return result


def fill_age_median(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing Age values replaced by the median."""
    result = df.copy()
    result["Age"] = result["Age"].fillna(result["Age"].median())
    return result


def fill_embarked_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing Embarked values replaced by the mode."""
    result = df.copy()
    result["Embarked"] = result["Embarked"].fillna(result["Embarked"].mode()[0])
    return result


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode Sex and Embarked, returning the encoded columns."""
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    values = encoder.fit_transform(df[["Sex", "Embarked"]])
    return pd.DataFrame(
        values,
        columns=encoder.get_feature_names_out(["Sex", "Embarked"]),
        index=df.index,
    )


def label_encode_survived(df: pd.DataFrame) -> pd.DataFrame:
    """Add a Survived_encoded column using LabelEncoder."""
    result = df.copy()
    encoder = LabelEncoder()
    result["Survived_encoded"] = encoder.fit_transform(result["Survived"])
    return result


def scale_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale non-missing Age and Fare rows using MinMax and Standard scaling."""
    features = df[["Age", "Fare"]].dropna()

    minmax = MinMaxScaler()
    minmax_values = minmax.fit_transform(features)
    minmax_df = pd.DataFrame(
        minmax_values, columns=["Age", "Fare"], index=features.index
    )

    standard = StandardScaler()
    standard_values = standard.fit_transform(features)
    standard_df = pd.DataFrame(
        standard_values, columns=["Age", "Fare"], index=features.index
    )
    return minmax_df, standard_df


if __name__ == "__main__":
    dataset = load_data()
    explore_data(dataset)
    print("\nMissing-value report:")
    print(missing_value_report(dataset))
    print("\nDuplicate rows:", dataset.duplicated().sum())
    print("\nMean-imputed missing Age values:", fill_age_mean(dataset)["Age"].isna().sum())
    print("\nMedian-imputed missing Age values:", fill_age_median(dataset)["Age"].isna().sum())
    print("\nMode-imputed missing Embarked values:", fill_embarked_mode(dataset)["Embarked"].isna().sum())
    print("\nOne-hot encoded preview:")
    print(one_hot_encode(dataset).head())
    print("\nLabel-encoded preview:")
    print(label_encode_survived(dataset)[["Survived", "Survived_encoded"]].head())
    minmax_df, standard_df = scale_features(dataset)
    print("\nMin-Max scaled preview:")
    print(minmax_df.head())
    print("\nStandard-scaled preview:")
    print(standard_df.head())
