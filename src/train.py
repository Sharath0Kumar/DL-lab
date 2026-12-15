"""Entry point for the current lab's preprocessing workflow.

No model-training step exists in the supplied notebook. Run this module to
execute the dataset exploration and preprocessing demonstrations.
"""

from src.data import (
    fill_age_mean,
    fill_age_median,
    fill_embarked_mode,
    label_encode_survived,
    load_data,
    missing_value_report,
    one_hot_encode,
    explore_data,
    scale_features,
)
from src.evaluate import print_quality_report
from src.utils import plot_missing_values


def main() -> None:
    df = load_data()
    explore_data(df)

    print("\nMissing-value report:")
    print(missing_value_report(df))
    print_quality_report(df)
    plot_missing_values(df)

    print("\nMean imputation remaining missing Age:", fill_age_mean(df)["Age"].isna().sum())
    print("Median imputation remaining missing Age:", fill_age_median(df)["Age"].isna().sum())
    print("Mode imputation remaining missing Embarked:", fill_embarked_mode(df)["Embarked"].isna().sum())

    print("\nOne-hot encoding preview:")
    print(one_hot_encode(df).head())
    print("\nLabel encoding preview:")
    print(label_encode_survived(df)[["Survived", "Survived_encoded"]].head())

    minmax_df, standard_df = scale_features(df)
    print("\nMin-Max scaling preview:")
    print(minmax_df.head())
    print("\nStandard scaling preview:")
    print(standard_df.head())


if __name__ == "__main__":
    main()
