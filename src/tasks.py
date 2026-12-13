import typing

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, classification_report, accuracy_score

import keras

sns.set_style('whitegrid')


def _read_wine_csv(file_path: str, wine_type: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=None, engine="python")
    df.columns = [col.strip().strip('"').strip("'").lower() for col in df.columns]
    df["type"] = wine_type
    
    return df 


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and combining datasets of red and white wine.

    Note: Don't forget to add the 'type' characteristic
    """
    red_df = _read_wine_csv(red_path, "red")
    white_df = _read_wine_csv(white_path, "white")
    
    red_cols = set(red_df.columns)
    white_cols = set(white_df.columns)
    if red_cols != white_cols:
        missing_in_red = sorted(white_cols - red_cols)
        missing_in_white = sorted(red_cols - white_cols)
        raise ValueError(
            "Incompatible dataset schemas: "
            f"missing in red = {missing_in_red}, missing in white = {missing_in_white}"
        )
        
    white_df = white_df[red_df.columns]
    data = pd.concat([red_df, white_df], ignore_index=True)
    data = data.dropna().drop_duplicates().reset_index(drop=True)

    return data


def remove_outliers(df: pd.DataFrame, features: pd.Index) -> pd.DataFrame:
    """Removing outliers from the dataset using the IQR method."""
    df_clean = df.copy()

    mask = pd.Series(True, index=df_clean.index)
    for col in features:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask &=(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
        
    df_clean = df_clean.loc[mask].reset_index(drop=True)

    return df_clean


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Standardization of features."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """
    Encoding categorical variables.
    
    This time you need to use LabelEncoder
    """
    data_encoded = data.copy()
    if "type" in data_encoded.columns:
        encoder = LabelEncoder()
        data_encoded["type"] = encoder.fit_transform(data_encoded["type"])

    return data_encoded


def prepare_regression_data(
        data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Preparing data for the regression task."""
    drop_cols = [col for col in ("quality", "type") if col in data.columns]
    X = data.drop(columns=drop_cols)
    y = data["quality"]

    return X, y


def build_regression_model(input_dim: int) -> keras.Model:
    """
    Creating a neural network regressor.
    
    Use `keras.layers.Input` and `keras.layers.Dense`.
    """
    if input_dim <= 0:
        raise ValueError("input_dim must be a positive integer")
    
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1)
        ]
    )

    model.compile(
        loss="mean_squared_error",
        optimizer="adam",
        metrics=["mse"]
    )

    return model


def train_regression_model(model: keras.Model,
                           X_train: pd.DataFrame,
                           y_train: pd.Series,
                           epochs: int = 50,
                           batch_size: int = 32) -> keras.callbacks.History:
    """Training the neural network regressor."""
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1
    )

    return history


def evaluate_regression_model(
        model: keras.Model, X_test: pd.DataFrame,
        y_test: pd.Series) -> dict[str, float | np.ndarray]:
    """Evaluating the neural network regressor."""
    # Model evaluation
    y_pred = model.predict(X_test, verbose=0).reshape(-1)
    y_true = np.asarray(y_test).reshape(-1)
    
    mse = float(mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    results = {
        'MSE': mse,
        'R2': r2
    }

    return results


def prepare_classification_data(
        data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Preparing data for the classification task.
    
    Use keras.utils.to_categorical to convert labels
    into a one-hot encoded vector.
    """
    # Categorization of quality ratings
    prepared_df = data.copy()
    
    def _map_quality_class(score: int | float) -> int:
        if score <= 5:
            return 0
        if score <= 7:
            return 1
        return 2
    
    prepared_df["quality_label"] = prepared_df["quality"].apply(_map_quality_class)
    
    drop_cols = [
        col for col in ("quality", "type", "quality_label") if col in prepared_df.columns
    ]
    X = prepared_df.drop(columns=drop_cols)
    y = keras.utils.to_categorical(prepared_df["quality_label"], num_classes=3)

    return X, y


def build_classification_model(input_dim: int,
                               num_classes: int) -> keras.Model:
    """
    Creating a neural network classifier.
    
    Use `keras.layers.Input` and `keras.layers.Dense`.
    """
    if input_dim <= 0:
        raise ValueError("input_dim must be a positive integer")
    if num_classes <= 1:
        raise ValueError("num_classes must be greater than 1")
    
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    return model


def train_classification_model(model,
                               X_train,
                               y_train,
                               epochs=50,
                               batch_size=32) -> keras.callbacks.History:
    """Training the neural network classifier."""
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1,
    )

    return history


def evaluate_classification_model(
        model: keras.Model, X_test: pd.DataFrame,
        y_test: pd.Series) -> dict[str, float | str | dict]:
    """Evaluating the neural network classifier."""
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    
    y_true_arr = np.asarray(y_test)
    if y_true_arr.ndim > 1 and y_true_arr.shape[1] > 1:
        y_true_classes = np.argmax(y_true_arr, axis=1)
    else:
        y_true_classes = y_true_arr.reshape(-1)
        
    accuracy = float(accuracy_score(y_true_classes, y_pred_classes))
    report = classification_report(
        y_true_classes,
        y_pred_classes,
        zero_division=0
    )
    
    results = {
        'report': report,
        'accuracy': accuracy
    }
    
    return results


def main():
    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Regression task
    X_reg, y_reg = prepare_regression_data(data)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)

    # Feature scaling
    X_train_scaled_reg, X_test_scaled_reg = scale_features(
        X_train_reg, X_test_reg)

    reg_model = build_regression_model(X_train_scaled_reg.shape[1])
    train_regression_model(reg_model, X_train_scaled_reg, y_train_reg)
    regression_results = evaluate_regression_model(reg_model,
                                                   X_test_scaled_reg,
                                                   y_test_reg)
    print("Regression results:")
    print(f"MSE - {regression_results['MSE']:.4f}")
    print(f"R2 - {regression_results['R2']:.4f}")

    # Classification task
    X_clf, y_clf = prepare_classification_data(data)

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42)

    # Feature scaling
    X_train_scaled_clf, X_test_scaled_clf = scale_features(
        X_train_clf, X_test_clf)

    clf_model = build_classification_model(X_train_scaled_clf.shape[1],
                                           y_clf.shape[1])
    train_classification_model(clf_model, X_train_scaled_clf, y_train_clf)

    classification_results = evaluate_classification_model(
        clf_model, X_test_scaled_clf, y_test_clf)
    print("\nClassification results:")
    print(f"Accuracy: {classification_results['accuracy']:.4f}")
    print("Classification report:")
    print(classification_results['report'])


if __name__ == "__main__":
    main()
