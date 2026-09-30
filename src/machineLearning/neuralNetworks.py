import os
import importlib
import tkinter as tk
from tkinter import filedialog

import numpy as np
import pandas as pd
# Load PyTorch dynamically so static analyzers do not report a missing
# optional dependency at this import line.
try:
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    torch_data = importlib.import_module("torch.utils.data")
    DataLoader = torch_data.DataLoader
    TensorDataset = torch_data.TensorDataset
except ImportError as error:
    raise ImportError(
        "PyTorch is required to run this program. Install it with "
        "'python -m pip install torch'."
    ) from error

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ============================================================
# SELECT CSV FILE
# ============================================================

def select_csv_file():

    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select CSV Dataset",
        filetypes=[
            ("CSV files", "*.csv"),
            ("All files", "*.*")
        ]
    )

    root.destroy()

    if not file_path:
        raise FileNotFoundError(
            "No CSV file selected."
        )

    return file_path


# ============================================================
# DNN MODEL
# ============================================================

class DNN(nn.Module):

    def __init__(self, input_size, output_size):

        super(DNN, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, output_size)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\nSelect your CSV file...")

    file_path = select_csv_file()

    print("\nSelected file:")
    print(file_path)

    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")

    print("Rows    :", df.shape[0])
    print("Columns :", df.shape[1])

    print("\nColumns:")
    for column in df.columns:
        print(" -", column)

    return df


# ============================================================
# PREPROCESS DATA
# ============================================================

def preprocess_data(df):

    print("\n========================================")
    print("DATA PREPROCESSING")
    print("========================================")

    # --------------------------------------------------------
    # Find possible target column
    # --------------------------------------------------------

    possible_targets = [
        "Label",
        "label",
        "Target",
        "target",
        "Class",
        "class"
    ]

    target_column = None

    for column in possible_targets:

        if column in df.columns:
            target_column = column
            break

    # --------------------------------------------------------
    # CASE 1: Dataset contains target
    # --------------------------------------------------------

    if target_column is not None:

        print(
            f"\nTarget column detected: {target_column}"
        )

        df = df.dropna(
            subset=[target_column]
        )

        X = df.drop(
            columns=[target_column]
        )

        y = df[target_column]

        # ----------------------------------------------------
        # Remove non-feature identifiers
        # ----------------------------------------------------

        identifier_columns = [
            "Flow ID",
            "Flow_ID",
            "Source IP",
            "Destination IP",
            "Timestamp"
        ]

        columns_to_remove = [
            column
            for column in identifier_columns
            if column in X.columns
        ]

        if columns_to_remove:

            print(
                "\nRemoving identifier columns:"
            )

            for column in columns_to_remove:
                print(" -", column)

            X = X.drop(
                columns=columns_to_remove
            )

        # ----------------------------------------------------
        # Encode categorical features
        # ----------------------------------------------------

        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns

        for column in categorical_columns:

            encoder = LabelEncoder()

            X[column] = encoder.fit_transform(
                X[column].astype(str)
            )

        # ----------------------------------------------------
        # Convert features to numeric
        # ----------------------------------------------------

        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        X = X.fillna(
            X.median(numeric_only=True)
        )

        X = X.fillna(0)

        # ----------------------------------------------------
        # Encode target
        # ----------------------------------------------------

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

        print(
            "\nClasses:"
        )

        for index, label in enumerate(
            target_encoder.classes_
        ):
            print(
                f"{index} -> {label}"
            )

        # ----------------------------------------------------
        # Train/Test split
        # ----------------------------------------------------

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )
        )

        # ----------------------------------------------------
        # Scaling
        # ----------------------------------------------------

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

        X_test = scaler.transform(
            X_test
        )

        # ----------------------------------------------------
        # Convert to tensors
        # ----------------------------------------------------

        X_train = torch.tensor(
            X_train,
            dtype=torch.float32
        )

        X_test = torch.tensor(
            X_test,
            dtype=torch.float32
        )

        y_train = torch.tensor(
            y_train,
            dtype=torch.long
        )

        y_test = torch.tensor(
            y_test,
            dtype=torch.long
        )

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            len(target_encoder.classes_),
            True
        )

    # --------------------------------------------------------
    # CASE 2: No target column
    # --------------------------------------------------------

    else:

        print(
            "\nNo target/label column detected."
        )

        print(
            "This dataset will be treated as "
            "normal/benign traffic."
        )

        # Keep numerical features
        X = df.select_dtypes(
            include=[np.number]
        )

        # Remove constant columns
        constant_columns = [
            column
            for column in X.columns
            if X[column].nunique() <= 1
        ]

        if constant_columns:

            print(
                "\nRemoving constant columns:"
            )

            for column in constant_columns:
                print(" -", column)

            X = X.drop(
                columns=constant_columns
            )

        # Replace infinite values
        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Missing values
        X = X.fillna(
            X.median()
        )

        X = X.fillna(0)

        # Split
        X_train, X_test = train_test_split(
            X,
            test_size=0.20,
            random_state=42
        )

        # Scale
        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

        X_test = scaler.transform(
            X_test
        )

        X_train = torch.tensor(
            X_train,
            dtype=torch.float32
        )

        X_test = torch.tensor(
            X_test,
            dtype=torch.float32
        )

        return (
            X_train,
            X_test,
            None,
            None,
            0,
            False
        )


# ============================================================
# TRAIN FUNCTION
# ============================================================

def train(
    model,
    train_loader,
    classification=True,
    epochs=50
):

    model.train()

    if classification:

        criterion = nn.CrossEntropyLoss()

    else:

        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(epochs):

        total_loss = 0

        for batch in train_loader:

            X = batch[0].to(DEVICE)

            optimizer.zero_grad()

            output = model(X)

            if classification:

                y = batch[1].to(DEVICE)

                loss = criterion(
                    output,
                    y
                )

            else:

                loss = criterion(
                    output,
                    X
                )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:

            average_loss = (
                total_loss /
                len(train_loader)
            )

            print(
                f"Epoch "
                f"{epoch + 1:02d}/{epochs} "
                f"Loss: {average_loss:.6f}"
            )


# ============================================================
# TEST FUNCTION
# ============================================================

def test(
    model,
    X_test,
    y_test,
    classification=True
):

    model.eval()

    with torch.no_grad():

        X_test = X_test.to(DEVICE)

        output = model(X_test)

        if classification:

            predictions = torch.argmax(
                output,
                dim=1
            )

            accuracy = (
                predictions.cpu() == y_test
            ).float().mean()

            print("\n========================================")
            print("TEST RESULTS")
            print("========================================")

            print(
                f"Accuracy: "
                f"{accuracy.item() * 100:.2f}%"
            )

        else:

            reconstruction_error = torch.mean(
                (output - X_test) ** 2,
                dim=1
            )

            errors = (
                reconstruction_error
                .cpu()
                .numpy()
            )

            threshold = np.percentile(
                errors,
                95
            )

            anomalies = (
                errors > threshold
            )

            print("\n========================================")
            print("ANOMALY DETECTION RESULTS")
            print("========================================")

            print(
                f"Mean reconstruction error: "
                f"{errors.mean():.6f}"
            )

            print(
                f"Anomaly threshold: "
                f"{threshold:.6f}"
            )

            print(
                f"Normal samples: "
                f"{np.sum(~anomalies)}"
            )

            print(
                f"Anomalous samples: "
                f"{np.sum(anomalies)}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print("       PYTORCH DNN NETWORK ANALYSIS")
    print("========================================")

    # --------------------------------------------------------
    # Select CSV
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        num_classes,
        classification
    ) = preprocess_data(df)

    print("\n========================================")
    print("DATASET INFORMATION")
    print("========================================")

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples :",
        len(X_test)
    )

    print(
        "Input features  :",
        X_train.shape[1]
    )

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    if classification:

        model = DNN(
            input_size=X_train.shape[1],
            output_size=num_classes
        ).to(DEVICE)

        print("\nDNN Architecture:")
        print(model)

        dataset = TensorDataset(
            X_train,
            y_train
        )

        loader = DataLoader(
            dataset,
            batch_size=512,
            shuffle=True
        )

        print("\n========================================")
        print("STARTING TRAINING")
        print("========================================")

        train(
            model,
            loader,
            classification=True,
            epochs=50
        )

        test(
            model,
            X_test,
            y_test,
            classification=True
        )

    # ========================================================
    # AUTOENCODER
    # ========================================================

    else:

        print(
            "\nUsing DNN Autoencoder because "
            "no target column was found."
        )

        model = DNN(
            input_size=X_train.shape[1],
            output_size=X_train.shape[1]
        ).to(DEVICE)

        dataset = TensorDataset(
            X_train
        )

        loader = DataLoader(
            dataset,
            batch_size=512,
            shuffle=True
        )

        print("\nDNN Architecture:")
        print(model)

        print("\n========================================")
        print("STARTING TRAINING")
        print("========================================")

        train(
            model,
            loader,
            classification=False,
            epochs=50
        )

        test(
            model,
            X_test,
            None,
            classification=False
        )

    print("\nProgram completed.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
