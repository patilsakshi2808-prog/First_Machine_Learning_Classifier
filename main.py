from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Fix: Handle environments where __file__ is not defined (like Jupyter/Colab)
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    # 1. Load the built-in Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(
        {i: name for i, name in enumerate(iris.target_names)}
    )

    print("=" * 60)
    print("FIRST MACHINE LEARNING CLASSIFIER")
    print("=" * 60)
    print("\nDATASET PREVIEW")
    print(df.head())
    print("\nDATASET SHAPE:", df.shape)
    print("\nMISSING VALUES:")
    print(df.isnull().sum())

    # 2. Select features (X) and target (y)
    X = df[iris.feature_names]
    y = df["target"]

    # 3. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Train a Decision Tree Classifier
    model = DecisionTreeClassifier(
        criterion="gini", max_depth=3, random_state=42
    )
    model.fit(X_train, y_train)

    # 5. Make predictions and evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\nTRAINING ROWS:", len(X_train))
    print("TESTING ROWS:", len(X_test))
    print(f"\nMODEL ACCURACY: {accuracy:.2%}")
    print("\nCONFUSION MATRIX:")
    print(cm)
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # Save predictions
    predictions = X_test.copy()
    predictions["actual_species"] = [iris.target_names[i] for i in y_test]
    predictions["predicted_species"] = [iris.target_names[i] for i in y_pred]
    predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # Save metrics
    with open(OUTPUT_DIR / "model_metrics.txt", "w", encoding="utf-8") as file:
        file.write(f"Decision Tree Classifier Accuracy: {accuracy:.2%}\n\n")
        file.write("Confusion Matrix:\n")
        file.write(str(cm))
        file.write("\n\nClassification Report:\n")
        file.write(classification_report(
            y_test, y_pred, target_names=iris.target_names
        ))

    # Save confusion matrix chart
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix - Iris Classification")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks(range(len(iris.target_names)), iris.target_names, rotation=20)
    ax.set_yticks(range(len(iris.target_names)), iris.target_names)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, cm[row, col], ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Save decision tree visualization
    fig, ax = plt.subplots(figsize=(15, 8))
    plot_tree(
        model,
        feature_names=iris.feature_names,
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        ax=ax
    )
    ax.set_title("Decision Tree Classifier")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "decision_tree.png", dpi=150)
    plt.close(fig)

    print("\nFILES SAVED IN:", OUTPUT_DIR)
    print("- predictions.csv")
    print("- model_metrics.txt")
    print("- confusion_matrix.png")
    print("- decision_tree.png")
    print("\nPROJECT COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()