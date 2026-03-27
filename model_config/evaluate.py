import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from model_config import classifier
from model_config.testing import load_model_tokenizer

def main():
    print("Loading Data...")
    df = classifier.loading_and_preprocessing()
    
    texts = df['review'].values
    labels = df['feedback'].values
    
    print("Loading Model and Tokenizer...")
    model, tokenizer = load_model_tokenizer()
    
    if model is None or tokenizer is None:
        print("Model or Tokenizer not correctly loaded!")
        return
        
    print("Vectorizing text...")
    X = classifier.data_preparation(texts, tokenizer)
    X = np.array(X)
    y = np.array(labels)
    
    print("Isolating Test Set...")
    # Using the exact same seed and test size as training.py
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Evaluating Model on Test Set...")
    loss, accuracy_keras = model.evaluate(X_test, y_test, verbose=0)
    
    print("Generating Predictions...")
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40)
    print("MODEL EVALUATION RESULTS")
    print("="*40)
    print(f"Loss             : {loss:.4f}")
    print(f"Accuracy         : {acc:.4f}")
    print(f"Precision        : {prec:.4f}")
    print(f"Recall           : {rec:.4f}")
    print(f"F1-Score         : {f1:.4f}")
    print("-" * 40)
    print("Confusion Matrix:")
    print(f"True Negatives (TN): {cm[0][0]:>6}")
    print(f"False Positives(FP): {cm[0][1]:>6}")
    print(f"False Negatives(FN): {cm[1][0]:>6}")
    print(f"True Positives (TP): {cm[1][1]:>6}")
    print("-" * 40)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))
    print("="*40)

if __name__ == "__main__":
    main()
