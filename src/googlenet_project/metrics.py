import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def calculate_metrics(true_labels, predictions, class_names):
    return {
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_f1": float(f1_score(true_labels, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(true_labels, predictions, labels=np.arange(len(class_names))).tolist(),
        "classification_report": classification_report(true_labels, 
                                                       predictions, 
                                                       labels=np.arange(len(class_names)), 
                                                       target_names=class_names, 
                                                       digits=4, 
                                                       zero_division=0)
    }