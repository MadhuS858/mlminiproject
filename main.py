import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    silhouette_score
)

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier
)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("student-mat.csv")

print("\nDataset Loaded Successfully\n")

# ==========================
# Create Weak Area Labels
# ==========================

def weak_area(g3):

    if g3 < 10:
        return "Aptitude"

    elif g3 < 14:
        return "Coding"

    else:
        return "Communication"

df["weak_area"] = df["G3"].apply(weak_area)

# ==========================
# Select Features
# ==========================

X = df[["studytime","failures","G1","G2"]]

# ==========================
# Standardization
# ==========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================
# Find Best K
# ==========================

best_k = 2
best_score = -1

for k in range(2,6):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        clusters
    )

    if score > best_score:

        best_score = score
        best_k = k

print("Best K:",best_k)

# ==========================
# Final KMeans
# ==========================

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(
    X_scaled
)

X["cluster"] = clusters

# ==========================
# Encode Labels
# ==========================

encoder = LabelEncoder()

y = encoder.fit_transform(
    df["weak_area"]
)

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)

# ==========================
# Models
# ==========================

dt = DecisionTreeClassifier()

rf = RandomForestClassifier()

lr = LogisticRegression(
    max_iter=1000
)

stack_model = StackingClassifier(

    estimators=[

        ("dt",dt),
        ("rf",rf),
        ("lr",lr)

    ],

    final_estimator=LogisticRegression()

)

# ==========================
# Train Model
# ==========================

stack_model.fit(
    X_train,
    y_train
)

# ==========================
# Predictions
# ==========================

train_pred = stack_model.predict(
    X_train
)

test_pred = stack_model.predict(
    X_test
)

# ==========================
# Accuracy
# ==========================

train_acc = accuracy_score(
    y_train,
    train_pred
)

test_acc = accuracy_score(
    y_test,
    test_pred
)

print("\nTraining Accuracy:",
      train_acc)

print("Testing Accuracy:",
      test_acc)

# ==========================
# Cross Validation
# ==========================

cv = cross_val_score(
    stack_model,
    X,
    y,
    cv=5
)

print("\nCross Validation Accuracy:",
      cv.mean())

# ==========================
# Classification Report
# ==========================

print("\nClassification Report:\n")

print(

classification_report(

    y_test,
    test_pred,
    target_names=encoder.classes_

)

)

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(
    y_test,
    test_pred
)

print("\nConfusion Matrix:\n")

print(cm)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,
    display_labels=encoder.classes_

)

disp.plot(cmap="Blues")

plt.title(
    "Confusion Matrix of Proposed Stacking Ensemble Model"
)

plt.show()

# ==========================
# Sample Prediction
# ==========================

sample = np.array(

[[2,1,11,12,1]]

)

prediction = stack_model.predict(
    sample
)

predicted_class = encoder.inverse_transform(
    prediction
)

print("\nPredicted Weak Area:",
      predicted_class[0])

# ==========================
# Suggestion
# ==========================

if predicted_class[0]=="Coding":

    print(
    "Suggestion: Practice programming problems daily and revise technical concepts."
    )

elif predicted_class[0]=="Aptitude":

    print(
    "Suggestion: Improve quantitative aptitude and reasoning skills."
    )

else:

    print(
    "Suggestion: Improve communication and presentation skills."
    )

# ==========================
# Accuracy Graph
# ==========================

labels = [

"Training",
"Testing",
"Cross Validation"

]

values = [

train_acc,
test_acc,
cv.mean()

]

plt.figure()

plt.bar(
labels,
values
)

plt.ylabel(
"Accuracy"
)

plt.title(
"Accuracy Comparison of Proposed Hybrid Model"
)

plt.show()