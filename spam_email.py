"""
╔══════════════════════════════════════════════════════════════╗
║      SPAM EMAIL DETECTION — Machine Learning with Scikit-Learn ║
║      Model: Naive Bayes + TF-IDF Vectorization               ║
╚══════════════════════════════════════════════════════════════╝

PIPELINE:
  1. Dataset Creation / Loading
  2. Text Preprocessing & Feature Extraction (TF-IDF)
  3. Train/Test Split
  4. Model Training (MultinomialNB + Logistic Regression + SVM)
  5. Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
  6. Prediction on New Emails
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

print("=" * 65)
print("  SPAM EMAIL DETECTION — ML Model (Scikit-Learn)")
print("=" * 65)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: DATASET
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 1] Building Dataset...")

emails = [
    # SPAM (label = 1)
    ("Congratulations! You've won a FREE iPhone 14! Click NOW to claim!", 1),
    ("URGENT: Your bank account has been suspended. Verify immediately!", 1),
    ("Get rich quick! Make $5000/day working from home. No experience needed!", 1),
    ("FREE Viagra! Buy 2 get 3 FREE! Lowest prices guaranteed!", 1),
    ("You are selected for a $1,000,000 lottery. Send your details now.", 1),
    ("LIMITED OFFER: 90% OFF all medicines! Order now before it expires!", 1),
    ("Dear winner, you've been chosen for a cash prize. Click here!", 1),
    ("Increase your size! Guaranteed results in 7 days. Buy now!", 1),
    ("Hot singles in your area! Click to meet them tonight!", 1),
    ("Your PayPal account needs verification. Login here immediately!", 1),
    ("WIN WIN WIN! You are our lucky customer. Claim $500 gift card!", 1),
    ("Make money fast! Join our MLM program and earn thousands!", 1),
    ("FREE credit score check! No credit card required. Apply now!", 1),
    ("ALERT: Suspicious login detected. Reset your password here.", 1),
    ("Earn $200/hr from home. Thousands already doing it. Start today!", 1),
    ("Buy cheap rolex watches online. 80% discount. Limited stock!", 1),
    ("Your email ID won GBP 500,000 in UK lottery. Contact agent.", 1),
    ("Lose 30 pounds in 30 days! Doctor approved weight loss pill!", 1),
    ("Investment opportunity! 300% returns guaranteed. Act fast!", 1),
    ("Click here to unsubscribe and claim your free gift card now!", 1),

    # HAM (label = 0)
    ("Hi John, please find attached the meeting agenda for tomorrow.", 0),
    ("The project deadline has been moved to next Friday. Please update.", 0),
    ("Can we schedule a call to discuss the quarterly report results?", 0),
    ("Happy birthday! Hope you have a wonderful day with your family.", 0),
    ("Reminder: team lunch is at 12:30 PM in the conference room.", 0),
    ("I've reviewed your pull request and left some comments. LGTM!", 0),
    ("Please submit your timesheet before end of day on Friday.", 0),
    ("The server maintenance is scheduled for Sunday 2-4 AM.", 0),
    ("Your package has been shipped and will arrive in 3-5 business days.", 0),
    ("Thanks for attending the workshop. Here are the slides we covered.", 0),
    ("Can you please review this document and share your feedback?", 0),
    ("We need to reschedule our 3pm meeting. Are you free at 4pm?", 0),
    ("The quarterly results were impressive. Great work by the team!", 0),
    ("I'm working from home today. Call me if you need anything urgent.", 0),
    ("Please confirm your attendance for the annual company dinner.", 0),
    ("New employee onboarding session is this Monday at 9 AM in HR.", 0),
    ("Attached is the invoice for last month's services. Net 30 terms.", 0),
    ("The client approved the proposal. Let's start planning next steps.", 0),
    ("Your subscription to the newsletter has been confirmed. Welcome!", 0),
    ("Just checking in — how is the migration project coming along?", 0),
    ("Coffee machine on 2nd floor is fixed. Sorry for the inconvenience.", 0),
    ("Great presentation today! The stakeholders were very impressed.", 0),
    ("Can you share the login credentials for the staging server?", 0),
    ("The team has been assigned to the new product roadmap session.", 0),
    ("Kindly fill out the employee satisfaction survey by this Friday.", 0),
]

df = pd.DataFrame(emails, columns=["text", "label"])
print(f"   Total emails   : {len(df)}")
print(f"   Spam  (label=1): {df['label'].sum()}")
print(f"   Ham   (label=0): {(df['label']==0).sum()}")
print(f"\n   Sample rows:")
print(df[["text","label"]].head(4).to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: FEATURE EXTRACTION — TF-IDF
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 2] TF-IDF Feature Extraction...")

tfidf = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_features=500,
    sublinear_tf=True
)

X = tfidf.fit_transform(df["text"])
y = df["label"].values

print(f"   Vocabulary size : {len(tfidf.vocabulary_)} features")
print(f"   Feature matrix  : {X.shape[0]} samples × {X.shape[1]} features")
print(f"   Sparsity        : {(1 - X.nnz / (X.shape[0]*X.shape[1]))*100:.1f}%")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 3] Train / Test Split (80% / 20%)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training samples : {X_train.shape[0]}")
print(f"   Testing  samples : {X_test.shape[0]}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4: MODEL TRAINING
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 4] Training 3 Models...")

models = {
    "Naive Bayes (MultinomialNB)": MultinomialNB(alpha=0.1),
    "Logistic Regression":         LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Linear SVM":                  LinearSVC(C=1.0, max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1')
    results[name] = {
        "model":     model,
        "y_pred":    y_pred,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "cv_f1":     cv_scores.mean(),
        "cm":        confusion_matrix(y_test, y_pred),
    }
    print(f"   ✓ {name} trained")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 5: EVALUATION
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 5] Model Evaluation")
print("=" * 65)
print(f"  {'Model':<30} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'CV-F1':>6}")
print("  " + "-" * 63)

for name, r in results.items():
    print(f"  {name:<30} {r['accuracy']:>6.3f} {r['precision']:>6.3f} "
          f"{r['recall']:>6.3f} {r['f1']:>6.3f} {r['cv_f1']:>6.3f}")

print("=" * 65)

# Best model
best_name = max(results, key=lambda k: results[k]['f1'])
best = results[best_name]
print(f"\n  Best Model: {best_name}  (F1 = {best['f1']:.3f})\n")

# Detailed classification report
print("  Classification Report — Best Model:")
print("  " + "-" * 45)
report = classification_report(y_test, best["y_pred"],
                                target_names=["Ham (0)", "Spam (1)"])
for line in report.split('\n'):
    print("  " + line)

# Confusion matrix
cm = best["cm"]
print(f"\n  Confusion Matrix ({best_name}):")
print(f"  {'':15} Predicted Ham  Predicted Spam")
print(f"  {'Actual Ham':<15} {cm[0][0]:^13} {cm[0][1]:^14}")
print(f"  {'Actual Spam':<15} {cm[1][0]:^13} {cm[1][1]:^14}")
print(f"\n  TP={cm[1][1]}  FP={cm[0][1]}  FN={cm[1][0]}  TN={cm[0][0]}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 6: PREDICTION ON NEW EMAILS
# ──────────────────────────────────────────────────────────────────────────────
print("\n[STEP 6] Predicting New Emails...")
print("=" * 65)

test_emails = [
    "WINNER! You've been selected for a FREE $500 Amazon gift card!",
    "Hi Sarah, can we meet tomorrow to go over the project timeline?",
    "URGENT: Your account will be closed unless you verify NOW!",
    "Please review the attached report before the board meeting.",
    "Earn $10,000 a week from home with no experience required!",
    "The team standup has been moved to 10 AM. Please join on Zoom.",
]

best_model   = best["model"]
label_map    = {0: "HAM  ✅", 1: "SPAM 🚫"}

for email in test_emails:
    vec  = tfidf.transform([email])
    pred = best_model.predict(vec)[0]
    # Get probability if available
    try:
        prob = best_model.predict_proba(vec)[0][pred]
        conf = f"({prob*100:.1f}% conf)"
    except AttributeError:
        conf = ""
    print(f"  [{label_map[pred]}] {conf}")
    print(f"    \"{email[:62]}{'...' if len(email)>62 else ''}\"")
    print()

print("=" * 65)
print("  ✅ Spam Email Detection Model — Complete!")
print("=" * 65)