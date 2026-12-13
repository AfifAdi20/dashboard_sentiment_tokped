from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'tokopedia_product_reviews_2025.csv'
MODEL_DIR = ROOT/'models'; REPORT_DIR = ROOT/'reports'
MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
USE_STEMMING = False  # Ubah True setelah Sastrawi terpasang; lalu latih ulang model.

df = pd.read_csv(DATA)
# Review text is the only model input. rating is deliberately excluded to avoid target leakage.
df = df.dropna(subset=['review_text','sentiment_label']).copy()
df['clean_review'] = df['review_text'].map(lambda x: clean_text(x, USE_STEMMING))
df = df[df['clean_review'].str.strip().ne('')].copy()
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'], df['sentiment_label'], test_size=0.20,
    random_state=RANDOM_STATE, stratify=df['sentiment_label'])
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000,
                             sublinear_tf=True, max_df=0.98)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = RandomForestClassifier(n_estimators=120, max_features='sqrt',
    min_samples_leaf=2, class_weight='balanced_subsample',
    random_state=RANDOM_STATE, n_jobs=-1)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
labels = ['negative','neutral','positive']
report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, y_pred, labels=labels)
metrics = {
    'dataset_rows_used': int(len(df)), 'train_rows': int(len(X_train)), 'test_rows': int(len(X_test)),
    'random_state': RANDOM_STATE, 'test_size': 0.20, 'tfidf_features': int(X_train_vec.shape[1]),
    'tfidf': {'ngram_range':[1,2], 'min_df':2, 'max_features':30000, 'sublinear_tf':True, 'max_df':0.98},
    'random_forest': {'n_estimators':120, 'max_features':'sqrt', 'min_samples_leaf':2, 'class_weight':'balanced_subsample'},
    'stemming_enabled': USE_STEMMING, 'accuracy': float(accuracy_score(y_test,y_pred)),
    'macro_f1': float(f1_score(y_test,y_pred,average='macro')), 'weighted_f1': float(f1_score(y_test,y_pred,average='weighted')),
    'classification_report': report, 'confusion_matrix': cm.tolist(), 'labels': labels
}
(REPORT_DIR/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
dump({'vectorizer':vectorizer,'model':model,'use_stemming':USE_STEMMING}, MODEL_DIR/'sentiment_model.joblib', compress=3)
fig, ax = plt.subplots(figsize=(6,5))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Confusion Matrix - Random Forest'); fig.tight_layout(); fig.savefig(REPORT_DIR/'confusion_matrix.png',dpi=160); plt.close(fig)
# Top features by mean decrease in impurity. Interpret cautiously for correlated TF-IDF features.
imp = pd.DataFrame({'term':vectorizer.get_feature_names_out(),'importance':model.feature_importances_}).sort_values('importance',ascending=False).head(25)
imp.to_csv(REPORT_DIR/'top_features.csv',index=False)
fig, ax = plt.subplots(figsize=(9,7)); imp.sort_values('importance').plot.barh(x='term',y='importance',ax=ax,legend=False)
ax.set_title('25 Fitur TF-IDF Terpenting - Random Forest'); ax.set_xlabel('Feature importance'); fig.tight_layout(); fig.savefig(REPORT_DIR/'feature_importance.png',dpi=160); plt.close(fig)
print(json.dumps({'accuracy':metrics['accuracy'],'macro_f1':metrics['macro_f1'],'weighted_f1':metrics['weighted_f1'],'report':report,'confusion_matrix':cm.tolist()},indent=2))
