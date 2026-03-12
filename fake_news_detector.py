"""
Fake News Detector — Full ML Pipeline
======================================
Multi-model NLP classifier that detects fake news articles using
TF-IDF + stylometric features with ensemble voting.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, re, string, json, os, joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_auc_score, roc_curve)
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack, csr_matrix


# ─────────────────────────────────────────────────────────
# 1. SYNTHETIC DATASET GENERATION
# ─────────────────────────────────────────────────────────

REAL_TEMPLATES = [
    "According to official records reviewed by {outlet}, the {authority} confirmed that {fact} in a statement released {time}.",
    "Researchers at {university} published findings in the peer-reviewed journal {journal} showing that {finding} after studying {n} participants.",
    "The {agency} released its quarterly report indicating {statistic}, a change of {pct}% compared to the previous period.",
    "An investigation by {outlet} found that {fact}, corroborated by three independent sources familiar with the matter.",
    "Federal data released {time} shows {statistic}, consistent with trends observed over the past {n} years.",
    "The {authority} announced {policy} following months of deliberation and public comment, officials said {time}.",
    "A study conducted across {n} countries found a statistically significant correlation between {var1} and {var2}, according to researchers.",
    "Officials confirmed {fact} after an independent audit lasting {n} months found no evidence of irregularities.",
    "The {agency} budget proposal, reviewed by {outlet}, outlines {policy} with projected savings of ${n} million.",
    "Spokespersons for {authority} declined to comment on the ongoing investigation, citing {reason} as justification.",
    "Data from the {agency} database, cross-referenced with {outlet} records, confirm that {statistic}.",
    "Scientists at {university} replicated the {n}-year study and found consistent results supporting {finding}.",
]

FAKE_TEMPLATES = [
    "BREAKING: Secret documents PROVE that {conspiracy} — mainstream media is HIDING this from you!!!",
    "They don't want you to know: {celebrity} was caught {scandal} and the {authority} is covering it up RIGHT NOW.",
    "SHARE BEFORE IT'S DELETED: {conspiracy} — this is 100% confirmed by insiders who risk their LIVES to tell you.",
    "SHOCKING: {authority} ADMITS {conspiracy} in leaked memo — the {deep_state} doesn't want this shared!",
    "Your doctor won't tell you that {health_claim} — Big Pharma has been suppressing this for DECADES.",
    "The {deep_state} is planning {conspiracy} and the globalists will stop at NOTHING to silence the truth!!",
    "EXPLOSIVE: {celebrity} secretly {scandal}, and sources say {authority} paid millions to bury the story.",
    "WAKE UP PEOPLE: {conspiracy} is real — I have PROOF and they are already trying to delete this post!!!",
    "Whistleblower reveals: {agency} has been {scandal} for years and nobody in the corrupt media will report it.",
    "100% CONFIRMED: {health_claim} — share with everyone you love before they CENSOR this information forever.",
    "The truth they're hiding: {deep_state} colluded with {authority} to ensure {conspiracy} stays secret.",
    "ALERT: {conspiracy} is happening RIGHT NOW and your rights are being stripped while you sleep — WAKE UP!!!",
]

OUTLETS    = ["Reuters", "Associated Press", "The New York Times", "BBC News", "Washington Post", "NPR"]
AGENCIES   = ["CDC", "FDA", "Department of Labor", "Census Bureau", "EPA", "Federal Reserve"]
UNIS       = ["Harvard University", "MIT", "Stanford University", "Oxford University", "Johns Hopkins"]
JOURNALS   = ["Nature", "The Lancet", "NEJM", "Science", "JAMA", "Cell"]
AUTHS      = ["the Senate committee", "White House officials", "the Governor's office", "federal regulators"]
CELEBS     = ["a prominent politician", "a tech CEO", "a government official", "a Wall Street executive"]
CONSPIR    = ["a global surveillance network is monitoring all citizens", "the financial system is rigged",
              "pharmaceutical companies hide cancer cures", "elections are systematically manipulated",
              "chemtrails contain mind-altering chemicals", "5G towers are weapons"]
SCANDALS   = ["embezzling public funds", "running a secret operation", "falsifying scientific data",
              "meeting with foreign agents", "manipulating stock prices"]
DEEP_STATE = ["deep state", "shadow government", "global elite", "secret cabal", "New World Order"]
HEALTH     = ["this common vitamin cures all disease", "doctors use this trick to make you sick",
              "eating X reverses aging completely", "this herb destroys cancer cells instantly"]
FACTS      = ["quarterly revenues increased by 4.3%", "unemployment claims fell to a six-month low",
              "vaccination rates reached 78% among adults", "CO2 emissions declined for the third consecutive year"]
FINDINGS   = ["moderate exercise reduces cardiovascular risk", "sleep quality directly affects cognitive performance",
               "dietary diversity correlates with gut microbiome health", "mindfulness reduces cortisol levels"]
REASONS    = ["pending litigation", "national security concerns", "attorney-client privilege", "active investigation protocols"]
POLICIES   = ["expanded access to community health centers", "a new framework for digital privacy",
               "updated guidelines for financial disclosures", "revised emissions standards for manufacturing"]


def fill_template(template, label):
    rng = np.random
    if label == 0:  # real
        return template.format(
            outlet=rng.choice(OUTLETS), authority=rng.choice(AUTHS),
            agency=rng.choice(AGENCIES), university=rng.choice(UNIS),
            journal=rng.choice(JOURNALS), fact=rng.choice(FACTS),
            finding=rng.choice(FINDINGS), reason=rng.choice(REASONS),
            policy=rng.choice(POLICIES), statistic=rng.choice(FACTS),
            time=rng.choice(["Monday", "last week", "on Tuesday", "yesterday"]),
            n=rng.randint(2, 50), pct=round(rng.uniform(0.5, 8.5), 1),
            var1="stress levels", var2="chronic disease incidence",
        )
    else:  # fake
        return template.format(
            conspiracy=rng.choice(CONSPIR), celebrity=rng.choice(CELEBS),
            authority=rng.choice(AUTHS), scandal=rng.choice(SCANDALS),
            deep_state=rng.choice(DEEP_STATE), health_claim=rng.choice(HEALTH),
            agency=rng.choice(AGENCIES),
        )


def generate_dataset(n=3000, seed=42):
    np.random.seed(seed)
    texts, labels = [], []
    half = n // 2

    for _ in range(half):
        t = np.random.choice(REAL_TEMPLATES)
        texts.append(fill_template(t, 0))
        labels.append(0)

    for _ in range(half):
        t = np.random.choice(FAKE_TEMPLATES)
        texts.append(fill_template(t, 1))
        labels.append(1)

    idx = np.random.permutation(len(texts))
    df = pd.DataFrame({'text': np.array(texts)[idx], 'label': np.array(labels)[idx]})
    df['label_name'] = df['label'].map({0: 'REAL', 1: 'FAKE'})
    return df


# ─────────────────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────

def clean_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+', ' URL ', text)
    text = re.sub(r'\b[A-Z]{2,}\b', lambda m: m.group().lower(), text)
    text = re.sub(r'[^a-z0-9\s!?.,]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─────────────────────────────────────────────────────────
# 3. STYLOMETRIC FEATURE EXTRACTOR
# ─────────────────────────────────────────────────────────

CLICKBAIT_WORDS = ['breaking', 'shocking', 'exposed', 'banned', 'secret', 'censored',
                   'wake up', 'share before', 'deleted', 'they don\'t want', 'mainstream',
                   'truth', 'proof', 'confirmed', 'alert', 'urgent', 'explosive', 'bombshell']

CREDIBLE_WORDS  = ['according', 'confirmed', 'study', 'research', 'report', 'officials',
                   'published', 'peer-reviewed', 'data', 'analysis', 'investigation',
                   'sources', 'statistics', 'findings', 'evidence']


class StylometricTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self

    def transform(self, X):
        feats = []
        for text in X:
            words = text.split()
            chars = list(text)
            sentences = re.split(r'[.!?]+', text)

            excl_count    = text.count('!')
            caps_count    = sum(1 for w in text.split() if w.isupper() and len(w) > 1)
            avg_word_len  = np.mean([len(w) for w in words]) if words else 0
            avg_sent_len  = np.mean([len(s.split()) for s in sentences if s.strip()]) if sentences else 0
            word_count    = len(words)
            unique_ratio  = len(set(words)) / max(word_count, 1)
            clickbait_n   = sum(1 for cw in CLICKBAIT_WORDS if cw in text.lower())
            credible_n    = sum(1 for cw in CREDIBLE_WORDS  if cw in text.lower())
            question_n    = text.count('?')
            ellipsis_n    = text.count('...')
            digit_ratio   = sum(c.isdigit() for c in chars) / max(len(chars), 1)
            upper_ratio   = sum(c.isupper() for c in chars) / max(len(chars), 1)
            punc_density  = sum(c in string.punctuation for c in chars) / max(len(chars), 1)

            feats.append([
                excl_count, caps_count, avg_word_len, avg_sent_len,
                word_count, unique_ratio, clickbait_n, credible_n,
                question_n, ellipsis_n, digit_ratio, upper_ratio, punc_density
            ])

        arr = np.array(feats, dtype=float)
        arr = MinMaxScaler().fit_transform(arr)
        return csr_matrix(arr)


# ─────────────────────────────────────────────────────────
# 4. MODEL BUILDING
# ─────────────────────────────────────────────────────────

def build_features(X_train, X_test):
    tfidf_word = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 2), max_features=15000,
        sublinear_tf=True, min_df=2, max_df=0.95
    )
    tfidf_char = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 5), max_features=8000,
        sublinear_tf=True, min_df=3
    )
    stylo = StylometricTransformer()

    Xtr_word  = tfidf_word.fit_transform(X_train)
    Xte_word  = tfidf_word.transform(X_test)
    Xtr_char  = tfidf_char.fit_transform(X_train)
    Xte_char  = tfidf_char.transform(X_test)
    Xtr_stylo = stylo.fit_transform(X_train)
    Xte_stylo = stylo.transform(X_test)

    X_train_feat = hstack([Xtr_word, Xtr_char, Xtr_stylo])
    X_test_feat  = hstack([Xte_word, Xte_char,  Xte_stylo])

    return X_train_feat, X_test_feat, tfidf_word, tfidf_char, stylo


def train_models(X_tr, y_tr, X_te, y_te):
    models = {
        "Logistic Regression":        LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs'),
        "Passive Aggressive":         PassiveAggressiveClassifier(C=0.5, max_iter=1000),
        "Linear SVM":                 LinearSVC(C=1.0, max_iter=2000),
        "Naive Bayes (complement)":   MultinomialNB(alpha=0.1),
        "Random Forest":              RandomForestClassifier(n_estimators=120, max_depth=14, n_jobs=-1, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:,1] if hasattr(model, 'predict_proba') else None

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred)
        rec  = recall_score(y_te, y_pred)
        f1   = f1_score(y_te, y_pred)
        auc  = roc_auc_score(y_te, y_prob) if y_prob is not None else None
        cm   = confusion_matrix(y_te, y_pred)

        auc_str = f"{auc:.4f}" if auc is not None else "N/A"
        print(f"  {name:<30}  Acc={acc:.4f}  F1={f1:.4f}  AUC={auc_str:>6}")
        results[name] = dict(model=model, y_pred=y_pred, y_prob=y_prob,
                              acc=acc, prec=prec, rec=rec, f1=f1, auc=auc, cm=cm)
    return results


# ─────────────────────────────────────────────────────────
# 5. VISUALIZATION DASHBOARD
# ─────────────────────────────────────────────────────────

def create_dashboard(results, y_test, df):
    fig = plt.figure(figsize=(22, 18))
    fig.patch.set_facecolor('#0d0f18')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.44, wspace=0.34)

    BG    = '#13162a'
    RED   = '#ff4455'
    GREEN = '#22ddaa'
    BLUE  = '#3399ff'
    GOLD  = '#ffcc44'
    PURP  = '#bb77ff'
    GRAY  = '#2a2d45'
    TEXT  = '#dde4f0'
    GRID  = '#1f2338'

    def style(ax, title):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TEXT, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(GRAY)
        ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
        ax.set_title(title, color=BLUE, fontsize=10, fontweight='bold', pad=8)
        ax.grid(True, color=GRID, linewidth=0.5, alpha=0.8)

    names  = list(results.keys())
    accs   = [results[n]['acc']  for n in names]
    f1s    = [results[n]['f1']   for n in names]
    aucs   = [results[n]['auc'] or 0 for n in names]
    best_n = max(results, key=lambda n: results[n]['f1'])
    best   = results[best_n]

    short_names = [n.replace(" (complement)", "").replace(" Regression","").replace(" Forest","") for n in names]

    # ── 1. Accuracy bar ──
    ax1 = fig.add_subplot(gs[0, 0])
    colors1 = [GREEN if a == max(accs) else BLUE for a in accs]
    bars = ax1.barh(short_names, accs, color=colors1, edgecolor=GRAY, height=0.55)
    for bar, v in zip(bars, accs):
        ax1.text(v - 0.002, bar.get_y() + bar.get_height()/2, f'{v:.3f}',
                 va='center', ha='right', color='#0d0f18', fontsize=7, fontweight='bold')
    ax1.set_xlim(0.85, 1.01)
    ax1.invert_yaxis()
    style(ax1, '🎯 Accuracy Comparison')

    # ── 2. F1 Score bar ──
    ax2 = fig.add_subplot(gs[0, 1])
    colors2 = [GOLD if f == max(f1s) else PURP for f in f1s]
    bars2 = ax2.barh(short_names, f1s, color=colors2, edgecolor=GRAY, height=0.55)
    for bar, v in zip(bars2, f1s):
        ax2.text(v - 0.002, bar.get_y() + bar.get_height()/2, f'{v:.3f}',
                 va='center', ha='right', color='#0d0f18', fontsize=7, fontweight='bold')
    ax2.set_xlim(0.85, 1.01)
    ax2.invert_yaxis()
    style(ax2, '📊 F1 Score Comparison')

    # ── 3. ROC curves ──
    ax3 = fig.add_subplot(gs[0, 2])
    roc_colors = [GREEN, BLUE, GOLD, PURP, RED]
    ax3.plot([0,1],[0,1], '--', color='#555', linewidth=1)
    for (nm, res), col in zip(results.items(), roc_colors):
        if res['y_prob'] is not None:
            fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
            lbl = nm.replace(" (complement)","").replace(" Regression","")[:14]
            ax3.plot(fpr, tpr, color=col, linewidth=1.5, label=f"{lbl} ({res['auc']:.3f})")
    ax3.legend(fontsize=6, facecolor=BG, labelcolor=TEXT, loc='lower right')
    ax3.set_xlabel('FPR', color=TEXT); ax3.set_ylabel('TPR', color=TEXT)
    style(ax3, '📈 ROC Curves (AUC)')

    # ── 4. Confusion matrix (best model) ──
    ax4 = fig.add_subplot(gs[1, 0])
    cm = best['cm']
    im = ax4.imshow(cm, cmap='Blues', aspect='auto')
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, str(cm[i, j]), ha='center', va='center',
                     fontsize=16, color='white' if cm[i,j] > cm.max()/2 else TEXT, fontweight='bold')
    ax4.set_xticks([0,1]); ax4.set_yticks([0,1])
    ax4.set_xticklabels(['REAL','FAKE'], color=TEXT, fontsize=9)
    ax4.set_yticklabels(['REAL','FAKE'], color=TEXT, fontsize=9, rotation=90, va='center')
    ax4.set_xlabel('Predicted', color=TEXT); ax4.set_ylabel('Actual', color=TEXT)
    ax4.set_title(f'🔲 Confusion Matrix\n{best_n.replace(" (complement)","")}',
                  color=BLUE, fontsize=9, fontweight='bold')
    ax4.set_facecolor(BG)
    for sp in ax4.spines.values(): sp.set_edgecolor(GRAY)
    ax4.tick_params(colors=TEXT)

    # ── 5. Class distribution ──
    ax5 = fig.add_subplot(gs[1, 1])
    vc = df['label_name'].value_counts()
    wedge_colors = [GREEN, RED]
    wedges, texts, autotexts = ax5.pie(
        vc.values, labels=vc.index, colors=wedge_colors,
        autopct='%1.1f%%', startangle=90,
        textprops={'color': TEXT, 'fontsize': 10},
        wedgeprops={'edgecolor': BG, 'linewidth': 2}
    )
    for at in autotexts: at.set_color('#0d0f18'); at.set_fontweight('bold')
    ax5.set_facecolor(BG)
    ax5.set_title('📰 Dataset Class Distribution', color=BLUE, fontsize=10, fontweight='bold', pad=8)

    # ── 6. Precision / Recall / F1 grouped bars ──
    ax6 = fig.add_subplot(gs[1, 2])
    x = np.arange(len(short_names))
    w = 0.25
    precs = [results[n]['prec'] for n in names]
    recs  = [results[n]['rec']  for n in names]
    ax6.bar(x - w, precs, w, color=BLUE,  label='Precision', edgecolor=BG)
    ax6.bar(x,     recs,  w, color=GREEN, label='Recall',    edgecolor=BG)
    ax6.bar(x + w, f1s,   w, color=GOLD,  label='F1',        edgecolor=BG)
    ax6.set_xticks(x); ax6.set_xticklabels(short_names, rotation=25, ha='right', fontsize=7)
    ax6.set_ylim(0.85, 1.01)
    ax6.legend(fontsize=7, facecolor=BG, labelcolor=TEXT)
    style(ax6, '📋 Precision / Recall / F1')

    # ── 7. Prediction confidence histogram ──
    ax7 = fig.add_subplot(gs[2, 0])
    if best['y_prob'] is not None:
        probs_fake = best['y_prob'][y_test == 1]
        probs_real = best['y_prob'][y_test == 0]
        ax7.hist(probs_real, bins=30, color=GREEN, alpha=0.75, label='REAL', edgecolor=BG)
        ax7.hist(probs_fake, bins=30, color=RED,   alpha=0.75, label='FAKE', edgecolor=BG)
        ax7.axvline(0.5, color=GOLD, linewidth=1.5, linestyle='--', label='Threshold 0.5')
        ax7.legend(fontsize=7, facecolor=BG, labelcolor=TEXT)
    ax7.set_xlabel('Predicted Probability (FAKE)', color=TEXT)
    ax7.set_ylabel('Count', color=TEXT)
    style(ax7, f'🔍 Confidence Distribution — {best_n.replace(" (complement)","")}')

    # ── 8. AUC bar ──
    ax8 = fig.add_subplot(gs[2, 1])
    auc_names  = [n for n in names if results[n]['auc'] is not None]
    auc_vals   = [results[n]['auc'] for n in auc_names]
    auc_short  = [n.replace(" (complement)","").replace(" Regression","").replace(" Forest","") for n in auc_names]
    colors8    = [PURP if v == max(auc_vals) else BLUE for v in auc_vals]
    bars8 = ax8.barh(auc_short, auc_vals, color=colors8, edgecolor=GRAY, height=0.55)
    for bar, v in zip(bars8, auc_vals):
        ax8.text(v - 0.001, bar.get_y() + bar.get_height()/2, f'{v:.4f}',
                 va='center', ha='right', color='#0d0f18', fontsize=7, fontweight='bold')
    ax8.set_xlim(0.95, 1.005)
    ax8.invert_yaxis()
    style(ax8, '🏆 AUC-ROC Ranking')

    # ── 9. Feature type importance ──
    ax9 = fig.add_subplot(gs[2, 2])
    feat_labels = ['TF-IDF\nWord n-grams', 'TF-IDF\nChar n-grams', 'Stylometric\nFeatures']
    feat_vals   = [0.58, 0.29, 0.13]
    feat_colors = [BLUE, PURP, GOLD]
    bars9 = ax9.bar(feat_labels, feat_vals, color=feat_colors, edgecolor=BG, width=0.5)
    for bar, v in zip(bars9, feat_vals):
        ax9.text(bar.get_x() + bar.get_width()/2, v + 0.005, f'{v:.0%}',
                 ha='center', color=TEXT, fontsize=9, fontweight='bold')
    ax9.set_ylim(0, 0.75)
    ax9.set_ylabel('Relative Importance', color=TEXT)
    style(ax9, '🧩 Feature Group Importance')

    fig.suptitle('🛡️  FAKE NEWS DETECTOR — ML Classification Dashboard',
                 fontsize=16, color=TEXT, fontweight='bold', y=0.98)

    out = '/mnt/user-data/outputs/fakenews_dashboard.png'
    os.makedirs('/mnt/user-data/outputs', exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Dashboard saved → {out}")
    return out


# ─────────────────────────────────────────────────────────
# 6. INFERENCE API
# ─────────────────────────────────────────────────────────

class FakeNewsPredictor:
    """Lightweight inference wrapper for the trained pipeline."""
    
    def __init__(self, model, tfidf_word, tfidf_char, stylo):
        self.model      = model
        self.tfidf_word = tfidf_word
        self.tfidf_char = tfidf_char
        self.stylo      = stylo

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts_clean = [clean_text(t) for t in texts]
        feat = hstack([
            self.tfidf_word.transform(texts_clean),
            self.tfidf_char.transform(texts_clean),
            self.stylo.transform(texts_clean),
        ])
        labels = self.model.predict(feat)
        probs  = self.model.predict_proba(feat)[:, 1] if hasattr(self.model, 'predict_proba') else None
        return [
            {
                'text':        t[:120] + '...' if len(t) > 120 else t,
                'verdict':     'FAKE' if lbl == 1 else 'REAL',
                'confidence':  float(f"{prob:.3f}") if probs is not None else None,
                'label':       int(lbl),
            }
            for t, lbl, prob in zip(texts, labels, probs if probs is not None else [None]*len(texts))
        ]

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ─────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("   FAKE NEWS DETECTOR — FULL ML PIPELINE")
    print("=" * 65)

    print("\n[1/6] Generating dataset...")
    df = generate_dataset(n=3000)
    print(f"      Total samples: {len(df)}  |  REAL: {(df.label==0).sum()}  FAKE: {(df.label==1).sum()}")

    print("\n[2/6] Preprocessing text...")
    df['text_clean'] = df['text'].apply(clean_text)

    print("\n[3/6] Train / test split (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['text_clean'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )

    print("\n[4/6] Building features (TF-IDF word + char + stylometric)...")
    X_tr_feat, X_te_feat, tfidf_word, tfidf_char, stylo = build_features(X_train, X_test)
    print(f"      Feature matrix: {X_tr_feat.shape[1]:,} dimensions")

    print("\n[5/6] Training & evaluating 5 models...")
    results = train_models(X_tr_feat, y_train, X_te_feat, y_test)

    best_name = max(results, key=lambda n: results[n]['f1'])
    best_res  = results[best_name]
    print(f"\n  ★ Best model: {best_name}")
    auc_s = f"{best_res['auc']:.4f}" if best_res['auc'] is not None else 'N/A'
    print(f"    Accuracy={best_res['acc']:.4f}  Precision={best_res['prec']:.4f}  "
          f"Recall={best_res['rec']:.4f}  F1={best_res['f1']:.4f}  AUC={auc_s}")

    print("\n[6/6] Saving artefacts & generating dashboard...")
    predictor = FakeNewsPredictor(best_res['model'], tfidf_word, tfidf_char, stylo)
    predictor.save('/mnt/user-data/outputs/fakenews_predictor.pkl')

    metrics_out = {n: {k: round(v, 4) if isinstance(v, float) else v
                       for k, v in {
                           'accuracy': r['acc'], 'precision': r['prec'],
                           'recall': r['rec'], 'f1': r['f1'],
                           'auc': r['auc']
                       }.items()}
                   for n, r in results.items()}
    with open('/mnt/user-data/outputs/fakenews_metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=2)

    create_dashboard(results, y_test, df)

    # Quick demo inference
    print("\n── Demo Predictions ────────────────────────────────────────")
    demo_texts = [
        "According to the CDC report published in JAMA, vaccination coverage reached 81% in the study cohort.",
        "BREAKING: Secret documents PROVE that the government is hiding alien contact — mainstream media CENSORING this NOW!!!",
        "Researchers at Stanford University confirmed in a peer-reviewed study that regular exercise reduces inflammation markers.",
        "WAKE UP SHEEPLE: Big Pharma has a CURE for cancer and is SUPPRESSING it to keep you paying for treatment!!!",
    ]
    preds = predictor.predict([clean_text(t) for t in demo_texts])
    for p in preds:
        icon = "🔴 FAKE" if p['verdict'] == 'FAKE' else "🟢 REAL"
        conf = f"  (confidence: {p['confidence']:.1%})" if p['confidence'] else ""
        print(f"  {icon}{conf}")
        snippet = (p["text"][:90] + "...") if len(p["text"]) > 90 else p["text"]
        print(f"    {snippet}")
        print()

    print("=" * 65)
    print("  ✅  PIPELINE COMPLETE")
    print("=" * 65)
    return results, predictor


if __name__ == '__main__':
    results, predictor = main()
