from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'tokopedia_product_reviews_2025.csv'
OUT = ROOT / 'reports'
OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA)
original_column_count = len(df.columns)
df['review_date'] = pd.to_datetime(df['review_date'], errors='coerce')
df['review_length'] = df['review_text'].fillna('').astype(str).str.len()

summary = {
    'rows': len(df), 'columns': original_column_count,
    'duplicate_rows': int(df.duplicated().sum()),
    'missing_values': {k:int(v) for k,v in df.isna().sum().items()},
    'unique_products': int(df['product_id'].nunique()),
    'unique_shops': int(df['shop_id'].nunique()),
    'unique_categories': int(df['product_category'].nunique()),
    'date_min': str(df['review_date'].min().date()),
    'date_max': str(df['review_date'].max().date()),
    'mean_review_length': float(df['review_length'].mean()),
}
(OUT/'eda_summary.json').write_text(pd.Series(summary).to_json(indent=2), encoding='utf-8')
df['sentiment_label'].value_counts().rename_axis('sentiment').reset_index(name='count').to_csv(OUT/'sentiment_distribution.csv',index=False)
df.groupby('product_category').agg(review_count=('review_id','count'),avg_rating=('rating','mean'),negative_count=('sentiment_label',lambda s:(s=='negative').sum())).reset_index().to_csv(OUT/'category_summary.csv',index=False)
df.groupby(df['review_date'].dt.to_period('M')).size().rename('review_count').reset_index().assign(month=lambda x:x['review_date'].astype(str)).drop(columns='review_date').to_csv(OUT/'monthly_reviews.csv',index=False)

plots = [
    ('sentiment_distribution.png', df['sentiment_label'].value_counts(), 'Distribusi Sentimen', 'Sentimen', 'Jumlah ulasan'),
    ('rating_distribution.png', df['rating'].value_counts().sort_index(), 'Distribusi Rating', 'Rating', 'Jumlah ulasan'),
    ('category_reviews.png', df['product_category'].value_counts(), 'Jumlah Ulasan per Kategori', 'Kategori', 'Jumlah ulasan'),
]
for filename, series, title, xlabel, ylabel in plots:
    fig, ax = plt.subplots(figsize=(9,5))
    series.plot(kind='bar', ax=ax)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(axis='x', rotation=25); fig.tight_layout()
    fig.savefig(OUT/filename, dpi=160); plt.close(fig)
print('EDA selesai. Output tersimpan di folder reports/.')
print(summary)
