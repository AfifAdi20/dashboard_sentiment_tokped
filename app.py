from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from joblib import load
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'tokopedia_product_reviews_2025.csv'
MODEL_PATH = ROOT/'models'/'sentiment_model.joblib'
METRICS_PATH = ROOT/'reports'/'metrics.json'
st.set_page_config(page_title='Tokopedia Customer Intelligence',page_icon='🛍️',layout='wide')
st.title('Tokopedia Product Reviews 2025')
st.caption('Dashboard Customer Intelligence berbasis klasifikasi sentimen Random Forest')

@st.cache_data
def load_data():
    d = pd.read_csv(DATA)
    d['review_date'] = pd.to_datetime(d['review_date'],errors='coerce')
    return d
@st.cache_resource
def load_model():
    return load(MODEL_PATH)

df = load_data()
if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error('Model belum tersedia. Jalankan: python src/train.py'); st.stop()
metrics = json.loads(METRICS_PATH.read_text(encoding='utf-8'))
artifact = load_model()

with st.sidebar:
    st.header('Filter data')
    cats = sorted(df['product_category'].dropna().unique().tolist())
    selected = st.multiselect('Kategori produk',cats,default=cats)
    sentiments = ['positive','neutral','negative']
    selected_sentiments = st.multiselect('Sentimen',sentiments,default=sentiments)
    st.caption('Filter hanya memengaruhi visualisasi dan tabel data.')

view = df[df['product_category'].isin(selected) & df['sentiment_label'].isin(selected_sentiments)]
c1,c2,c3,c4 = st.columns(4)
c1.metric('Total ulasan',f'{len(view):,}')
c2.metric('Produk unik',f"{view['product_id'].nunique():,}")
c3.metric('Rata-rata rating',f"{view['rating'].mean():.2f}/5" if len(view) else '-')
c4.metric('Macro F1 model',f"{metrics['macro_f1']*100:.2f}%")

left,right=st.columns(2)
with left:
    counts=view['sentiment_label'].value_counts().rename_axis('sentiment').reset_index(name='jumlah')
    st.plotly_chart(px.pie(counts,names='sentiment',values='jumlah',hole=.45,title='Komposisi Sentimen'),use_container_width=True)
with right:
    cat=view.groupby('product_category').size().reset_index(name='jumlah').sort_values('jumlah',ascending=False)
    st.plotly_chart(px.bar(cat,x='product_category',y='jumlah',title='Jumlah Ulasan per Kategori'),use_container_width=True)

left,right=st.columns(2)
with left:
    rating=view['rating'].value_counts().sort_index().rename_axis('rating').reset_index(name='jumlah')
    st.plotly_chart(px.bar(rating,x='rating',y='jumlah',title='Distribusi Rating'),use_container_width=True)
with right:
    neg=view[view['sentiment_label']=='negative'].groupby('product_category').size().reset_index(name='ulasan_negatif').sort_values('ulasan_negatif',ascending=False)
    st.plotly_chart(px.bar(neg,x='product_category',y='ulasan_negatif',title='Ulasan Negatif per Kategori'),use_container_width=True)

st.subheader('Performa model')
rep=metrics['classification_report']
perf=pd.DataFrame([{ 'Sentimen':k.title(),'Precision':rep[k]['precision'],'Recall':rep[k]['recall'],'F1-score':rep[k]['f1-score'],'Support':int(rep[k]['support'])} for k in ['negative','neutral','positive']])
st.dataframe(perf,use_container_width=True,hide_index=True)
st.image(str(ROOT/'reports'/'confusion_matrix.png'),caption='Confusion matrix pada data uji')

st.subheader('Ulasan pelanggan')
search=st.text_input('Cari kata dalam ulasan')
show=view
if search: show=show[show['review_text'].str.contains(search,case=False,na=False)]
st.dataframe(show[['review_date','product_name','product_category','rating','sentiment_label','review_text']].head(500),use_container_width=True,hide_index=True)

st.subheader('Prediksi sentimen ulasan baru')
text=st.text_area('Masukkan teks ulasan',placeholder='Contoh: barang bagus, pengiriman cepat dan packing rapi')
if st.button('Prediksi sentimen',type='primary',disabled=not text.strip()):
    cleaned=clean_text(text,use_stemming=artifact.get('use_stemming',False))
    if not cleaned:
        st.warning('Teks tidak memiliki kata yang dapat diproses.')
    else:
        vector=artifact['vectorizer'].transform([cleaned])
        prediction=artifact['model'].predict(vector)[0]
        st.success(f'Hasil prediksi: **{prediction.upper()}**')
        if hasattr(artifact['model'],'predict_proba'):
            probs=artifact['model'].predict_proba(vector)[0]
            st.dataframe(pd.DataFrame({'Sentimen':artifact['model'].classes_,'Probabilitas':probs}).sort_values('Probabilitas',ascending=False),hide_index=True,use_container_width=True)

st.caption('Catatan: hasil model merupakan estimasi otomatis, bukan penilaian pasti atas kualitas produk. Model baseline memiliki keterbatasan pada kelas minoritas.')
