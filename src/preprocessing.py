"""Text preprocessing shared by training and Streamlit inference."""
import re

# Keep negation terms because they can reverse sentiment meaning.
STOPWORDS_ID = set("yang dan di ke dari ini itu untuk dengan gak nggak ga enggak bukan pada saya aku kami kita anda kamu nya yg dgn aja banget sangat sudah udah belum bisa dapat karena tetapi tapi kalau kalo atau serta juga dalam oleh sebagai si sang para pun nya lah kah tuh deh dong kok sih".split())
NEGATIONS = {"tidak", "bukan", "belum", "tanpa", "kurang", "jangan"}

def clean_text(text: str, use_stemming: bool = False) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS_ID or w in NEGATIONS]
    if use_stemming:
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            stemmer = StemmerFactory().create_stemmer()
            tokens = [stemmer.stem(w) for w in tokens]
        except ImportError as exc:
            raise ImportError("Install Sastrawi terlebih dahulu: pip install Sastrawi") from exc
    return " ".join(tokens)
