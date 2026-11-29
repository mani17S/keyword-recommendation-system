"""Demo: python -m streamlit run app.py"""
import streamlit as st

from keyrec import Recommender, load, tokenize

SAMPLE = ("Web search engines help users find information in large document collections. We present "
          "an information retrieval system for digital libraries that analyses user queries and "
          "recommends keywords for indexing documents. Experiments with library users show that "
          "keyword recommendation improves search results and the visibility of online content.")


@st.cache_resource(show_spinner="Training on the Inspec dataset...")
def model():
    return Recommender().fit(load("train"))


def chips(words):
    st.markdown(" ".join(f":blue-background[{w}]" for w in words) or "_No suggestions._")


st.set_page_config(page_title="Keyword Recommender", page_icon="🔑")
st.title("Keyword Recommendation System")
text = st.text_area("Paste a title and abstract, or any English text", SAMPLE, height=180)
left, right = st.columns(2)
method = left.selectbox("Ranking method", Recommender.METHODS, index=3)
k = right.slider("Number of keywords", 3, 15, 8)

# The sample text is shown with results on first load; the button re-runs after edits.
st.button("Recommend keywords", type="primary")
if text.strip():
    rec = model()
    st.subheader("Keywords found in your text")
    chips(rec.extract(tokenize(text), k, method))
    st.subheader("Related keywords from similar documents")
    chips(rec.related(text, k))
