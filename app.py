# -*- coding: utf-8 -*-
"""
Mesin Pencari Semantik - Ekonomi dan Ketenagakerjaan (Tugas 3 Temu Kembali Informasi)
Bintang Mars Satria Tuhu (202310370311410) & Unzila Putri Asran (202310370311439)

Metode: BM25 (klasik), Semantic Search (Sentence Transformers + cosine similarity),
        Hybrid Search (Reciprocal Rank Fusion).
"""
import html
import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------- konfigurasi
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_SEQ_LENGTH = 256
CHUNK_WORDS = 80
CHUNK_STRIDE = 60
BM25_K1, BM25_B = 1.5, 0.75
RRF_K = 60
METHODS = ["Semantic", "BM25", "Hybrid (RRF)"]

DATA_DIR = Path(__file__).parent / "data"
DATASET_PATH = DATA_DIR / "dataset.csv"
EMB_PATH = DATA_DIR / "chunk_embeddings.npy"
GT_PATH = DATA_DIR / "ground_truth_label.csv"

EXAMPLE_QUERIES = [
    "perusahaan memberhentikan karyawan secara massal",
    "upah minimum pekerja",
    "penghasilan terendah yang wajib dibayar pengusaha",
    "dukungan pemerintah untuk usaha kecil dan menengah",
    "kenaikan harga barang kebutuhan pokok",
    "pekerja migran Indonesia di luar negeri",
]

st.set_page_config(page_title="Mesin Pencari Ekonomi & Ketenagakerjaan",
                   page_icon="🔎", layout="wide")


# ------------------------------------------------------------------ memuat sistem
def make_chunks(text, size=CHUNK_WORDS, stride=CHUNK_STRIDE):
    words = text.split()
    chunks, i = [], 0
    while True:
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += stride
    return chunks


@st.cache_resource(show_spinner="Memuat sistem pencarian (pertama kali bisa beberapa menit)...")
def load_system():
    if not DATASET_PATH.exists():
        return None

    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    # --- dataset
    df = pd.read_csv(DATASET_PATH)
    for col in ["doc_id", "title", "url", "content"]:
        if col not in df.columns:
            raise ValueError("Kolom wajib tidak ada di dataset.csv: " + col)
    df = df.dropna(subset=["title", "content"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["content"] = df["content"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset="doc_id").reset_index(drop=True)
    df["n_words"] = df["content"].str.split().str.len()

    # --- prapemrosesan klasik (untuk BM25)
    stemmer = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words())

    @lru_cache(maxsize=None)
    def stem_word(w):
        return stemmer.stem(w)

    def preprocess(text):
        if not isinstance(text, str) or not text.strip():
            return []
        text = re.sub(r"[^a-z\s]", " ", text.lower())
        toks = [t for t in text.split() if len(t) > 2 and t not in stopwords]
        return [stem_word(t) for t in toks]

    if "tokens_pp" in df.columns:
        tokens = [str(t).split() if isinstance(t, str) else [] for t in df["tokens_pp"]]
    else:
        tokens = [preprocess(t) for t in df["content"]]
    bm25 = BM25Okapi(tokens, k1=BM25_K1, b=BM25_B)

    # --- chunk + embedding
    chunk_texts, chunk_doc_idx = [], []
    for di, row in df.iterrows():
        for ch in make_chunks(row["content"]):
            chunk_texts.append(row["title"] + ". " + ch)
            chunk_doc_idx.append(di)
    chunk_doc_idx = np.array(chunk_doc_idx)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH

    emb, emb_source = None, "dihitung ulang saat startup"
    if EMB_PATH.exists():
        loaded = np.load(EMB_PATH)
        if loaded.shape[0] == len(chunk_texts):
            emb, emb_source = loaded, "dimuat dari data/chunk_embeddings.npy"
    if emb is None:
        emb = model.encode(chunk_texts, batch_size=32, convert_to_numpy=True,
                           normalize_embeddings=True)

    return SimpleNamespace(
        df=df, doc_ids=df["doc_id"].tolist(),
        id2idx={d: i for i, d in enumerate(df["doc_id"])},
        preprocess=preprocess, stem_word=stem_word, bm25=bm25, tokens=tokens,
        model=model, chunk_texts=chunk_texts, chunk_doc_idx=chunk_doc_idx,
        chunk_emb=emb, emb_source=emb_source, device=device, n=len(df))


# --------------------------------------------------------------------- retrieval
@st.cache_data(show_spinner=False)
def query_vector(_S, query):
    return _S.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]


def _rank_semantic(S, query):
    sims = S.chunk_emb @ query_vector(S, query)
    doc_scores = np.full(S.n, -1.0)
    np.maximum.at(doc_scores, S.chunk_doc_idx, sims)
    order = np.argsort(-doc_scores, kind="stable")
    return [(S.doc_ids[i], float(doc_scores[i])) for i in order]


def _rank_bm25(S, query):
    q = S.preprocess(query)
    scores = S.bm25.get_scores(q) if q else np.zeros(S.n)
    order = np.argsort(-scores, kind="stable")
    return [(S.doc_ids[i], float(scores[i])) for i in order]


def _rank_hybrid(S, query):
    fused = {}
    for ranking in (_rank_bm25(S, query), _rank_semantic(S, query)):
        for r, (d, _) in enumerate(ranking, 1):
            fused[d] = fused.get(d, 0.0) + 1.0 / (RRF_K + r)
    return sorted(fused.items(), key=lambda x: -x[1])


@st.cache_data(show_spinner=False)
def get_ranking(_S, query, method):
    if method == "Semantic":
        return _rank_semantic(_S, query)
    if method == "BM25":
        return _rank_bm25(_S, query)
    return _rank_hybrid(_S, query)


def best_passage(S, query, doc_id, method):
    di = S.id2idx[doc_id]
    content = S.df.iloc[di]["content"]
    if method == "BM25":
        sents = re.split(r"(?<=[.!?])\s+", content)
        qs = set(S.preprocess(query))
        return max(sents, key=lambda s: len(qs & set(S.preprocess(s))))[:500]
    sims = S.chunk_emb @ query_vector(S, query)
    idxs = np.where(S.chunk_doc_idx == di)[0]
    txt = S.chunk_texts[idxs[np.argmax(sims[idxs])]]
    return (txt.split(". ", 1)[1] if ". " in txt else txt)[:500]


def highlight(S, text, query):
    stems = set(S.preprocess(query))
    out = []
    for w in text.split():
        core = re.sub(r"[^a-zA-Z]", "", w).lower()
        if core and len(core) > 2 and S.stem_word(core) in stems:
            out.append("<mark>" + html.escape(w) + "</mark>")
        else:
            out.append(html.escape(w))
    return " ".join(out)


# ------------------------------------------------------------------------ metrik
def precision_at_k(ids, rel, k):
    return sum(1 for d in ids[:k] if d in rel) / k


def recall_at_k(ids, rel, k):
    return sum(1 for d in ids[:k] if d in rel) / len(rel) if rel else 0.0


def reciprocal_rank(ids, rel):
    for i, d in enumerate(ids, 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(ids, rel):
    hits, total = 0, 0.0
    for i, d in enumerate(ids, 1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel) if rel else 0.0


# --------------------------------------------------------------------- tampilan
CARD_CSS = """
<style>
.card{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:12px 14px;margin:8px 0}
.card .t{font-weight:700;font-size:1.0rem}
.card .m{font-size:.8rem;opacity:.75;margin:2px 0 6px}
.card .p{font-size:.88rem;line-height:1.5}
.badge{display:inline-block;border-radius:6px;padding:1px 8px;font-size:.75rem;
       background:rgba(37,99,235,.15);margin-right:6px}
</style>
"""


def render_card(S, query, method, rank, doc_id, score, extra=""):
    row = S.df.iloc[S.id2idx[doc_id]]
    passage = best_passage(S, query, doc_id, method)
    passage_html = highlight(S, passage, query)
    unit = {"Semantic": "cosine", "BM25": "BM25", "Hybrid (RRF)": "RRF"}[method]
    date = ""
    if "published_date" in S.df.columns and isinstance(row.get("published_date"), str):
        date = " · " + html.escape(row["published_date"][:10])
    st.markdown(
        "<div class='card'><div class='t'>" + str(rank) + ". " + html.escape(row["title"]) + "</div>"
        "<div class='m'><span class='badge'>" + html.escape(doc_id) + "</span>"
        "skor " + unit + ": <b>" + format(score, ".4f") + "</b>" + date + extra +
        " · <a href='" + html.escape(row["url"]) + "' target='_blank'>sumber</a></div>"
        "<div class='p'><i>Cuplikan yang paling cocok:</i> " + passage_html + "...</div></div>",
        unsafe_allow_html=True)
    with st.expander("Baca isi lengkap " + doc_id, expanded=False):
        st.write(row["content"])


def set_query(q):
    st.session_state["query_text"] = q


def tab_search(S):
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    st.markdown("**Contoh query:**")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLE_QUERIES):
        cols[i % 3].button(ex, key="ex" + str(i), on_click=set_query, args=(ex,))

    c1, c2, c3 = st.columns([4, 2, 1])
    query = c1.text_input("Query pencarian", key="query_text",
                          placeholder="contoh: perusahaan memberhentikan karyawan secara massal")
    mode = c2.radio("Mode", ["Satu metode", "Bandingkan 3 metode"], horizontal=True)
    top_k = c3.slider("Top-K", 5, 10, 5)

    if not query.strip():
        st.info("Ketik query atau pilih salah satu contoh di atas.")
        return
    query = query.strip()

    if mode == "Satu metode":
        method = st.selectbox("Metode", METHODS, index=0)
        ranking = get_ranking(S, query, method)[:top_k]
        if method == "BM25" and not S.preprocess(query):
            st.warning("Query tidak memiliki kata bermakna setelah prapemrosesan.")
        extras = {}
        if method == "Hybrid (RRF)":
            rb = {d: r for r, (d, _) in enumerate(get_ranking(S, query, "BM25"), 1)}
            rs = {d: r for r, (d, _) in enumerate(get_ranking(S, query, "Semantic"), 1)}
            extras = {d: " · peringkat BM25 #" + str(rb[d]) + " / Semantic #" + str(rs[d]) for d in rb}
        for r, (d, s) in enumerate(ranking, 1):
            render_card(S, query, method, r, d, s, extras.get(d, ""))
    else:
        cols = st.columns(3)
        tops = {}
        for col, m in zip(cols, METHODS):
            tops[m] = [d for d, _ in get_ranking(S, query, m)[:top_k]]
            with col:
                st.subheader(m)
                for r, (d, s) in enumerate(get_ranking(S, query, m)[:top_k], 1):
                    row = S.df.iloc[S.id2idx[d]]
                    st.markdown("**" + str(r) + ".** " + html.escape(row["title"]) +
                                "  \n`" + d + "` · skor " + format(s, ".4f") +
                                " · [sumber](" + row["url"] + ")")
        ov = len(set(tops["BM25"]) & set(tops["Semantic"]))
        st.caption("Tumpang tindih Top-" + str(top_k) + " antara BM25 dan Semantic: " +
                   str(ov) + "/" + str(top_k) +
                   ". Dokumen yang hanya muncul di salah satu metode menunjukkan perbedaan "
                   "cara kedua pendekatan menilai kemiripan.")


def tab_evaluation(S):
    st.subheader("Evaluasi: BM25 vs Semantic vs Hybrid")
    st.write("Semua metode diuji pada **dokumen, query, dan ground truth yang sama**.")

    gt = None
    if GT_PATH.exists():
        gt = pd.read_csv(GT_PATH)
        st.caption("Ground truth: data/ground_truth_label.csv")
    up = st.file_uploader("Atau unggah ground_truth_label.csv (kolom: query, doc_id, relevan)", type="csv")
    if up is not None:
        gt = pd.read_csv(up)
    if gt is None:
        st.info("Belum ada ground truth. Letakkan `ground_truth_label.csv` di folder `data/` "
                "atau unggah di atas (hasil anotasi manual dari notebook Tugas 3).")
        return
    if not {"query", "doc_id", "relevan"}.issubset(gt.columns):
        st.error("Kolom wajib: query, doc_id, relevan")
        return

    gt["relevan"] = gt["relevan"].fillna(0).astype(int)
    queries = [q for q in gt["query"].drop_duplicates()
               if gt[(gt["query"] == q) & (gt["relevan"] == 1)].shape[0] > 0]
    if not queries:
        st.warning("Tidak ada query dengan dokumen relevan (relevan = 1).")
        return
    k = st.radio("Nilai K (konsisten untuk semua metode)", [5, 10], horizontal=True)

    rows = []
    for q in queries:
        rel = set(gt[(gt["query"] == q) & (gt["relevan"] == 1)]["doc_id"])
        for m in METHODS:
            ids = [d for d, _ in get_ranking(S, q, m)]
            rows.append({"query": q, "metode": m, "n_relevan": len(rel),
                         "P@K": precision_at_k(ids, rel, k), "R@K": recall_at_k(ids, rel, k),
                         "MRR": reciprocal_rank(ids, rel), "AP": average_precision(ids, rel)})
    ev = pd.DataFrame(rows)
    summary = ev.groupby("metode")[["P@K", "R@K", "MRR", "AP"]].mean().rename(columns={"AP": "MAP"})
    summary = summary.loc[METHODS]
    summary.columns = [c.replace("K", str(k)) if "@K" in c else c for c in summary.columns]

    c1, c2, c3 = st.columns(3)
    best_map = summary["MAP"].idxmax()
    c1.metric("Jumlah query dievaluasi", len(queries))
    c2.metric("MAP tertinggi", best_map, format(summary["MAP"].max(), ".3f"))
    c3.metric("Dokumen relevan (total)", int(gt["relevan"].sum()))

    st.markdown("**Rata-rata seluruh query**")
    st.dataframe(summary.round(3))
    st.bar_chart(summary)
    st.markdown("**Average Precision per query**")
    st.dataframe(ev.pivot(index="query", columns="metode", values="AP")[METHODS].round(3))
    st.markdown("**Precision@" + str(k) + " per query**")
    st.dataframe(ev.pivot(index="query", columns="metode", values="P@K")[METHODS].round(2))
    st.warning("Jumlah query terbatas dan ground truth dibuat manual dengan pooling, sehingga hasil "
               "bersifat **indikatif**: tidak boleh disimpulkan bahwa satu metode selalu lebih baik.")


def tab_dataset(S):
    df = S.df
    st.subheader("Koleksi Dokumen")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah dokumen", len(df))
    c2.metric("Rata-rata kata/dokumen", int(df["n_words"].mean()))
    c3.metric("Total kata", format(int(df["n_words"].sum()), ","))
    c4.metric("Jumlah chunk", len(S.chunk_texts))

    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi panjang dokumen (kata)**")
        counts, edges = np.histogram(df["n_words"], bins=15)
        hist = pd.DataFrame({"kata": [str(int(e)) for e in edges[:-1]], "dokumen": counts}).set_index("kata")
        st.bar_chart(hist)
    with right:
        if "published_date" in df.columns:
            dt = pd.to_datetime(df["published_date"], errors="coerce").dt.to_period("M").astype(str)
            per_month = dt[dt != "NaT"].value_counts().sort_index()
            if len(per_month):
                st.markdown("**Dokumen per bulan terbit**")
                st.bar_chart(per_month)
        else:
            st.caption("Kolom published_date tidak tersedia.")

    st.markdown("**Jelajahi dokumen**")
    kw = st.text_input("Filter judul/isi (teks biasa)", "")
    view = df
    if kw.strip():
        mask = df["title"].str.contains(kw, case=False, na=False) | df["content"].str.contains(kw, case=False, na=False)
        view = df[mask]
    st.caption(str(len(view)) + " dokumen")
    show_cols = [c for c in ["doc_id", "title", "published_date", "n_words", "url"] if c in view.columns]
    st.dataframe(view[show_cols], hide_index=True)


def tab_about(S):
    st.subheader("Tentang Sistem")
    st.markdown(
        "**Tugas 3 — Temu Kembali Informasi**: Modern Information Retrieval (Semantic Search)\n\n"
        "**Kelompok:** Bintang Mars Satria Tuhu (202310370311410) & Unzila Putri Asran (202310370311439)\n\n"
        "**Domain:** Ekonomi dan Ketenagakerjaan · **Sumber data:** berita ANTARA News (hasil crawling Tugas 1, "
        "penggunaan akademik non-komersial)")
    params = pd.DataFrame([
        ("Model embedding", MODEL_NAME),
        ("Dimensi embedding", str(S.chunk_emb.shape[1])),
        ("max_seq_length", str(MAX_SEQ_LENGTH)),
        ("Chunking", str(CHUNK_WORDS) + " kata, stride " + str(CHUNK_STRIDE) + "; skor dokumen = chunk terbaik"),
        ("Kemiripan", "cosine similarity (embedding dinormalisasi)"),
        ("BM25", "rank_bm25 BM25Okapi, k1=" + str(BM25_K1) + ", b=" + str(BM25_B) + " + stemming Sastrawi"),
        ("Hybrid", "Reciprocal Rank Fusion, k=" + str(RRF_K)),
        ("Sumber embedding dokumen", S.emb_source),
        ("Perangkat", S.device),
    ], columns=["Parameter", "Nilai"])
    st.dataframe(params, hide_index=True)
    st.info("Sistem ini menghitung **kedekatan representasi vektor** antara query dan dokumen; ini bukan "
            "pemahaman makna seperti manusia, sehingga hasil tetap bisa keliru, terutama untuk istilah "
            "khusus atau query yang sangat umum.")


# -------------------------------------------------------------------------- main
def main():
    st.title("🔎 Mesin Pencari Semantik — Ekonomi & Ketenagakerjaan")
    st.caption("Semantic Search · BM25 · Hybrid (RRF) pada berita ANTARA News")

    S = load_system()
    if S is None:
        st.error("File `data/dataset.csv` belum ada.")
        st.markdown(
            "Jalankan sel **'Ekspor data untuk Streamlit'** di akhir notebook Tugas 3, lalu salin isi folder "
            "`streamlit_data/` ke folder `data/` di repositori ini "
            "(`dataset.csv`, `chunk_embeddings.npy`, dan opsional `ground_truth_label.csv`).")
        st.stop()

    with st.sidebar:
        st.header("Ringkasan")
        st.write("Dokumen:", S.n)
        st.write("Model:", MODEL_NAME.split("/")[-1])
        st.write("Embedding:", S.emb_source)
        st.divider()
        st.caption("Dashboard ini memuat pencarian, evaluasi, dan eksplorasi dataset.")

    t1, t2, t3, t4 = st.tabs(["🔍 Pencarian", "📊 Evaluasi", "📚 Dataset", "ℹ️ Tentang"])
    with t1:
        tab_search(S)
    with t2:
        tab_evaluation(S)
    with t3:
        tab_dataset(S)
    with t4:
        tab_about(S)


main()
