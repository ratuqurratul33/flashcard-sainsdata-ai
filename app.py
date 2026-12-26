import csv
import json
import os
from html import escape
from random import sample

import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError

from flashnote import (
    ROOT,
    choose_topics,
    generate_cards,
    generate_summary,
    load_corpus,
    module_topics,
)

st.set_page_config(page_title="Flashcard-Agent Belajar", page_icon="📒", layout="wide")
load_dotenv(ROOT / ".env")
st.html(ROOT / "assets" / "flashnote.css")

MODULE_LABELS = (
    ("Pengantar Sains Data", "Metodologi CRISP-DM", "compass"),
    ("Pemrosesan Data", "Eksplorasi dan persiapan data", "grid_view"),
    ("Statistik", "Probabilitas dan inferensi", "bar_chart"),
    ("Klasifikasi", "Pembelajaran terawasi", "account_tree"),
    ("Regresi", "Prediksi nilai numerik", "show_chart"),
    ("Clustering", "Pembelajaran tak terawasi", "scatter_plot"),
    ("Evaluasi Model", "Metrik dan interpretasi", "fact_check"),
    ("Deep Learning", "Jaringan saraf dan NLP", "neurology"),
)


@st.cache_data
def read_corpus():
    return load_corpus()


def show_sources(ids, references, *, expanded=False):
    with st.expander("Rujukan materi", expanded=expanded):
        for source_id in ids:
            reference = references[source_id]
            label = f"{reference.topic} · {reference.source}"
            if reference.url:
                st.link_button(label, reference.url)
            else:
                st.caption(f"{source_id} · {label}")


def open_module(module):
    st.session_state.active_module = module
    st.session_state.last_module = module
    st.session_state.lesson_view = "Ringkasan"


def show_agent_workflow(corpus, model):
    primary_count = sum(not item.url for rows in corpus.values() for item in rows)
    web_count = sum(bool(item.url) for rows in corpus.values() for item in rows)
    with st.container(key="lesson_heading"):
        st.title("Cara kerja agen")
        st.caption("Dari pilihan bab hingga latihan adaptif")

    st.subheader("Alur agen")
    st.markdown("""
| Tahap | Teknik | Hasil |
| --- | --- | --- |
| Pilih bab | Filter metadata materi | Korpus bab yang dipilih |
| Pilih fokus | Pengacakan awal dan prioritas berdasarkan progres | Hingga lima subbab latihan |
| Ambil rujukan | Kemiripan Jaccard pada kata di judul | Konteks RAG beserta ID sumber |
| Buat ringkasan dan soal | LLM pre-trained melalui Groq | Ringkasan bab dan kartu studi kasus |
| Periksa dan sesuaikan | Validasi struktur, rujukan, duplikat, dan status latihan | Kartu yang dapat dibuka dan set latihan berikutnya |
""")
    st.subheader("Model dan representasi teks")
    st.markdown(f"**Model generatif yang dikonfigurasi** · `{model}`")
    st.write(
        f"Groq menjalankan inferensi LLM pre-trained. Korpus berisi {primary_count} entri "
        f"materi dan {web_count} catatan web. Pencarian judul memakai kemiripan Jaccard."
    )
    st.subheader("Hasil evaluasi NLP")
    notebook = ROOT / "notebooks" / "Evaluasi_Representasi_Flashcard.ipynb"
    st.download_button(
        "Unduh notebook evaluasi dengan hasil · .ipynb", data=notebook.read_bytes(),
        file_name=notebook.name, mime="application/x-ipynb+json",
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Materi modul", primary_count)
    c2.metric("Rujukan web", web_count)
    c3.metric("Bab", len(corpus))
    with st.expander("Representasi yang dibandingkan"):
        st.table([
            {"Metode": "TF-IDF", "Representasi": "Vektor bobot kata (sparse)", "Pencocokan": "Cosine similarity"},
            {"Metode": "MiniLM", "Representasi": "Sentence embedding · 384 dimensi", "Pencocokan": "Cosine similarity"},
        ])
    results_path = ROOT / "evaluation" / "evaluasi_metrik.csv"
    if results_path.is_file():
        with results_path.open(encoding="utf-8-sig", newline="") as file:
            scores = [
                {"Metode": row["Metode"], **{
                    metric: float(row[metric]) for metric in ("Precision@2", "Recall@2", "MRR@2")
                }}
                for row in csv.DictReader(file)
            ]
        st.dataframe(scores, hide_index=True)
        st.bar_chart(scores, x="Metode", y=["Precision@2", "Recall@2", "MRR@2"])
        if len(scores) == 1:
            st.caption("Hasil awal untuk TF-IDF. Skor MiniLM akan muncul setelah notebook menjalankan kedua metode.")
        else:
            report = json.loads(notebook.read_text(encoding="utf-8"))
            with st.expander("Analisis hasil per subtopik"):
                for cell in report["cells"]:
                    source = "".join(cell.get("source", ""))
                    if not source.startswith(("K = 2", "wide = details")):
                        continue
                    for output in cell.get("outputs", []):
                        if output["output_type"] == "stream" and output.get("name") == "stdout":
                            st.code("".join(output["text"]), language=None)
    else:
        st.caption("Jalankan notebook evaluasi untuk menampilkan skor.")


def dashboard(corpus, sessions):
    last_module = st.session_state.get("last_module", next(iter(corpus)))
    total_topics = sum(len(module_topics(entries)) for entries in corpus.values())
    completed = sum(
        rating == "Paham" for state in sessions.values() for rating in state["ratings"].values()
    )
    review = sum(
        rating == "Perlu latihan"
        for state in sessions.values() for rating in state["ratings"].values()
    )
    percent = 100 * completed / total_topics
    module_title = MODULE_LABELS[list(corpus).index(last_module)][0]

    with st.container(key="dashboard_cards"):
        main, side = st.columns([2.1, 1])
        with main, st.container(key="hero_card"):
            st.html(f"""
                <div class="hero-copy">
                    <p>Belajar Sains Data</p>
                    <h1>Flashcard-Agent<br>Belajar</h1>
                    <p>Ringkasan bab dan studi kasus dari materi kuliah sains data.</p>
                    <span>{escape(module_title)}</span>
                </div>
                <div class="card-art" aria-hidden="true">
                    <i class="orbit"></i><i class="spark">✦</i>
                    <div class="paper pink-paper"></div>
                    <div class="paper green-paper"></div>
                    <div class="paper front-paper">
                        <b>ƒ(x)</b><div class="graph"><i></i><i></i><i></i><i></i></div>
                    </div>
                </div>
            """)
            st.button(
                "Lanjutkan belajar" if st.session_state.get("last_module") else "Mulai belajar",
                icon=":material/arrow_forward:",
                type="primary",
                on_click=open_module,
                args=(last_module,),
            )
        with side, st.container(key="overview_card"):
            st.html(f"""
                <h2>Progres belajar</h2>
                <div class="progress-ring" style="--progress:{percent}%">
                    <span>{completed}</span>
                </div>
                <p><b>Subtopik selesai</b></p>
                <p>{f"{review} perlu latihan lagi" if review else "Berdasarkan kartu yang kamu tandai selesai"}</p>
            """)

    st.header("Peta belajar")
    with st.container(key="module_grid"):
        modules = list(corpus)
        for start in range(0, len(modules), 4):
            columns = st.columns(4)
            for index, module in enumerate(modules[start:start + 4], start):
                title, subtitle, icon = MODULE_LABELS[index]
                ratings = sessions.get(module, {}).get("ratings", {})
                finished = sum(rating == "Paham" for rating in ratings.values())
                needs_review = sum(rating == "Perlu latihan" for rating in ratings.values())
                with columns[index - start], st.container(key=f"module_{index}"):
                    st.markdown(f":material/{icon}:")
                    st.markdown(f"### {title}")
                    st.caption(subtitle)
                    st.caption(
                        f"{finished} selesai · {needs_review} perlu latihan"
                        if ratings else "Belum mulai latihan"
                    )
                    st.button(
                        f"Buka {title}", key=f"open_{index}", on_click=open_module, args=(module,)
                    )


def show_summary(state, passages, references, api_key, model):
    with st.container(key="summary_card"):
        st.subheader("Ringkasan bab")
        if not state["summary"]:
            st.write("Pahami konsep, metode, dan rumus utama satu bab sebelum mencoba studi kasus.")
            if st.button("Buat ringkasan", type="primary", disabled=not api_key):
                try:
                    with st.spinner("Merangkum materi bab…"):
                        with Groq(api_key=api_key, timeout=45) as client:
                            state["summary"] = generate_summary(client, model, passages)
                except (GroqError, ValueError):
                    st.error("Ringkasan belum berhasil dibuat. Periksa konfigurasi Groq atau coba lagi.")
        if state["summary"]:
            st.markdown(state["summary"]["summary"])
            show_sources(state["summary"]["source_ids"], references)


def create_practice_set(state, topics, passages, api_key, model):
    targets = (
        choose_topics(topics, state["ratings"], state["seen"])
        if state["seen"] else sample(topics, k=min(5, len(topics)))
    )
    with st.spinner("Menyiapkan studi kasus…"):
        with Groq(api_key=api_key, timeout=45) as client:
            cards = generate_cards(client, model, passages, targets, state["history"])
    state["set_number"] += 1
    state["cards"] = cards
    state["card_index"] = 0
    state["flipped_card"] = None
    state["history"].extend(
        {field: card[field] for field in ("topic", "question", "scenario")} for card in cards
    )
    for card in cards:
        state["seen"][card["topic"]] = state["seen"].get(card["topic"], 0) + 1


def record_rating(state, key, topic, rating):
    state["ratings"][topic] = rating
    state["card_ratings"][key] = rating


def complete_topic(state, key, topic):
    record_rating(state, key, topic, "Paham")
    state["flipped_card"] = None
    state["card_index"] += 1


def show_practice(module, state, topics, passages, references, api_key, model):
    count = len(state["cards"])
    needed = [topic for topic, rating in state["ratings"].items() if rating == "Perlu latihan"]
    with st.container(key="practice_controls"):
        if needed:
            st.caption(f"Set berikutnya memprioritaskan {len(needed)} subbab yang perlu diulang.")
        if st.button(
            "Buat kartu baru" if count else "Mulai latihan",
            icon=":material/autorenew:" if count else ":material/play_arrow:",
            type="primary",
            disabled=not api_key,
        ):
            try:
                create_practice_set(state, topics, passages, api_key, model)
            except (GroqError, ValueError):
                st.error("Kartu belum berhasil dibuat. Coba lagi untuk membuat set baru.")
    cards = state["cards"]
    if not cards:
        with st.container(key="case_card"):
            st.subheader("Latihan studi kasus")
            st.write("Pada sesi pertama, agen memilih hingga lima subbab acak. Setiap kartu berisi satu studi kasus.")
            st.caption("Setelah membuka jawaban, tandai subbab yang kamu pahami atau ingin ulangi.")
        return

    position = state["card_index"]
    if position == len(cards):
        with st.container(key="summary_card"):
            st.subheader("Sesi selesai")
            for index, card in enumerate(cards):
                key = f"{module}-{state['set_number']}-{index}"
                status = state["card_ratings"].get(key, "Belum dinilai")
                st.write(f"**{card['topic']}** · {status}")
            if st.button("Lihat kartu terakhir", icon=":material/arrow_back:"):
                state["card_index"] -= 1
                st.rerun()
        return

    card = cards[position]
    key = f"{module}-{state['set_number']}-{position}"
    st.progress((position + 1) / len(cards), text=f"Kartu {position + 1} dari {len(cards)}")
    flipped = state.get("flipped_card") == key
    with st.container(key="answer_face" if flipped else "case_card"):
        if flipped:
            st.caption(f"Sisi jawaban · {card['topic']}")
            st.subheader("Jawaban dan pembahasan")
            st.write(card["answer"])
            rating = state["card_ratings"].get(key)
            if rating:
                st.caption(f"Status kartu · {rating}")
            understood, review = st.columns(2)
            with understood, st.container(key="rating_green"):
                st.button(
                    "Paham subbab materi", icon=":material/check:", key=f"{key}-understood", use_container_width=True,
                    on_click=complete_topic, args=(state, key, card["topic"]),
                    help="Tandai subbab selesai dan lanjut ke kartu berikutnya.",
                )
            with review, st.container(key="rating_pink"):
                st.button(
                    "Ulangi lagi", icon=":material/replay:", key=f"{key}-review", use_container_width=True,
                    on_click=record_rating, args=(state, key, card["topic"], "Perlu latihan"),
                )
            show_sources(card["source_ids"], references, expanded=True)
        else:
            st.caption(f"Studi kasus · {card['topic']}")
            st.html(
                '<p class="card-reminder">Coba jawab pertanyaan terlebih dahulu '
                'sebelum melihat jawaban.</p>'
            )
            st.html(f'<h3 class="flashcard-question">{escape(card["question"])}</h3>')
            st.write(card["scenario"])
        if st.button(
            "Balik ke pertanyaan" if flipped else "Flip untuk lihat jawaban",
            icon=":material/flip:",
            key=f"{key}-flip",
        ):
            state["flipped_card"] = None if flipped else key
            st.rerun()
    back, forward = st.columns(2)
    if back.button("Sebelumnya", disabled=position == 0, icon=":material/arrow_back:"):
        state["card_index"] -= 1
        state["flipped_card"] = None
        st.rerun()
    if forward.button("Selesai" if position == len(cards) - 1 else "Berikutnya",
                      icon=":material/arrow_forward:"):
        state["card_index"] += 1
        state["flipped_card"] = None
        st.rerun()


def lesson(module, passages, state):
    topics = module_topics(passages)
    references = {entry.id: entry for entry in passages}
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"

    if st.button("Peta belajar", icon=":material/arrow_back:"):
        st.session_state.active_module = None
        st.rerun()
    with st.container(key="lesson_heading"):
        st.title(MODULE_LABELS[int(module.split()[1].rstrip(":")) - 1][0])
        st.caption("Baca ringkasan bab, lalu coba satu studi kasus per kartu.")
    if not api_key:
        st.info("Isi GROQ_API_KEY untuk membuat ringkasan dan kartu.")
    main, overview = st.columns([3, 1])
    with main, st.container(key="lesson_content"):
        st.subheader("Alur belajar bab ini")
        with st.container(key="lesson_steps"):
            view = st.segmented_control(
                "Pilih langkah belajar", ["Ringkasan", "Latihan"],
                format_func=lambda option: (
                    "1. Ringkasan bab" if option == "Ringkasan" else "2. Latihan pemahaman"
                ),
                key="lesson_view", label_visibility="collapsed",
            )
        if view != "Latihan":
            show_summary(state, passages, references, api_key, model)
        else:
            show_practice(module, state, topics, passages, references, api_key, model)
    with overview, st.container(key="compact_topics"):
        st.markdown("### Daftar subbab")
        st.caption(f"{sum(value == 'Paham' for value in state['ratings'].values())} selesai")
        with st.container(height=310, border=False):
            for topic in topics:
                status = state["ratings"].get(topic, "Belum dicoba")
                st.caption(f"**{topic}** · {status}")


st.html('<div class="wordmark"><i>ƒ</i> Flashcard-Agent Belajar</div>')
corpus = read_corpus()
sessions = st.session_state.setdefault("modules", {})
active_module = st.session_state.get("active_module")
page = st.radio("Navigasi", ["Belajar", "Cara kerja agen"], horizontal=True,
                label_visibility="collapsed", key="main_page")
if page == "Cara kerja agen":
    show_agent_workflow(corpus, os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b")
elif active_module is None:
    dashboard(corpus, sessions)
else:
    state = sessions.setdefault(active_module, {
        "summary": None,
        "cards": [],
        "history": [],
        "ratings": {},
        "seen": {},
        "set_number": 0,
        "card_index": 0,
        "card_ratings": {},
    })
    lesson(active_module, corpus[active_module], state)
