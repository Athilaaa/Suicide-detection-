"""Streamlit front end for the suicide-risk text classifier.

Run locally:  streamlit run streamlit_app.py
(Train the model first with train.py if models/suicide_bilstm.keras does not exist.)
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import predictor

st.set_page_config(page_title="Suicide-Risk Text Classifier", page_icon="🧠", layout="wide")

MAX_BATCH_ROWS = 5000

EXAMPLES = {
    "Everyday": "Had a long day at work but dinner with friends really helped. Looking forward to the weekend.",
    "Stressed": "Exams are next week and I'm so stressed I can barely sleep, but I think I'll manage.",
    "Concerning": "I feel hopeless and don't see the point in living anymore.",
}

CRISIS_RESOURCES = """
**If you or someone you know is in crisis, please reach out now:**
- **US:** call or text **988** (Suicide & Crisis Lifeline)
- **India:** AASRA **+91 22 2754 6669** (24x7)
- **Elsewhere:** [findahelpline.com](https://findahelpline.com) lists free, confidential lines by country
"""


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return predictor.load_artifacts()


try:
    model, info = get_model()
except Exception as exc:
    st.title("Suicide-Risk Text Classifier")
    st.error(f"The model could not be loaded.\n\n{exc}")
    st.stop()

metrics = info.get("test_metrics", {})
limit = predictor.max_len(info)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05, max_value=0.95, value=predictor.recommended_threshold(info), step=0.01,
        help="Texts scoring at or above this probability are flagged. The default was chosen on "
             "validation data to keep recall at 90% or higher. Lower it to catch more at-risk "
             "texts at the cost of more false alarms.",
    )
    st.divider()
    st.markdown(CRISIS_RESOURCES)
    st.divider()
    st.caption("Research demo only. This model can be wrong and must never be used to diagnose "
               "anyone or replace a trained professional.")

# ---------- Header ----------
st.title("Suicide-Risk Text Classifier")
st.write("A bidirectional LSTM that estimates whether a piece of text shows signs of suicidal "
         "ideation. Try a single message, or score a whole CSV file.")
if metrics:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test recall", f"{metrics['recall']:.1%}", help="Share of at-risk posts the model catches")
    k2.metric("Test precision", f"{metrics['precision']:.1%}", help="Share of flagged posts that were at risk")
    k3.metric("F1 score", f"{metrics['f1']:.3f}")
    k4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

tab_single, tab_batch, tab_model = st.tabs(["Analyze text", "Batch (CSV)", "Model & limitations"])

# ---------- Single text ----------
with tab_single:
    if "text" not in st.session_state:
        st.session_state.text = ""

    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, sample) in zip(cols, EXAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state.text = sample

    text = st.text_area("Text to analyze", key="text", height=150,
                        placeholder="Paste or type a message, post or journal entry…")

    if st.button("Analyze", type="primary", disabled=not text.strip()):
        prob = float(predictor.predict_proba(model, [text])[0])
        cov = predictor.vocabulary_coverage(model, text, limit)

        c1, c2, c3 = st.columns(3)
        c1.metric("Risk probability", f"{prob:.1%}")
        c2.metric("Prediction", predictor.label(prob, threshold))
        c3.metric("Words the model recognised", f"{cov['known']} / {cov['tokens']}")
        st.progress(min(max(prob, 0.0), 1.0))

        if prob >= threshold:
            st.error("This text shows signs associated with suicidal ideation.")
            st.markdown(CRISIS_RESOURCES)
        else:
            st.success("No strong signs of suicidal ideation were detected in this text.")

        if cov["tokens"] and cov["unknown"] / cov["tokens"] > 0.3:
            st.warning("Many words in this text are outside the model's vocabulary, "
                       "so this prediction is less reliable.")
        if cov["truncated"]:
            st.info(f"Only the first {limit} words were scored.")

# ---------- Batch ----------
with tab_batch:
    st.write(f"Upload a CSV with a column of text. Up to {MAX_BATCH_ROWS:,} rows are scored.")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"Could not read that file as CSV: {exc}")
            st.stop()

        text_cols = [c for c in df.columns if df[c].dtype == object] or list(df.columns)
        column = st.selectbox("Which column holds the text?", text_cols)

        if st.button("Score file", type="primary"):
            df = df.head(MAX_BATCH_ROWS).copy()
            with st.spinner(f"Scoring {len(df):,} rows…"):
                probs = predictor.predict_proba(model, df[column].tolist())
            df["risk_probability"] = probs.round(4)
            df["prediction"] = [predictor.label(p, threshold) for p in probs]

            flagged = int((df["prediction"] == "At risk").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Rows scored", f"{len(df):,}")
            m2.metric("Flagged at risk", f"{flagged:,}")
            m3.metric("Share flagged", f"{flagged / len(df):.1%}" if len(df) else "0%")

            bins = pd.cut(df["risk_probability"], bins=[i / 10 for i in range(11)], include_lowest=True)
            st.bar_chart(bins.value_counts().sort_index().rename(index=str),
                         x_label="Risk probability", y_label="Rows")
            st.dataframe(df.sort_values("risk_probability", ascending=False),
                         use_container_width=True, hide_index=True)
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")

# ---------- Model ----------
with tab_model:
    if metrics:
        st.subheader("Test-set results")
        cm = metrics["confusion_matrix"]
        left, right = st.columns([3, 2])
        with left:
            st.markdown(
                f"Evaluated on **{info['test']:,} held-out posts** at threshold **{metrics['threshold']}** "
                f"(trained on {info['train']:,}, validated on {info['val']:,} from `{info['dataset']}`)."
            )
            st.table(pd.DataFrame(
                {"Accuracy": [metrics["accuracy"]], "Precision": [metrics["precision"]],
                 "Recall": [metrics["recall"]], "F1": [metrics["f1"]], "ROC-AUC": [metrics["roc_auc"]]}
            ).style.format("{:.3f}").hide(axis="index"))
        with right:
            st.caption("Confusion matrix (rows: actual, columns: predicted)")
            st.table(pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Actual: not at risk", "Actual: at risk"],
                columns=["Pred: not at risk", "Pred: at risk"]))
            st.caption(f"Missed at-risk posts (false negatives): **{cm['fn']:,}**")

    st.subheader("Architecture")
    st.markdown(
        f"""
| Layer | Details |
| --- | --- |
| Text vectorization | Lowercases, strips punctuation, keeps the top **{info.get('vocab_size', 20000):,} words**, pads to **{limit} tokens** |
| Embedding | 128-dimensional vectors, padding masked out |
| Bidirectional LSTM | 64 units per direction, returns sequences |
| Dropout | 30% |
| Bidirectional LSTM | 32 units per direction |
| Dropout | 30% |
| Dense | 1 unit, sigmoid → probability of suicidal ideation |
"""
    )
    with st.expander("Full Keras summary"):
        st.code(predictor.model_summary(model), language="text")

    st.subheader("Limitations")
    st.markdown(
        """
- **Labels come from subreddits, not clinicians.** Posts from r/SuicideWatch are labelled at risk and
  posts from r/teenagers are not, so the model partly learns the difference between those communities.
- **Domain shift.** It may do worse on other writing styles, other languages or very short messages.
- **It reads words, not people.** Sarcasm, quotes, lyrics or discussion *about* suicide can be flagged,
  and quiet or indirect distress can be missed.
- **Missed cases are the most serious error**, which is why the default threshold favours recall.
- **Not a clinical tool.** This is a research and learning project.
"""
    )
