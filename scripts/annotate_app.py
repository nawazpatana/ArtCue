"""
Cue-tagging app for the two annotators (Streamlit).

Each annotator opens their own link and only ever sees their own sheet:
    http://<server>:8501/?annotator=A
    http://<server>:8501/?annotator=B

Labels are written straight into data/annotation/annotator_A.csv / annotator_B.csv in the format
04_agreement.py reads ("1" = label applies, blank = not), after every item.

Run from the project folder:
    pip install streamlit
    streamlit run scripts/annotate_app.py --server.port 8501 --server.address 127.0.0.1
Then each person connects with an SSH tunnel (see README), or use --server.address 0.0.0.0
if you are all on the lab network.
"""
import hmac
import json
import os
from datetime import datetime

import pandas as pd

from artcue import paths

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]
NEEDS_PHRASE = {"CONTENT", "FACE_BODY"}
TAG_DIR = os.environ.get("TAG_DIR", paths.ANNOTATION_DIR)
ANNOTATORS = ["A", "B"]

HELP = {
    "COLOUR_LIGHT": "Hue, colour names, brightness/darkness of tone, saturation, contrast, light, shadow, palette.",
    "CONTENT": "A depicted object, place, scene, animal, action or event. A person with no expression or pose named.",
    "FACE_BODY": "A facial expression, gaze, posture or gesture of a figure.",
    "STYLE_FORM": "Brushwork, texture, line, composition, abstraction, technique.",
    "BEYOND": "Not in the image: memory, association, simile about the whole painting, knowledge, title/artist, personal taste.",
    "UNCLEAR": "No reason, too vague, or not about the painting. Use it alone.",
}

EDGE_RULES = """
- **Dark / bright**: COLOUR_LIGHT only if about tone or light; grim subject matter is CONTENT.
- **Person, no expression** ("a man in a boat") is CONTENT; expression or pose is FACE_BODY.
- **Colour of an object** ("the red dress"): COLOUR_LIGHT + CONTENT.
- **Simile about a visible thing** ("clouds like cotton"): CONTENT. About the whole painting ("like a nightmare"): BEYOND.
- **"Reminds me of" / "reminiscent of"**: always BEYOND, plus any visible thing named.
- **Weather / sky**: CONTENT; add COLOUR_LIGHT only if colour or light is named.
- **Depicted event** ("a lynching", "a battle"): CONTENT.
- **Mood word + named thing** ("a quiet peaceful village"): tag the thing (CONTENT).
- **Mood word, nothing named** ("it feels so peaceful"): UNCLEAR.
- **Composition** ("crowded", "empty space", "frame within the frame", "the perspective"): STYLE_FORM; a place empty of people is CONTENT.
- **Title or artist** mentioned: BEYOND.
- **Noun phrase** (CONTENT / FACE_BODY only): shortest phrase from the sentence; only objects or figures, never colours, light or moods; for faces name the figure ("man"); several separated by "; ".
"""

# ---------- BEYOND review (?mode=beyond) ----------
# Re-asks BEYOND alone on the main pass, blind to the annotator's earlier answer and other labels.
# Answers go to BEYOND_v2 ("1" yes / "0" no / blank = not answered yet); BEYOND itself is never written.
BEYOND_QUESTION = "Does the reason refer to something outside the painting?"
BEYOND_RULE = """
**BEYOND**: not in the image: memory, association, simile about the whole painting, knowledge, title/artist, personal taste.

- **"Reminds me of" / "reminiscent of"**: always BEYOND.
- **Simile about the whole painting** ("like a nightmare"): BEYOND. Simile about a visible thing ("clouds like cotton"): not BEYOND.
- **Title or artist** mentioned: BEYOND.
"""
V2_COL, V2_AT_COL = "BEYOND_v2", "BEYOND_v2_at"
REVIEW_PHASE = "main"  # T031–T300

# Per-annotator access keys: {"A": "<secret>", "B": "<secret>"}. When the file exists, every link
# needs &key=<secret>, so one annotator cannot open the other's sheet. Kept outside data/annotation/.
KEYS_FILE = os.environ.get("ANNOT_KEYS_FILE", paths.ANNOTATOR_KEYS)


# ---------- data helpers (no Streamlit here, so they can be tested) ----------

def sheet_path(annotator):
    return os.path.join(TAG_DIR, f"annotator_{annotator}.csv")


def load_sheet(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in LABELS + ["noun_phrase", "notes", "tagged_at"]:
        if col not in df.columns:
            df[col] = ""
    return df


def save_sheet(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written sheet


def is_tagged(row):
    return any(str(row[lab]).strip() == "1" for lab in LABELS)


def first_untagged(df, allow_main=True):
    for i, row in df.iterrows():
        if not allow_main and row["phase"] != "pilot":
            return None
        if not is_tagged(row):
            return i
    return None


EMPTY_PHRASES = {"", "-", "–", "—", "--"}


def clean_phrase(noun_phrase):
    """Strip the phrase; a placeholder dash ('-') counts as empty."""
    s = str(noun_phrase).strip()
    return "" if s in EMPTY_PHRASES else s


def validate(selected, noun_phrase):
    if not selected:
        return "Pick at least one label (use UNCLEAR if no reason is given)."
    if "UNCLEAR" in selected and len(selected) > 1:
        return "UNCLEAR is used alone. Untick it or the other labels."
    if NEEDS_PHRASE & set(selected) and not clean_phrase(noun_phrase):
        return "CONTENT or FACE_BODY needs a noun phrase (e.g. 'empty chair', 'man'); '-' does not count."
    return None


def write_row(df, i, selected, noun_phrase, notes):
    for lab in LABELS:
        df.at[i, lab] = "1" if lab in selected else ""
    df.at[i, "noun_phrase"] = clean_phrase(noun_phrase) if NEEDS_PHRASE & set(selected) else ""
    df.at[i, "notes"] = notes.strip()
    df.at[i, "tagged_at"] = datetime.now().isoformat(timespec="seconds")
    return df


def check_key(who, given, keys_file=None):
    """True if access is allowed: no keys file, or the given key matches this annotator's key."""
    keys_file = keys_file or KEYS_FILE
    if not os.path.exists(keys_file):
        return True
    with open(keys_file) as f:
        expected = str(json.load(f).get(who, ""))
    return bool(expected) and hmac.compare_digest(expected.encode(), str(given or "").encode())


def review_rows(df):
    """Sheet positions of the main-pass items, in the annotator's own sheet order."""
    return [i for i in range(len(df)) if df.iloc[i]["phase"] == REVIEW_PHASE]


def v2_answered(df, i):
    return str(df.iloc[i].get(V2_COL, "")).strip() in ("0", "1")


def save_beyond_v2(path, item_id, answer):
    """Write only BEYOND_v2 / BEYOND_v2_at for one item. Re-reads the sheet first so a save from
    another tab is not overwritten; every other column, including BEYOND and tagged_at, is kept."""
    df = load_sheet(path)
    for col in (V2_COL, V2_AT_COL):
        if col not in df.columns:
            df[col] = ""
    hit = df.index[df["item_id"] == item_id]
    if len(hit) != 1 or df.at[hit[0], "phase"] != REVIEW_PHASE:
        raise ValueError(f"{item_id} is not a single main-pass item in {path}")
    df.at[hit[0], V2_COL] = "1" if answer else "0"
    df.at[hit[0], V2_AT_COL] = datetime.now().isoformat(timespec="seconds")
    save_sheet(df, path)
    return df


def beyond_review(st, who, path):
    df = load_sheet(path)
    rows = review_rows(df)
    n = len(rows)
    answered = [v2_answered(df, i) for i in rows]

    if "bv2_pos" not in st.session_state or st.session_state.get("bv2_who") != who:
        st.session_state.bv2_who = who
        st.session_state.bv2_pos = next((k for k, a in enumerate(answered) if not a), 0)
    pos = min(st.session_state.bv2_pos, n - 1)
    i = rows[pos]
    row = df.iloc[i]

    with st.sidebar:
        st.subheader(f"Annotator {who} · BEYOND review")
        st.progress(sum(answered) / n, text=f"{sum(answered)} / {n} answered")
        with st.form("bv2_jump", border=False):
            jump = st.number_input(f"Go to item (1–{n})", min_value=1, max_value=n, value=pos + 1, step=1)
            if st.form_submit_button("Go", use_container_width=True) and int(jump) - 1 != pos:
                st.session_state.bv2_pos = int(jump) - 1
                st.rerun()

    if all(answered):
        st.success("All items answered. Thank you! You can still go back and change any answer.")
    st.caption(f"Item {pos + 1} of {n} · {row['item_id']}" + ("  ·  answered" if answered[pos] else ""))
    st.markdown(f"**Emotion chosen by the viewer:** {row['emotion']}")
    st.markdown(f"> ### {row['explanation']}")

    with st.container(border=True):
        st.markdown(BEYOND_RULE)
        prev = str(row.get(V2_COL, "")).strip()  # only this review's own answer, never BEYOND
        choice = st.radio(f"**{BEYOND_QUESTION}**", ["Yes", "No"], horizontal=True,
                          index={"1": 0, "0": 1}.get(prev), key=f"bv2_{row['item_id']}")
        c1, c2 = st.columns([1, 1])
        back = c1.button("← Back", use_container_width=True, key=f"bv2_back_{row['item_id']}")
        save = c2.button("Save & next →", type="primary", use_container_width=True,
                         key=f"bv2_save_{row['item_id']}")

    if back:
        st.session_state.bv2_pos = max(0, pos - 1)
        st.rerun()
    if save:
        if choice is None:
            st.error("Pick Yes or No.")
        else:
            df = save_beyond_v2(path, row["item_id"], choice == "Yes")
            done = [v2_answered(df, j) for j in rows]
            nxt = next((k for k in range(pos + 1, n) if not done[k]),
                       next((k for k, a in enumerate(done) if not a), None))
            st.session_state.bv2_pos = nxt if nxt is not None else min(pos + 1, n - 1)
            st.rerun()


# ---------- app ----------

def main():
    import streamlit as st

    st.set_page_config(page_title="Cue tagging", layout="centered")

    who = st.query_params.get("annotator", "")
    if who not in ANNOTATORS:
        st.title("Cue tagging")
        st.info("Open your own link: http://localhost:8502/?annotator=B")
        st.stop()

    if not check_key(who, st.query_params.get("key", "")):
        st.title("Cue tagging")
        st.error("This link is missing its access key. Use the personal link you were sent.")
        st.stop()

    path = sheet_path(who)
    if not os.path.exists(path):
        st.error(f"Sheet not found: {path}")
        st.stop()

    if st.query_params.get("mode", "") == "beyond":
        beyond_review(st, who, path)
        return

    df = load_sheet(path)
    n = len(df)
    n_pilot = int((df["phase"] == "pilot").sum())
    done = df.apply(is_tagged, axis=1)
    pilot_done = bool(done[df["phase"] == "pilot"].all())

    # pilot gate: main items stay locked until the annotator confirms the pilot was compared
    gate_key = f"pilot_reviewed_{who}"
    gate_file = os.path.join(TAG_DIR, f".pilot_reviewed_{who}")
    if gate_key not in st.session_state:
        st.session_state[gate_key] = os.path.exists(gate_file)

    with st.sidebar:
        st.subheader(f"Annotator {who}")
        st.progress(done.mean(), text=f"{int(done.sum())} / {n} tagged")
        st.caption(f"Pilot: {int(done[df['phase'] == 'pilot'].sum())} / {n_pilot}")
        jump_box = st.container()  # "Go to item" is filled in below, once the current item is known
        if pilot_done and not st.session_state[gate_key]:
            st.warning("Pilot finished. Compare your pilot labels with your colleague "
                       "and update the codebook before the main pass.")
            if st.button("We have compared the pilot, unlock main pass"):
                open(gate_file, "w").close()
                st.session_state[gate_key] = True
                st.rerun()
        with st.expander("Labels"):
            for lab in LABELS:
                st.markdown(f"**{lab}**: {HELP[lab]}")
        with st.expander("Edge-case rules"):
            st.markdown(EDGE_RULES)

    allow_main = st.session_state[gate_key]
    limit = n if allow_main else n_pilot

    if "idx" not in st.session_state or st.session_state.get("who") != who:
        st.session_state.who = who
        nxt = first_untagged(df, allow_main)
        st.session_state.idx = nxt if nxt is not None else 0

    # ?item=N opens at item N (1-based), clamped to what this annotator may see.
    # Applied once per session per value, so normal navigation is not pulled back to it.
    item_param = st.query_params.get("item")
    if item_param is not None and st.session_state.get("item_param_used") != (who, item_param):
        st.session_state.item_param_used = (who, item_param)
        try:
            st.session_state.idx = max(1, min(int(item_param), limit)) - 1
        except ValueError:
            pass

    i = min(st.session_state.idx, limit - 1)
    row = df.iloc[i]

    with jump_box:
        with st.form("jump_form", border=False):
            jump = st.number_input(f"Go to item (1–{limit})", min_value=1, max_value=limit,
                                   value=i + 1, step=1)
            if st.form_submit_button("Go", use_container_width=True) and int(jump) - 1 != i:
                st.session_state.idx = int(jump) - 1
                st.rerun()
        if not allow_main:
            st.caption(f"Main pass locked: items 1–{n_pilot} (pilot) only.")

    if not allow_main and pilot_done:
        st.success("Pilot complete. Unlock the main pass from the sidebar after comparing with your colleague.")
    if bool(done.all()):
        st.success("All items tagged. Thank you! You can still go back and change any item.")

    st.caption(f"Item {i + 1} of {limit} · {row['item_id']} · {row['phase']}"
               + ("  ·  already tagged" if is_tagged(row) else ""))
    st.markdown(f"**Emotion chosen by the viewer:** {row['emotion']}")
    st.markdown(f"> ### {row['explanation']}")

    # No st.form here: widgets outside a form rerun on each tick, so the "Selected:" line stays live.
    # One column, codebook order, so neighbouring labels (e.g. FACE_BODY / STYLE_FORM) are not side by side.
    with st.container(border=True):
        st.write("Which cues does the viewer link to the feeling? Tick all that apply.")
        selected = []
        for lab in LABELS:
            if st.checkbox(lab, value=str(row[lab]).strip() == "1", help=HELP[lab],
                           key=f"{lab}_{row['item_id']}"):
                selected.append(lab)
        st.markdown(f"**Selected:** {', '.join(selected) if selected else '(none)'}")
        noun_phrase = st.text_input("Noun phrase (only for CONTENT / FACE_BODY)", value=row["noun_phrase"],
                                    key=f"np_{row['item_id']}")
        notes = st.text_input("Notes (optional, e.g. unsure why)", value=row["notes"],
                              key=f"notes_{row['item_id']}")
        c1, c2 = st.columns([1, 1])
        back = c1.button("← Back", use_container_width=True, key=f"back_{row['item_id']}")
        save = c2.button("Save & next →", type="primary", use_container_width=True,
                         key=f"save_{row['item_id']}")

    if back:
        st.session_state.idx = max(0, i - 1)
        st.rerun()
    if save:
        err = validate(selected, noun_phrase)
        if err:
            st.error(err)
        else:
            df = write_row(df, i, selected, noun_phrase, notes)
            save_sheet(df, path)
            nxt = first_untagged(df, allow_main)
            st.session_state.idx = nxt if nxt is not None else min(i + 1, limit - 1)
            st.rerun()


if __name__ == "__main__":
    main()
