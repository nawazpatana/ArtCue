# Cue-tagging app

A small Streamlit app for the two annotators. Each person opens their own link, sees one explanation at a time, ticks labels, and every answer is saved straight into their own sheet (`data/annotation/annotator_A.csv` or `annotator_B.csv`), in the format `scripts/04_agreement.py` reads.

## What it does

- Shows the viewer's emotion and explanation; tick one or more labels; type the noun phrase for CONTENT or FACE_BODY.
- Checks each answer: at least one label, UNCLEAR used alone, noun phrase present when needed.
- Saves after every item (safe if the browser closes) and reopens at the first untagged item.
- Pilot first: the 270 main items stay locked until the annotator presses "We have compared the pilot" in the sidebar.
- Label definitions and the edge-case rules are in the sidebar.
- Each person sees only their own sheet, never the other annotator's or the LLM's labels.

## Install and start (on the GPU server, from the repository root)

```bash
pip install streamlit
pip install --no-deps -e .     # the app imports artcue.paths
streamlit run scripts/annotate_app.py --server.port 8501 --server.address 127.0.0.1
```

Install it in a separate venv if you don't want to touch `/workspace/.venv`: `python -m venv ~/annot-venv && ~/annot-venv/bin/pip install streamlit pandas && ~/annot-venv/bin/pip install --no-deps -e .`.
The sheet folder defaults to `data/annotation/`; override it with `TAG_DIR=...`.

## How each annotator connects (pick one)

| Situation | How |
|---|---|
| **Annotator has SSH access to the server** (recommended) | On their laptop: `ssh -L 8501:127.0.0.1:8501 <user>@<server>`, then open `http://localhost:8501/?annotator=B` |
| **You are both on the lab network** | Start with `--server.address 0.0.0.0`, then open `http://<server-ip>:8501/?annotator=B`. Anyone on that network can reach it, so stop the app when tagging is done |
| **No server access** | Copy the code (`src/`, `scripts/annotate_app.py`, `pyproject.toml`) and `data/annotation/annotator_B.csv` to the colleague's laptop (same folder layout), run `pip install --no-deps -e .` and `streamlit run scripts/annotate_app.py` there, and have them send `annotator_B.csv` back |

You use `?annotator=A`; your colleague uses `?annotator=B`.

## After tagging

```bash
python scripts/04_agreement.py humans --a data/annotation/annotator_A.csv --b data/annotation/annotator_B.csv --out-dir data/annotation/
```

Keep a backup copy of both sheets before adjudication.
