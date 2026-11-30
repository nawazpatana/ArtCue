"""
Week 1, step 3: tag the cue type of each explanation with a local LLM, following the codebook.

Runs with vLLM if installed (fast), otherwise Hugging Face transformers.
Default model: Qwen/Qwen3-8B (fits easily on a 32 GB RTX 5090 in bf16). Thinking mode is switched off.

Inputs
  --input        a CSV with the explanation text: either annotations_clean.csv (all rows are tagged,
                 filtered to --split if given) or a tagging sheet (annotator_A.csv) for the LLM-vs-gold check
Outputs
  --output       the input rows + llm_<LABEL> columns (0/1) + llm_noun_phrase + llm_raw + llm_parse_ok

Examples
  # tag the 300 hand-tagging items (to compare with the gold labels)
  python scripts/03_llm_tag_cues.py --input data/annotation/annotator_A.csv --text-col explanation \
      --emotion-col emotion --output data/annotation/llm_on_sample.csv
  # tag the whole cleaned test split
  python scripts/03_llm_tag_cues.py --input data/processed/annotations_clean.csv --split test --only-cue-analysis \
      --output data/processed/test_cues_llm.csv
"""
import argparse
import json
import re

import pandas as pd

LABELS = ["COLOUR_LIGHT", "CONTENT", "FACE_BODY", "STYLE_FORM", "BEYOND", "UNCLEAR"]

SYSTEM = """You label why a museum visitor felt an emotion about a painting. You see only their sentence.
Tag which kind of cue the viewer links to their feeling. Several labels may apply.

COLOUR_LIGHT: hue, colour names, brightness, darkness, saturation, contrast, light, shadow, tone, palette.
CONTENT: a depicted object, place, scene, animal, action or event.
FACE_BODY: a facial expression, gaze, posture or gesture of a figure.
STYLE_FORM: brushwork, texture, line, composition, abstraction, technique, how it is painted.
BEYOND: something not in the image: a memory, personal association, comparison of the whole painting, knowledge, the title or artist, a personal taste.
UNCLEAR: no reason given, too vague, or not about the painting.

Rules:
- Tag the reason for the feeling, not every word mentioned.
- "Dark"/"bright" count as COLOUR_LIGHT only when they describe tone or light, not grim subject matter.
- A person mentioned without expression or pose is CONTENT; an expression or pose is FACE_BODY.
- The colour of a specific object ("the red dress") gets COLOUR_LIGHT and CONTENT.
- A simile about a visible thing ("clouds like cotton") is CONTENT; a simile about the whole painting ("like a nightmare") is BEYOND.
- "Reminds me of" / "reminiscent of" a memory, place or person is always BEYOND, plus any visible thing the sentence names.
- Weather or sky is CONTENT; add COLOUR_LIGHT only if colour or light is named.
- A depicted event (a lynching, a battle, an execution) is CONTENT.
- A mood word next to a named thing ("a quiet peaceful village") gets the named thing (CONTENT).
  Only a mood word with nothing named ("it feels so peaceful", "chaotic") is UNCLEAR.
- Composition ("crowded", "empty space", "balanced", "a frame within the frame", "the perspective", "the way it is arranged")
  is STYLE_FORM, not CONTENT; a place empty of people is CONTENT.
- The title or the artist is BEYOND.
- UNCLEAR is used alone: never combine it with another label.
- noun_phrase: for CONTENT or FACE_BODY, the shortest phrase naming the thing in the image, copied from the sentence
  (for FACE_BODY name the figure, e.g. "man", not the emotion). Separate several with "; ". Otherwise "".
  Name only objects or figures, never colours, light, darkness or moods ("the snow and darkness" -> "snow").

Answer with JSON only, exactly these keys:
{"COLOUR_LIGHT":0,"CONTENT":0,"FACE_BODY":0,"STYLE_FORM":0,"BEYOND":0,"UNCLEAR":0,"noun_phrase":""}"""

FEW_SHOT = [
    ("sadness", "The cold blue tones make the room feel lonely.",
     {"COLOUR_LIGHT": 1, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": ""}),
    ("sadness", "The empty chair makes me think of someone who left.",
     {"COLOUR_LIGHT": 0, "CONTENT": 1, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": "empty chair"}),
    ("fear", "The man looks terrified and the red sky is ominous.",
     {"COLOUR_LIGHT": 1, "CONTENT": 1, "FACE_BODY": 1, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": "man; red sky"}),
    ("contentment", "It reminds me of summers at my grandmother's farm.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 1, "UNCLEAR": 0, "noun_phrase": ""}),
    ("excitement", "The wild brushstrokes give it so much energy.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 1, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": ""}),
    ("contentment", "The balanced composition and empty space make it feel restful.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 1, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": ""}),
    ("contentment", "The old church in the quiet village reminds me of where I grew up.",
     {"COLOUR_LIGHT": 0, "CONTENT": 1, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 1, "UNCLEAR": 0, "noun_phrase": "old church; village"}),
    ("awe", "The painting inside the painting and the odd perspective are fascinating.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 1, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": ""}),
    ("sadness", "The grey fog and the darkness over the empty harbour feel bleak.",
     {"COLOUR_LIGHT": 1, "CONTENT": 1, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 0, "noun_phrase": "harbour"}),
    ("contentment", "It feels so peaceful.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 1, "noun_phrase": ""}),
    ("amusement", "This is nice.",
     {"COLOUR_LIGHT": 0, "CONTENT": 0, "FACE_BODY": 0, "STYLE_FORM": 0, "BEYOND": 0, "UNCLEAR": 1, "noun_phrase": ""}),
]


def build_messages(emotion, text):
    msgs = [{"role": "system", "content": SYSTEM}]
    for emo, t, ans in FEW_SHOT:
        msgs.append({"role": "user", "content": f"Emotion: {emo}\nSentence: {t}"})
        msgs.append({"role": "assistant", "content": json.dumps(ans)})
    msgs.append({"role": "user", "content": f"Emotion: {emotion}\nSentence: {text}"})
    return msgs


def parse(raw):
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {lab: int(bool(int(d.get(lab, 0) or 0))) for lab in LABELS}
    np_ = d.get("noun_phrase", "")
    out["noun_phrase"] = np_ if isinstance(np_, str) else "; ".join(map(str, np_))
    cues = [lab for lab in LABELS if lab != "UNCLEAR"]
    if any(out[lab] for lab in cues):
        out["UNCLEAR"] = 0  # same rule as the codebook and the app: UNCLEAR only alone
    else:
        out["UNCLEAR"] = 1
    return out


def run_vllm(model, conversations, max_new_tokens, batch):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outs = llm.chat(conversations, sp, chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text for o in outs]


def run_transformers(model, conversations, max_new_tokens, batch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda")
    lm.eval()
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for c in conversations]
    results = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        new = gen[:, enc["input_ids"].shape[1]:]
        results += tok.batch_decode(new, skip_special_tokens=True)
        print(f"  {min(i + batch, len(texts))}/{len(texts)}", end="\r")
    print()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--text-col", default="utterance")
    p.add_argument("--emotion-col", default="emotion")
    p.add_argument("--split-col", default="split")
    p.add_argument("--split", default=None, help="tag only this split, e.g. test")
    p.add_argument("--only-cue-analysis", action="store_true", help="keep rows with in_cue_analysis == True")
    p.add_argument("--limit", type=int, default=None, help="tag only the first N rows (for a quick test)")
    p.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    p.add_argument("--batch", type=int, default=32, help="batch size for the transformers backend")
    p.add_argument("--max-new-tokens", type=int, default=96)
    a = p.parse_args()

    df = pd.read_csv(a.input)
    if a.split:
        df = df[df[a.split_col].astype(str).str.lower() == a.split.lower()]
    if a.only_cue_analysis and "in_cue_analysis" in df.columns:
        df = df[df["in_cue_analysis"]]
    if a.limit:
        df = df.head(a.limit)
    df = df.reset_index(drop=True)
    print(f"Tagging {len(df)} explanations with {a.model}")

    convs = [build_messages(e, t) for e, t in zip(df[a.emotion_col].astype(str), df[a.text_col].fillna("").astype(str))]

    backend = a.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm"
        except ImportError:
            backend = "transformers"
    print(f"Backend: {backend}")
    raws = (run_vllm if backend == "vllm" else run_transformers)(a.model, convs, a.max_new_tokens, a.batch)

    parsed = [parse(r) for r in raws]
    df["llm_raw"] = raws
    df["llm_parse_ok"] = [x is not None for x in parsed]
    for lab in LABELS:
        df[f"llm_{lab}"] = [x[lab] if x else pd.NA for x in parsed]
    df["llm_noun_phrase"] = [x["noun_phrase"] if x else pd.NA for x in parsed]
    df.to_csv(a.output, index=False)

    ok = df["llm_parse_ok"].mean() if len(df) else 0
    print(f"Saved {a.output}. Parsed: {ok:.1%}")
    print(df[[f"llm_{lab}" for lab in LABELS]].astype("Float64").mean().round(3).to_string())


if __name__ == "__main__":
    main()