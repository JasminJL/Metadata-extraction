"""
extract_metadata.py
--------------------
LLM-based metadata extraction from your GROBID section output.

Reads:   refined_sections.xlsx   (columns: file, Abstract, Contact, Description)
         metadata_aliases.xlsx   (your canonical vocab, loaded at runtime)
Writes:  mapped_metadata_llm.xlsx (organismID + {field}_value + {field}_evidence)

The output columns match your ground-truth file, so the validation/scoring
step can run on it unchanged.
"""

import os
import re
import json
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ============================================================
# CONFIG  -- check these match your machine before running
# ============================================================
BASE_DIR     = r"G:\Shared drives\2026_UCMerced_Jasmin"
REFINED_XLSX = os.path.join(BASE_DIR, "refined_sections.xlsx")
ALIASES_XLSX = os.path.join(BASE_DIR, "metadata_aliases.xlsx")
OUTPUT_XLSX  = os.path.join(BASE_DIR, "mapped_metadata_llm.xlsx")

MODEL = "anthropic/claude-sonnet"   # swap to openai/gpt-4o, lbl/cborg-chat, etc.
LIMIT = None            # process only the first N papers while testing; None = all
SLEEP_BETWEEN = 0.5  # small pause between papers, easy on the API

# ============================================================
# Field definitions
#   type:  "choice" pick from your canonical list | "open" free canonical token
#          "range"  numeric min-max               | "text" free text
#   group: "main"   -> Abstract + Description      | "contact" -> Contact
# ============================================================
FIELD_SPECS = [
    {"name": "Gram Stain",          "type": "choice", "group": "main"},
    {"name": "Sporulation",         "type": "choice", "group": "main"},
    {"name": "Motility",            "type": "choice", "group": "main"},
    {"name": "Oxygen Requirement",  "type": "choice", "group": "main",
     "hint": "treat 'facultatively anaerobic' as anaerobe, 'facultatively aerobic'/'microaerophilic' as aerobe"},
    {"name": "Color",               "type": "choice", "group": "main"},
    {"name": "Cell Shape",          "type": "choice", "group": "main"},
    {"name": "Host Diseases",       "type": "open",   "group": "main",
     "hint": "name of a disease the organism causes in a host, lowercase; null for non-pathogenic / environmental isolates"},
    {"name": "Isolation Country",   "type": "open",   "group": "main",
     "hint": "country (or sea/ocean) the strain was isolated from, lowercase full name e.g. 'china', 'south korea'"},
    {"name": "Cell Diameter",       "type": "range",  "group": "main",
     "hint": "cell width/diameter in micrometres"},
    {"name": "Cell Length",         "type": "range",  "group": "main",
     "hint": "cell length in micrometres"},
    {"name": "pH",                  "type": "range",  "group": "main",
     "hint": "pH range over which the strain grows"},
    {"name": "Growth Temp",         "type": "range",  "group": "main",
     "hint": "temperature range in degrees C over which the strain grows"},
    {"name": "Collection Site",     "type": "text",   "group": "main",
     "hint": "the material/environment the strain was isolated from, e.g. 'forest soil', 'freshwater lake'"},
    {"name": "Isolation Host Name", "type": "text",   "group": "main",
     "hint": "the host organism the strain was isolated from if any (e.g. 'human', 'buffalo'); null for environmental isolates"},
    {"name": "Contact Name",        "type": "text",   "group": "contact",
     "hint": "full name of the corresponding author"},
    {"name": "Contact Email",       "type": "text",   "group": "contact",
     "hint": "email address of the corresponding author"},
]

# ============================================================
# Load your alias file -> canonical vocab + alias->canonical snapper
# ============================================================
def load_aliases(path):
    df = pd.read_excel(path, engine="openpyxl")
    canon_by_field, snap = {}, {}
    for _, row in df.iterrows():
        field = str(row["Metadata Field"]).strip()
        canon = str(row["Canonical Value"]).strip()
        if not field or field.lower() == "nan":
            continue
        canon_by_field.setdefault(field, [])
        if canon and canon not in canon_by_field[field]:
            canon_by_field[field].append(canon)
        snap.setdefault(field, {})
        snap[field][canon.lower()] = canon
        for a in row.drop(["Metadata Field", "Canonical Value"]).dropna().astype(str):
            a = a.strip().rstrip(",").strip()
            if a:
                snap[field][a.lower()] = canon
    return canon_by_field, snap

# ============================================================
# Prompt construction
# ============================================================
def field_instructions(group, canon_by_field):
    lines = []
    for s in FIELD_SPECS:
        if s["group"] != group:
            continue
        name, ftype, hint = s["name"], s["type"], s.get("hint", "")
        if ftype == "choice":
            allowed = ", ".join(canon_by_field.get(name, [])) or "(as stated in text)"
            line = f'- "{name}": choose exactly one of [{allowed}], or null if not stated.'
            if hint:
                line += f" ({hint})"
        elif ftype == "open":
            line = f'- "{name}": {hint}.'
        elif ftype == "range":
            line = f'- "{name}": {hint}. Format as "min-max" numbers only, no units (e.g. "0.5-0.8"); a single number is ok; null if not stated.'
        else:  # text
            line = f'- "{name}": {hint}. null if not stated.'
        lines.append(line)
    return "\n".join(lines)

def build_prompt(group, text, canon_by_field):
    fields = [s["name"] for s in FIELD_SPECS if s["group"] == group]
    example = ", ".join(f'"{f}": {{"value": ..., "evidence": ...}}' for f in fields[:2])
    return f"""You are extracting standardized metadata about the single strain described in the text below. Use only information stated in the text; do not guess.

For each field return its value plus a short evidence snippet (a brief phrase from the text, max ~20 words) showing where it came from. If a field is not stated, return null for both value and evidence.

Fields:
{field_instructions(group, canon_by_field)}

Return ONLY a JSON object, no other text, shaped like:
{{ {example}, ... }}

Text:
\"\"\"
{text}
\"\"\""""

# ============================================================
# CBorg call + robust JSON parsing
# ============================================================
def parse_json(raw):
    raw = raw.strip()
    if raw.startswith("```"):                       # strip ```json ... ``` fences
        raw = raw.split("```")[1].lstrip("json").strip()
    start, end = raw.find("{"), raw.rfind("}")      # grab outermost braces
    if start != -1 and end != -1:
        raw = raw[start:end + 1]
    return json.loads(raw)

def call_llm(client, prompt, retries=2):
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return parse_json(resp.choices[0].message.content)
        except json.JSONDecodeError:
            prompt += "\n\nReturn ONLY valid JSON, nothing else."
        except Exception as e:
            print(f"    ! API error (attempt {attempt + 1}): {e}")
            time.sleep(2)
    print("    ! gave up on this call, recording nulls")
    return {}

# ============================================================
# Value normalization (to match your ground-truth formatting)
# ============================================================
NULLISH = {"", "null", "none", "na", "n/a", "not stated", "unknown"}

def normalize(field, ftype, value, snap):
    if value is None:
        return None
    v = str(value).strip()
    if v.lower() in NULLISH:
        return None
    if ftype in ("choice", "open"):
        low = v.lower()
        return snap.get(field, {}).get(low, low)        # snap to canonical, else lowercase
    if ftype == "range":
        v = v.replace("–", "-").replace("—", "-")
        v = re.sub(r"(µm|um|μm|°\s*c|degrees?\s*c|\s)", "", v, flags=re.I)
        return v or None
    return v                                            # free text, kept as-is

def organism_id_from_file(fname):
    return os.path.splitext(str(fname))[0].split("_")[0].strip()

# ============================================================
# Main
# ============================================================
def main():
    load_dotenv()
    client = OpenAI(api_key=os.environ["CBORG_API_KEY"],
                    base_url="https://api.cborg.lbl.gov")
    canon_by_field, snap = load_aliases(ALIASES_XLSX)

    ref = pd.read_excel(REFINED_XLSX, engine="openpyxl")
    if LIMIT:
        ref = ref.head(LIMIT)
    print(f"Processing {len(ref)} paper(s) with model '{MODEL}'\n")

    rows = []
    for i, r in ref.iterrows():
        fname = r.get("file", "")
        oid = organism_id_from_file(fname)
        main_text = " ".join(str(r[c]) for c in ("Abstract", "Description")
                             if c in r and pd.notna(r[c]))
        contact_text = str(r["Contact"]) if "Contact" in r and pd.notna(r["Contact"]) else ""
        print(f"[{len(rows)+1}/{len(ref)}] {fname}  (id={oid})")

        main_json    = call_llm(client, build_prompt("main", main_text, canon_by_field)) if main_text.strip() else {}
        contact_json = call_llm(client, build_prompt("contact", contact_text, canon_by_field)) if contact_text.strip() else {}
        combined = {**main_json, **contact_json}

        out = {"organismID": oid}
        for s in FIELD_SPECS:
            entry = combined.get(s["name"]) or {}
            if not isinstance(entry, dict):
                entry = {"value": entry, "evidence": None}
            out[f"{s['name']}_value"]    = normalize(s["name"], s["type"], entry.get("value"), snap)
            out[f"{s['name']}_evidence"] = entry.get("evidence")
        rows.append(out)
        time.sleep(SLEEP_BETWEEN)

    cols = ["organismID"] + [f"{s['name']}_{suf}" for s in FIELD_SPECS for suf in ("value", "evidence")]
    pd.DataFrame(rows, columns=cols).to_excel(OUTPUT_XLSX, index=False, engine="openpyxl")
    print(f"\nSaved {len(rows)} rows -> {OUTPUT_XLSX}")

if __name__ == "__main__":
    main()
