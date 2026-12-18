import os

os.environ["HF_HUB_OFFLINE"] = "1"

from surprisal import AutoHuggingFaceModel
import pandas as pd
import sys
import math
import matplotlib.pyplot as plt



MODEL = "gpt2"  # or gpt2-medium / gpt2-large / gpt2-xl / path to a local folder
INPUT = sys.argv[1] if len(sys.argv) > 1 else "covey_stimuli_gpt2.xlsx"
SHEET = "Target Items"
OUTPUT = "surprisal_results_2.xlsx"
AFTER = 2  

m = AutoHuggingFaceModel.from_pretrained('gpt2')
m.to('mps') # optionally move your model to GPU!

island = ["a", "b"]
non_island = ["c", "d"]

df = pd.read_excel(INPUT, sheet_name=SHEET)
# print(df)
surprisals = []
results = {"a": [], "b": [], "c": [], "d": []}

def summarize(df):
    out = (
        df.groupby(["condition", "island_status", "extraction"])["surprisal_2"]
        .agg(n="count", mean="mean", sd="std", se="sem", median="median")
        .reset_index()
    )
    return out

for sentence, condition in zip(df["sentence"], df["condition"]):
    if not sentence:
        break
    if condition in island:
        [surprisal] = m.surprise(sentence)
        surprisal_log = surprisal[7, "word"]
        #print(surprisal[7, "word"])

    elif condition in non_island:
        [surprisal] = m.surprise(sentence)
        surprisal_log = surprisal[6, "word"]
        #print(surprisal[6, "word"])
    
    results[condition].append(surprisal)
    surprisal_2 = surprisal_log / math.log(2)
    surprisals.append({"surprisal": surprisal_log, "surprisal_2": surprisal_2})


#print(surprisals)
df = pd.concat([df, pd.DataFrame(surprisals)], axis=1)
with_summary = summarize(df)

with pd.ExcelWriter(OUTPUT) as writer:
    df.to_excel(writer, sheet_name="results_by_sent", index=False)
    with_summary.to_excel(writer, sheet_name="with_summary", index=False)


# trying to figure out how to graph this
rows = []
for condition, condition_results in results.items():
    name_pos = 7 if condition in ["a", "b"] else 6
    for item, s in enumerate(condition_results):
        n_words = max(w for w in s._tokens.word_ids if w is not None) + 1
        for w in range(min(n_words, name_pos + AFTER + 1)):
            x = s[w, "word"]
            rows.append({
                "condition": condition,
                "item": item,
                "position": w - name_pos,   # 0 = the name, -1 = word before, +1 = word after
                "word": m.tokenizer.convert_tokens_to_string(x.text.split()).strip(),
                "surprisal_bits": float(x) / math.log(2),
            })
long = pd.DataFrame(rows)

# 2. Average across items at each position
means = (long.groupby(["condition", "position"])["surprisal_bits"]
             .agg(["mean", "sem", "count"]).reset_index())

# 3. One panel per condition
means = means[means["position"] >= -1]
labels = {"a": "Island, if", "b": "Island, who", "c": "Non-island, if", "d": "Non-island, who"}
colors = {"a": "tab:green", "b": "tab:green", "c": "tab:orange", "d": "tab:orange"}
styles = {"a": "--", "b": "-", "c": "--", "d": "-"}

fig, ax = plt.subplots(figsize=(10, 6))
for condition in ["a", "b", "c", "d"]:
    d = means[means["condition"] == condition]
    ax.errorbar(d["position"], d["mean"], yerr=d["sem"], label=labels[condition],
                color=colors[condition], linestyle=styles[condition], marker="o", capsize=3)

positions = sorted(means["position"].unique())
ax.set_xticks(positions)
ax.set_xticklabels(["Name" if p == 0 else f"{p:+d}" for p in positions])
ax.set_xlabel("Word position relative to the critical name")
ax.set_ylabel("Mean surprisal (bits)")
ax.legend()
fig.tight_layout()
plt.savefig("surprisal_by_word.png", dpi=200)
plt.show()