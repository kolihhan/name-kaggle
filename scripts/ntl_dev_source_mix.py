"""Previously used seven-label source transfer, same 100 rows per label in each arm."""
import json
from time import perf_counter

from ntl_dev_sibling_screen import balanced_accuracy_score, fit, pd, threadpool_limits


def main():
    start = perf_counter()
    official = pd.read_csv("data/train.csv")
    external = pd.read_parquet("data/external/gpt_gemini_generations.parquet")
    expected = {label: provider + "/" + label for provider, prefix in
                (("google", "gemini"), ("openai", "gpt"))
                for label in external.model.unique() if label.startswith(prefix)}
    expected["gpt-5.5"] = "openai/gpt-5.5-2026-04-23"
    external = external[(external.model_seen == external.model.map(expected))
                        & (external.setting == "default") & (external.finish_reason == "stop")]
    common = external[external.model != "gemini-3.1-pro-preview"]
    complete = sorted(key for key, group in common.groupby("prompt_id") if group.model.nunique() == 7)
    eval_ids = set(complete[:50])
    held = common[common.prompt_id.isin(eval_ids)].drop_duplicates(["prompt_id", "model"])
    pool = common[~common.prompt_id.isin(eval_ids)]
    labels = sorted(held.model.unique())
    assert len(held) == 350 and len(labels) == 7
    a, b = [], []
    for label in labels:
        source = official[official.model == label].sample(100, random_state=19)
        donor = pool[pool.model == label].sample(50, random_state=19)
        a.extend((source.iloc[:50], donor))
        b.append(source)
    a, b = pd.concat(a), pd.concat(b)
    for arm in (a, b):
        assert not set(held.text.str.lower().str.split().str.join(" ")) & set(
            arm.text.str.lower().str.split().str.join(" "))
    m, n = fit(a).predict(held.text), fit(b).predict(held.text)
    y = held.model.to_numpy()
    mixed, omit = [balanced_accuracy_score(y, p) for p in (m, n)]
    print(json.dumps(dict(rows=len(held), prompts=len(eval_ids), complete_groups=len(complete),
                          mixed=mixed, omit=omit, gain=mixed-omit,
                          rescues=int(((n != y) & (m == y)).sum()),
                          regressions=int(((n == y) & (m != y)).sum()),
                          decision="KEEP_SOURCE_MIX" if mixed-omit >= .05 else "STOP",
                          seconds=perf_counter()-start)))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
