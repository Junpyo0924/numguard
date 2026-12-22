"""Phase 2: compare the numguard aligner with the legacy verify.py on every production summary.

Writes artifacts/results/phase2_legacy_comparison.json and artifacts/results/phase2_disagreements.csv
(receipt number, span surface ≤ 40 chars, aligner status, legacy verdict) — no source or summary text.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from numguard.baselines.legacy_verify import legacy_check

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "artifacts" / "results"


def main() -> None:
    texts = pd.read_parquet(ROOT / "data/raw/texts.parquet").set_index("rcept_no")["text_ko"]
    summ = pd.read_parquet(ROOT / "data/raw/summaries.parquet").set_index("rcept_no")
    filings = pd.read_parquet(ROOT / "data/raw/filings.parquet").set_index("rcept_no")
    en = pd.read_parquet(ROOT / "data/interim/spans_en.parquet")
    en = en[en.run_id == "seoultape_prod|kmarket_translate_v1|0"]
    rows = []
    for rid, r in summ.iterrows():
        bad = legacy_check(
            r.headline,
            r.summary,
            json.loads(r.full_json),
            texts[rid],
            str(filings.loc[rid, "report_nm"] or "") if pd.notna(filings.loc[rid, "report_nm"]) else "",
        )
        rows.append({"rcept_no": rid, "legacy_flag": bool(bad), "legacy_bad": bad})
    leg = pd.DataFrame(rows).set_index("rcept_no")
    ours = en.assign(flag=~en.status.isin(["exact", "within_rounding"])).groupby("rcept_no")["flag"].any()
    df = leg.join(ours.rename("aligner_flag")).fillna({"aligner_flag": False})
    ct = pd.crosstab(df.legacy_flag, df.aligner_flag)
    flagged = en[~en.status.isin(["exact", "within_rounding"])]
    out = {
        "n_filings": len(df),
        "legacy_flagged_filings": int(df.legacy_flag.sum()),
        "aligner_flagged_filings": int(df.aligner_flag.sum()),
        "both": int((df.legacy_flag & df.aligner_flag).sum()),
        "aligner_only": int((~df.legacy_flag & df.aligner_flag).sum()),
        "legacy_only": int((df.legacy_flag & ~df.aligner_flag).sum()),
        "aligner_flagged_spans_by_status": flagged.status.value_counts().to_dict(),
        "aligner_flagged_spans_by_qtype": flagged.qtype.value_counts().to_dict(),
        "legacy_checks_cover_qtypes": [
            "currency (₩ only)",
            "percent",
            "date (ISO)",
            "integers ≥ 10,000 with commas",
        ],
        "crosstab": {
            f"legacy={i}": {f"aligner={j}": int(ct.loc[i, j]) for j in ct.columns} for i in ct.index
        },
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "phase2_legacy_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    dis = flagged.merge(df.reset_index()[["rcept_no", "legacy_flag"]], on="rcept_no")
    dis[["rcept_no", "span_id", "segment", "surface", "qtype", "status", "residual", "legacy_flag"]].to_csv(
        RES / "phase2_disagreements.csv", index=False
    )
    legacy_only = df[df.legacy_flag & ~df.aligner_flag]
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if len(legacy_only):
        print(legacy_only.legacy_bad.head(20).to_string())


if __name__ == "__main__":
    main()
