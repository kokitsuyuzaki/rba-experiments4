#!/usr/bin/env python3
"""Write the final report in Japanese, with its sixteen items filled from the tables.

The narrative items (novelty, publication prospects, remaining work) are kept in
docs/final_report_sections_ja.md so that prose can be edited without touching the counts, and the counted
items are regenerated every time so the report cannot fall behind the results.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]
T = R / "results/tables"
OUT = R / "docs/final_report_ja.md"
SECTIONS = R / "docs/final_report_sections_ja.md"


def tsv(name, **kw):
    f = T / name if not str(name).startswith("/") else Path(name)
    return pd.read_csv(f, sep="\t", engine="python", on_bad_lines="skip", **kw) if Path(f).exists() else pd.DataFrame()


def triage():
    parts = [tsv(f) for f in sorted((R / "literature").glob("triage_*.tsv"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def section(name: str) -> str:
    """One narrative section, by its heading, from the editable file."""
    if not SECTIONS.exists():
        return "（未記入）"
    for block in SECTIONS.read_text().split("\n## ")[1:]:
        head, _, body = block.partition("\n")
        if head.strip() == name:
            return body.strip()
    return "（未記入）"


def main():
    s = json.loads((T / "summary.json").read_text())
    nums = json.loads((R / "manuscript/numbers_all.json").read_text())
    tri, st = triage(), tsv("studies.tsv")
    prim = tsv("primary.tsv")
    prim = prim[prim.is_primary == 1] if "is_primary" in prim else prim
    abl = tsv("ablation.tsv")
    done = st[st.has_results] if "has_results" in st else st

    import sys
    sys.path.insert(0, str(R / "scripts/visualization"))
    from common import step_family, MULTI

    # per-preprocessing and per-model effect, each within a metric family, never pooled across families
    lines_step, lines_model = [], []
    if len(abl):
        a = abl[abl.condition.str.startswith("K_")].copy()
        a["family"] = a.condition.map(step_family)
        a = a[~a.family.isin(MULTI | {"other"})]
        a = a.merge(tsv("performance.tsv")[["study_id", "dataset", "model", "metric", "family"]]
                    .rename(columns={"family": "metric_family"}),
                    on=["study_id", "dataset", "model", "metric"], how="left")
        a = a[a.metric_family.isin(["accuracy", "auroc", "cindex", "correlation"])]
        for (fam, mf), g in a.groupby(["family", "metric_family"]):
            lines_step.append(f"| {fam} | {mf} | {g.study_id.nunique()} | {100 * g.delta_to_B.median():+.2f} | "
                              f"{100 * g.delta_to_B.min():+.2f} | {100 * g.delta_to_B.max():+.2f} |")
        for (mod, mf), g in a.groupby([a.model.astype(str).str.slice(0, 40), "metric_family"]):
            lines_model.append(f"| {mod} | {mf} | {g.study_id.nunique()} | {100 * g.delta_to_B.median():+.2f} |")

    unchanged = prim[prim.delta.abs() <= 0.02] if len(prim) else prim
    large = prim[prim.delta.abs() > 0.05].sort_values("delta", ascending=False) if len(prim) else prim

    def rows(df, n=12):
        return "\n".join(f"| {r.study_id} | {r.get('field', '')} | {r.metric} | {r.A:.4g} | {r.B:.4g} | "
                         f"{100 * r.delta:+.2f} |" for _, r in df.head(n).iterrows()) or "| （該当なし） | | | | | |"

    rk = s.get("rankings", {}) or {}
    rep = s.get("reproduction", {}) or {}
    fid = rep.get("by_fidelity", {})

    text = f"""# 最終報告（日本語）

生成日時のスナップショット: この文書は `scripts/manuscript/final_report.py` により集計表から自動生成される。
数値はすべて `results/tables/` に由来し、手入力した値はない。

## 1. 検索した論文数

Europe PMC の全文検索（12 クエリ × 6 期間）で {nums['n_hits']} 件を取得し、識別子と正規化タイトルによる統合と
刊行種別の除外ののち {nums['n_search']} 報。取得上限に達した期間の不足件数は補足表 S1 に記録してある。

## 2. 本文を確認した論文数

全文を取得したのは {nums['n_fulltext']} 報。文単位のスクリーニングで {nums['n_screened_flagged']} 報を精読候補とし、
うち {nums['n_triaged']} 報を人手で精読・選別した。

## 3. リーケージの明確な根拠があった論文数

精読した {nums['n_triaged']} 報のうち、適格 {nums['n_eligible']} 報、除外 {nums['n_excluded']} 報、判定不能
{nums['n_uncertain']} 報。研究台帳には根拠を記録した {nums['n_ledger']} 報が登録されている（種候補と特殊事例を含む）。
根拠の水準（E1–E6）と該当文の逐語引用は補足表 S2 にある。

## 4. データを実際に取得できた論文数

ダウンロード・展開・読み込み・ラベル対応づけまで検証できた論文のみを取得成功とした。取得できなかった理由は
補足表 S9 に理由コードで記録してある。主な内訳は、申請が必要 {nums.get('reason_data_request', '0')} 報、
公開データなし {nums.get('reason_data_nonpublic', '0')} 報、生データ欠落 {nums.get('reason_raw_missing', '0')} 報、
ラベル欠落 {nums.get('reason_label_missing', '0')} 報、リンク切れ {nums.get('reason_data_link_dead', '0')} 報。

## 5. 原著を再現できた論文数

組み直して評価まで到達した {nums['n_reanalysed']} 報の忠実度は、著者コードから再現できたもの（F1）が
{fid.get('F1', 0)} 報、本文のみから再現したもの（F2）が {fid.get('F2', 0)} 報、部分的再現（F3）が
{fid.get('F3', 0)} 報。公表値と再現値の対照は補足表 S5。

## 6. リーケージ除去後まで実験できた論文数

{nums['n_reanalysed']} 報。うち代表比較を定義できたのは {len(prim)} 報で、分野は {nums.get('n_fields_rebuilt', '—')} に
わたる。単一工程条件は {nums['n_ablation_rows']} 件（{nums.get('ablation_steps', '—')} 工程名、
{nums.get('ablation_families', '—')} 族）。

## 7. 前処理ごとの性能低下量

各工程だけをリーケージさせた条件 K から、その工程単独の寄与を求めた。指標の族をまたいだ平均はとっていない。
単位は指標のポイント。正の値はリーケージが数値を押し上げていることを意味する。

| 工程 | 指標の族 | 論文数 | 中央値 | 最小 | 最大 |
|---|---|---|---|---|---|
{chr(10).join(sorted(lines_step)) or '| （集計対象なし） | | | | | |'}

## 8. 下流解析ごとの性能低下量

| 下流モデル | 指標の族 | 論文数 | 中央値 |
|---|---|---|---|
{chr(10).join(sorted(lines_model)) or '| （集計対象なし） | | | |'}

## 9. 性能がほとんど変化しなかった事例

あらかじめ定めた不変帯は 2 ポイント。該当は {len(unchanged)} 報。

| 論文 | 分野 | 指標 | A | B | 差（ポイント） |
|---|---|---|---|---|---|
{rows(unchanged)}

## 10. 性能が大幅に低下した事例

5 ポイントを超える変化を示したのは {len(large)} 報。

| 論文 | 分野 | 指標 | A | B | 差（ポイント） |
|---|---|---|---|---|---|
{rows(large)}

## 11. 提案手法と比較手法の順位が逆転した事例

同一データ・同一指標で複数手法を比較している {rk.get('n_papers', 0)} 報、{rk.get('n_comparisons', 0)} 件の比較について、
手法ペア {rk.get('n_pairs', 0)} 組のうち {rk.get('n_pairs_reversed', 0)} 組（{100 * (rk.get('share_pairs_reversed') or 0):.0f}%）で
順序が入れ替わり、最良手法は {rk.get('n_winner_changes', 0)} 件（{100 * (rk.get('share_winner_changes') or 0):.0f}%）で変わった。
詳細は補足表 S8。

## 12. 行列分解とテンソル分解に関する結果

{section('行列分解とテンソル分解')}

## 13. 先行研究に対する新規性

{section('先行研究に対する新規性')}

## 14. 論文化の見込みと投稿先候補

{section('論文化の見込みと投稿先候補')}

## 15. 残された実験と課題

{section('残された実験と課題')}

## 16. 英文・和文 PDF の保存場所

- 英文 PDF: `manuscript/manuscript.pdf`（DOCX: `manuscript/manuscript.docx`）
- 和文 PDF: `manuscript/manuscript_jp.pdf`（DOCX: `manuscript/manuscript_jp.docx`）
- 補足方法: `manuscript/supplementary_methods.pdf`
- 補足表 S1–S10: `manuscript/supplementary/`
- 主要図（PDF とベクター）: `manuscript/figures/fig1.pdf` – `fig6.pdf`
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")


main()
