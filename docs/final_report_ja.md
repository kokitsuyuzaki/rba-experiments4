# 最終報告（日本語）

生成日時のスナップショット: この文書は `scripts/manuscript/final_report.py` により集計表から自動生成される。
数値はすべて `results/tables/` に由来し、手入力した値はない。

## 1. 検索した論文数

Europe PMC の全文検索（12 クエリ × 6 期間）で 36,619 件を取得し、識別子と正規化タイトルによる統合と
刊行種別の除外ののち 18,509 報。取得上限に達した期間の不足件数は補足表 S1 に記録してある。

## 2. 本文を確認した論文数

全文を取得したのは 17,329 報。文単位のスクリーニングで 3,271 報を精読候補とし、
うち 520 報を人手で精読・選別した。

## 3. リーケージの明確な根拠があった論文数

精読した 520 報のうち、適格 103 報、除外 393 報、判定不能
24 報。研究台帳には根拠を記録した 72 報が登録されている（種候補と特殊事例を含む）。
根拠の水準（E1–E6）と該当文の逐語引用は補足表 S2 にある。

## 4. データを実際に取得できた論文数

ダウンロード・展開・読み込み・ラベル対応づけまで検証できた論文のみを取得成功とした。取得できなかった理由は
補足表 S9 に理由コードで記録してある。主な内訳は、申請が必要 86 報、
公開データなし 40 報、生データ欠落 9 報、
ラベル欠落 5 報、リンク切れ 4 報。

## 5. 原著を再現できた論文数

組み直して評価まで到達した 59 報の忠実度は、著者コードから再現できたもの（F1）が
7 報、本文のみから再現したもの（F2）が 18 報、部分的再現（F3）が
33 報。公表値と再現値の対照は補足表 S5。

## 6. リーケージ除去後まで実験できた論文数

59 報。うち代表比較を定義できたのは 58 報で、分野は 18 に
わたる。単一工程条件は 3,518 件（70 工程名、
10 族）。

## 7. 前処理ごとの性能低下量

各工程だけをリーケージさせた条件 K から、その工程単独の寄与を求めた。指標の族をまたいだ平均はとっていない。
単位は指標のポイント。正の値はリーケージが数値を押し上げていることを意味する。

| 工程 | 指標の族 | 論文数 | 中央値 | 最小 | 最大 |
|---|---|---|---|---|---|
| batch correction | accuracy | 11 | +0.04 | -10.62 | +48.35 |
| batch correction | auroc | 11 | +0.19 | -2.85 | +32.39 |
| batch correction | cindex | 1 | -2.21 | -2.89 | -1.52 |
| batch correction | correlation | 1 | +0.00 | +0.00 | +0.00 |
| decomposition | accuracy | 4 | +0.00 | -4.76 | +0.49 |
| decomposition | auroc | 4 | -0.15 | -0.56 | +0.13 |
| discretisation | accuracy | 1 | +0.20 | -0.54 | +0.65 |
| discretisation | auroc | 1 | +0.36 | +0.32 | +0.79 |
| imputation | accuracy | 3 | +0.00 | -2.00 | +0.33 |
| imputation | auroc | 3 | +0.00 | -0.65 | +0.25 |
| model selection | accuracy | 11 | +1.76 | -2.22 | +66.67 |
| model selection | auroc | 11 | +0.50 | -0.28 | +15.16 |
| model selection | cindex | 3 | +6.89 | +0.25 | +8.99 |
| resampling | accuracy | 8 | +1.34 | -1.50 | +30.54 |
| resampling | auroc | 8 | +1.39 | +0.01 | +6.75 |
| scaling | accuracy | 20 | +0.00 | -12.50 | +5.88 |
| scaling | auroc | 19 | -0.01 | -19.38 | +3.10 |
| scaling | cindex | 3 | +0.03 | -0.04 | +0.25 |
| scaling | correlation | 3 | +0.39 | -0.73 | +11.36 |
| supervised selection | accuracy | 14 | +1.00 | -36.84 | +88.89 |
| supervised selection | auroc | 16 | +1.56 | -1.06 | +38.10 |
| supervised selection | cindex | 6 | +2.25 | -0.87 | +12.52 |
| supervised selection | correlation | 1 | +4.46 | +1.15 | +4.84 |
| unsupervised filter | accuracy | 10 | +0.00 | -4.23 | +7.22 |
| unsupervised filter | auroc | 10 | +0.00 | -4.18 | +1.39 |
| unsupervised modules | auroc | 2 | +0.18 | -0.13 | +1.13 |
| unsupervised modules | cindex | 2 | +0.08 | -0.02 | +0.18 |

## 8. 下流解析ごとの性能低下量

| 下流モデル | 指標の族 | 論文数 | 中央値 |
|---|---|---|---|
| ANOVA filter + best of KNN(1-25) / neare | accuracy | 1 | +3.16 |
| ANOVA filter + best of KNN(1-25) / neare | auroc | 1 | +0.84 |
| BLR | accuracy | 1 | -0.80 |
| BLR | auroc | 1 | -0.15 |
| ElasticNet | accuracy | 1 | -2.24 |
| ElasticNet | auroc | 1 | -2.54 |
| ElasticNet-Cox (6% FDR screen) | cindex | 1 | +5.61 |
| GAT on 300 gene nodes | accuracy | 1 | +0.23 |
| GAT on 300 gene nodes | auroc | 1 | +3.07 |
| Gaussian naive Bayes | accuracy | 1 | +12.50 |
| Gaussian naive Bayes | auroc | 1 | -1.56 |
| Gradient Boosting + SMOTE-ENN (secondary | accuracy | 1 | +0.00 |
| Gradient Boosting + SMOTE-ENN (secondary | auroc | 1 | +0.65 |
| Gradient Boosting + SMOTE-ENN | accuracy | 1 | -0.04 |
| Gradient Boosting + SMOTE-ENN | auroc | 1 | +0.41 |
| IRS combination framework | cindex | 1 | +5.97 |
| KNN k=5 on the 40 most significant probe | accuracy | 1 | +0.00 |
| KNN k=5 on the 40 most significant probe | auroc | 1 | +0.52 |
| KNN k=5 on the P<0.01 / 1.5-fold set | accuracy | 1 | +0.00 |
| KNN k=5 on the P<0.01 / 1.5-fold set | auroc | 1 | +0.00 |
| LASSO | accuracy | 1 | -0.60 |
| LASSO | auroc | 1 | -0.42 |
| LASSO-Cox mcrmRNA risk score | auroc | 1 | +1.57 |
| LASSO-Cox mcrmRNA risk score | cindex | 1 | +1.16 |
| LDA on 100 PCs | accuracy | 1 | +0.27 |
| LDA on 100 PCs | auroc | 1 | +0.05 |
| LDA on PC2 loading | accuracy | 1 | +0.00 |
| LDA on PC2 loading | auroc | 1 | +0.00 |
| LDA on the first L PC loadings | accuracy | 1 | +0.00 |
| LDA on the first L PC loadings | auroc | 1 | -0.12 |
| LinearSVC | accuracy | 1 | +0.05 |
| LinearSVC | auroc | 1 | +0.01 |
| PAM shrunken centroid, shrinkage thresho | accuracy | 1 | +0.00 |
| PAM shrunken centroid, shrinkage thresho | auroc | 1 | +0.00 |
| RSF | cindex | 1 | -0.63 |
| RandomForest on RF-selected proteins | accuracy | 1 | +2.06 |
| RandomForest on the 33 non-GSE156063 des | accuracy | 1 | -0.14 |
| RandomForest on the 33 non-GSE156063 des | auroc | 1 | +1.44 |
| RandomForest on the 52 fingerprint genes | accuracy | 1 | +0.62 |
| RandomForest on the 52 fingerprint genes | auroc | 1 | +1.04 |
| RandomForest | accuracy | 1 | +0.27 |
| RandomForest | auroc | 1 | +0.01 |
| RandomForestClassifier(random_state=42)  | accuracy | 1 | +0.24 |
| RandomForestClassifier(random_state=42)  | auroc | 1 | +0.57 |
| RandomForestRegressor on 45 TCA age fact | correlation | 1 | -0.37 |
| SVM (radial) on the LASSO-selected HRGs | accuracy | 1 | +0.24 |
| SVM (radial) on the LASSO-selected HRGs | auroc | 1 | +0.20 |
| SVM(sigmoid) | accuracy | 1 | -0.01 |
| SVM(sigmoid) | auroc | 1 | +0.10 |
| SVM-RFE | accuracy | 1 | -1.25 |
| SVM-RFE | auroc | 1 | -0.29 |
| SVM-SMOTE + random forests | accuracy | 1 | +0.31 |
| SVM-SMOTE + random forests | auroc | 1 | +0.11 |
| SoftVoting | accuracy | 1 | -0.81 |
| SoftVoting | auroc | 1 | -0.25 |
| XGBoost on the top-k features by embedde | accuracy | 1 | -0.20 |
| XGBoost on the top-k features by embedde | auroc | 1 | +0.14 |
| XGBoost | accuracy | 1 | -2.61 |
| XGBoost | auroc | 1 | +0.38 |
| causal-guided ensemble voting classifier | accuracy | 1 | +0.03 |
| causal-guided ensemble voting classifier | auroc | 1 | +0.05 |
| chained decision tree over six time poin | accuracy | 1 | +0.00 |
| chained decision tree over six time poin | auroc | 1 | +1.47 |
| eight-BMRG Cox risk score | auroc | 1 | +0.72 |
| eight-BMRG Cox risk score | cindex | 1 | +0.66 |
| elastic net binomial logistic regression | accuracy | 1 | +1.48 |
| elastic net binomial logistic regression | auroc | 1 | -0.04 |
| elastic net on NAD modification and tran | correlation | 1 | +1.18 |
| elastic-net SGD logistic regression | accuracy | 1 | -0.08 |
| elastic-net SGD logistic regression | auroc | 1 | -0.01 |
| elastic_net_multinomial | accuracy | 1 | +0.29 |
| elastic_net_multinomial | auroc | 1 | -0.08 |
| five-PR-lncRNA Cox risk score | auroc | 1 | +0.55 |
| five-PR-lncRNA Cox risk score | cindex | 1 | +0.18 |
| kNN on the gene signature | accuracy | 1 | +20.98 |
| kNN on the gene signature | auroc | 1 | +15.89 |
| lasso_logistic | accuracy | 1 | -2.97 |
| lasso_logistic | auroc | 1 | -3.21 |
| lasso_risk_score | accuracy | 1 | +0.02 |
| lasso_risk_score | auroc | 1 | +0.00 |
| logistic regression on seven hub genes | accuracy | 1 | +1.35 |
| logistic regression on seven hub genes | auroc | 1 | +1.28 |
| logistic regression on the LASSO feature | accuracy | 1 | +3.35 |
| logistic regression on the LASSO feature | auroc | 1 | +2.10 |
| logistic regression | accuracy | 1 | +3.83 |
| logistic regression | auroc | 1 | -0.04 |
| maximum over the 6 oversamplers x 6 ense | accuracy | 1 | +0.17 |
| maximum over the 6 oversamplers x 6 ense | auroc | 1 | +0.11 |
| radial-kernel SVM on IFN + TNF induced g | accuracy | 1 | +0.18 |
| radial-kernel SVM on IFN + TNF induced g | auroc | 1 | -0.31 |
| random forest | accuracy | 1 | -0.00 |
| random forest | auroc | 1 | +0.00 |
| random_forest_top50 | accuracy | 1 | -2.12 |
| random_forest_top50 | auroc | 1 | -0.72 |
| ridge regression on SVD-ranked genes (M_ | correlation | 1 | +0.00 |
| selector + classifier pair, chosen by AU | accuracy | 1 | -0.02 |
| selector + classifier pair, chosen by AU | auroc | 1 | +0.08 |
| seven-gene VM LASSO-Cox score | cindex | 1 | +0.25 |
| stacking (LR, CB, XGB, RF, ET) | accuracy | 1 | +0.00 |
| stacking (LR, CB, XGB, RF, ET) | auroc | 1 | +0.25 |
| ten_algorithms | accuracy | 1 | +1.35 |
| ten_algorithms | auroc | 1 | +1.37 |

## 9. 性能がほとんど変化しなかった事例

あらかじめ定めた不変帯は 2 ポイント。該当は 29 報。

| 論文 | 分野 | 指標 | A | B | 差（ポイント） |
|---|---|---|---|---|---|
| N0004 | transcriptomics | auroc | 1 | 0.998 | +0.20 |
| N0031 | clinical | accuracy | 0.9019 | 0.9019 | +0.00 |
| N0034 | transcriptomics | accuracy | 0.9286 | 0.9286 | +0.00 |
| N0051 | transcriptomics | auroc_1y | 0.6774 | 0.6834 | -0.60 |
| N0068 | clinical | accuracy | 0.8549 | 0.8524 | +0.24 |
| N0073 | transcriptomics | balanced_accuracy | 0.8293 | 0.8486 | -1.93 |
| N0080 | transcriptomics | cindex | 0.6601 | 0.6454 | +1.47 |
| N0100 | behavioural phenotyping | pearson | 0.9273 | 0.9456 | -1.83 |
| N0110 | transcriptomics | auroc | 0.901 | 0.8949 | +0.61 |
| N0124 | spectroscopy | patient_level_accuracy | 0.9495 | 0.942 | +0.74 |
| N0150 | clinical | accuracy | 0.9805 | 0.9807 | -0.02 |
| N0208 | transcriptomics | auroc | 0.9679 | 0.9616 | +0.63 |

## 10. 性能が大幅に低下した事例

5 ポイントを超える変化を示したのは 11 報。

| 論文 | 分野 | 指標 | A | B | 差（ポイント） |
|---|---|---|---|---|---|
| N0203 | transcriptomics | accuracy | 0.9226 | 0.5781 | +34.45 |
| N0419 | transcriptomics | accuracy | 0.8333 | 0.5833 | +25.00 |
| N0028 | transcriptomics | auroc | 0.8626 | 0.667 | +19.56 |
| P0798 | cheminformatics / QSAR | mcc | 0.8957 | 0.706 | +18.97 |
| N0061 | transcriptomics | accuracy | 1 | 0.8417 | +15.83 |
| N0089 | transcriptomics | auroc_foldmean | 0.6108 | 0.4591 | +15.16 |
| P0040 | transcriptomics / survival prediction | cindex | 0.7346 | 0.6238 | +11.09 |
| N0263 | transcriptomics | cindex | 0.6643 | 0.5603 | +10.41 |
| N0280 | transcriptomics | auc_1y | 0.6938 | 0.6099 | +8.39 |
| N0063 | transcriptomics | auroc | 0.6178 | 0.5469 | +7.09 |
| N0123 | epigenomics | accuracy | 0.9292 | 0.8738 | +5.54 |

## 11. 提案手法と比較手法の順位が逆転した事例

同一データ・同一指標で複数手法を比較している 9 報、0 件の比較について、
手法ペア 27 組のうち 9 組（33%）で
順序が入れ替わり、最良手法は 0 件（0%）で変わった。
詳細は補足表 S8。

## 12. 行列分解とテンソル分解に関する結果

分解手法については、訓練検体から構築した空間に評価検体を置く操作を手法の一部として明示し、実装ごとに検証した。
主成分では訓練行で推定した中心化・尺度・方向をそのまま適用し、非負値行列因子分解では基底を固定して非負最小二乗で
座標を求め、CP 分解と Tucker 分解では検体モード以外の因子とコアを固定して検体モード展開上の最小二乗で座標を求める。
いずれも、訓練行に適用したときに訓練検体自身の座標を返すことを確認した。ランクの選択、成分の有意性検定、群間差の
検定、成分と転帰の相関、区間の選択、分解後の特徴量数の決定は、すべて訓練部分の内側に閉じ込めた。

結果は三つに分かれた。

第一に、分解が検体モードを持ち、外挿が自然に定義できる場合である。この場合の修正は他の工程と同じように扱え、
寄与は単一工程条件で分離できた。GC-MS の Tucker 分解を用いた事例と、主成分を判別特徴量とする事例がこれにあたる。

第二に、公開コードがすでに正しく外挿していた事例である。ある HOSVD 解析では、評価対象の検体を外したサブテンソルで
分解をやり直し、訓練側の位置ベクトルへ射影してから分類器を当てていた。本文の二文は文脈を外せばリーケージと
読めるが、コードが決着をつけた。これは真の陰性対照として記録した。

第三に、修正版そのものが定義できない事例である。あるテンソル解析では、配列がゲノム区間・測定群・組織・反復で
添字づけられており、検体モードが存在しない。分類器が予測するのは配列中のセルを特定する添字の組であり、評価セルの
特徴量はそのセル自身のクラスで選ばれるモード因子の要素の積である。したがって要素を選ぶこと自体がラベルを知ることに
等しく、セルを除けば配列の矩形性が壊れる。さらに組織モードは水準が二つであるため、その因子は 2×2 の直交行列となり
正負の要素を一つずつ持つ一方、他のモードの主因子は符号が揃う。判別特徴量の符号は構成上そのまま組織ラベルである。
この性質は同形状の雑音テンソルでも再現し、論文自身の公表表でも、一個抜き交差検証の誤りがすべて測定群の方向にあり、
二つの組織を入れ替えても結果が厳密に不変であることとして現れている。本研究はこれを、別の手法に置き換えるのではなく
構造的な結果として報告し、定量的な集計からは除外した。

## 13. 先行研究に対する新規性

機構そのもの、分類、蔓延度、順位逆転のいずれも既知である。遺伝子選択を交差検証の前に行う偏りは 20 年以上前に
示されており、神経画像の循環解析、入れ子交差検証、教師なし前処理の偏り、応用機械学習全般のリーケージ調査として
繰り返し再発見されてきた。近年では、放射線特徴量の 50 データセットに対して全データ処理と入れ子交差検証を比較した
研究と、薬剤応答予測 32 手法のコードを精査した研究があり、いずれも本研究より規模が大きい。したがって「世界初」と
書いてはならないし、書いていない。

本研究の寄与は設計にある。すなわち、原著を原著自身の公開データから先に再現し、そのうえで工程を一つずつ修正して、
各論文自身の指標で差を測る点である。A と B は検体・分割・乱数種・アルゴリズム・探索空間・探索予算・評価指標を
共有するため、差は処理順序だけに帰属する。先行研究の多くは、異なるデータや標準化した評価の上で全データ処理と
入れ子交差検証を比べており、公表された主張そのものがどうなるかは問うていない。加えて、修正版が定義できない
構造的事例と、修正が数値を押し上げる事例の双方を同じ基準で報告している点が、低下のみを数える従来の整理と異なる。

なお、本研究の自動検索は先行研究の大半を取り逃がしており、先行研究の整理は人手で組み立て直した。このこと自体が、
スクリーニングに基づく新規性の主張への戒めとして限界に記載してある。

## 14. 論文化の見込みと投稿先候補

中間報告の段階で、英文・和文の本文、主要図 6 点、補足表 S1–S11、補足方法が揃っており、数値は集計表から自動挿入
されて両言語間の整合が機械的に検査されている。投稿に足りないのは論文数であって体裁ではない。

投稿先の候補は、方法論と文献監査の双方を扱う誌として Genome Biology、PLOS Computational Biology、
Briefings in Bioinformatics、Patterns を想定している。確定はしていない。査読で最も問われるのは、対象論文が
入手可能性で選ばれており文献全体の比率を推定できない点であり、本文の限界と考察で明示的に扱っている。
第二に問われるのは症例数であり、これは監査を継続して解消する。

## 15. 残された実験と課題

1. 適格と判定した論文のうち未着手のものを `literature/implementation_queue.tsv` の順に組み直すこと。
2. 原著結論の維持・弱化・逆転の判定を、結果を見る前に定めた基準で全論文に適用すること（図 5d は未完）。
3. シミュレーションを所定の反復回数で完走させ、補足図に反映すること。
4. 関連の推定（検体数、特徴量数、選択割合、経路数）は論文数が 10 報に満たない項目があり、現時点では暫定である。
5. 公開データセットを共有する論文のクラスタブートストラップは実装済みだが、共有の実態が増えたら再検討が必要である。
6. Cold Reader と Verifier の指摘のうち、図の体裁と数値の分母に関するものは反映済み。残りは `docs/review/` に
   未解決として記録する。

## 16. 英文・和文 PDF の保存場所

- 英文 PDF: `manuscript/manuscript.pdf`（DOCX: `manuscript/manuscript.docx`）
- 和文 PDF: `manuscript/manuscript_jp.pdf`（DOCX: `manuscript/manuscript_jp.docx`）
- 補足方法: `manuscript/supplementary_methods.pdf`
- 補足表 S1–S11: `manuscript/supplementary/`
- 主要図（PDF とベクター）: `manuscript/figures/fig1.pdf` – `fig6.pdf`
