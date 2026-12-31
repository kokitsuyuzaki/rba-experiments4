# RBA4 — Retrospective Benchmark Audit of Data Leakage in Life Science Machine Learning

生命科学分野の機械学習論文において、交差検証（CV）より前に全データを用いて前処理、特徴選択、次元圧縮などを行うことが、予測性能の過大評価にどの程度寄与しているかを、既発表論文の大規模再解析によって明らかにする。

リポジトリ名は rba-experiments4 とする。

この指示書だけをもとに、文献検索、データ取得、原著再現、リーケージ除去、統計解析、図表作成、論文執筆、独立検証まで実行すること。

研究計画の提示や少数のPoCで終了せず、実際に論文化できるところまで自律的に進めること。

================================================================
1. 研究目的
================================================================

本研究はRetrospective Benchmark Audit（RBA）シリーズの第4弾である。

既発表論文のベンチマークを可能な限り忠実に再現し、評価設計の特定の問題を修正したときに、原著の性能値や結論がどの程度変わるかを定量化する。

今回の中心的な問題は以下である。

【原著で見られる処理順】

全データ
→ 前処理
→ 特徴選択
→ 次元圧縮
→ Cross-validation
→ 分類・回帰
→ 性能評価

【修正後の処理順】

全データ
→ Cross-validationによる分割
→ 訓練データだけで前処理を学習
→ 訓練データだけで特徴選択
→ 訓練データだけで次元圧縮を学習
→ 訓練データだけで予測モデルを学習
→ 固定した変換をテストデータに適用
→ 未知データで性能評価

以下のResearch Questionsに答える。

RQ1.
全データでの前処理を訓練データ内に移すと、予測性能はどれくらい変化するか。

RQ2.
どの種類の前処理で影響が大きいか。

RQ3.
教師あり特徴選択と教師なし次元圧縮では影響が異なるか。

RQ4.
標本数、特徴量数、p/n比、選択特徴数、モデルの複雑さは影響の大きさと関連するか。

RQ5.
リーケージを除去すると、原著提案手法と既存手法の優劣は逆転するか。

RQ6.
原著が報告した高精度や生物学的・臨床的有用性に関する主張はどの程度維持されるか。

RQ7.
複数のリーケージ経路が存在する場合、どの工程の寄与が大きいか。

性能が低下することを前提にしない。
低下、変化なし、改善のすべてを同じ基準で報告する。

================================================================
2. 研究規模
================================================================

目標は以下とする。

・文献検索　重複除去後1,000報以上
・本文の詳細確認　200報以上、必要に応じて追加
・原著手順と修正手順の対応比較　異なる論文約100報

100データセットや100個のモデルではなく、100報の論文を目標とする。

同じ論文に複数のデータセットや分類器が含まれている場合も、論文数としては1報と数える。

一方、実験単位では可能な限り複数のデータセットや比較手法を再現する。

過去の予備調査では以下の候補が得られている。

・検索候補　1,596報
・個別確認　200報
・目的変数を参照した処理　69報
・全データで入力を処理　31報
・分割前の再標本化　12報
・上記の主候補合計　112報

これらは予備調査の数字である。
今回の検索・再判定によって独立に確認し、原稿には実際に再確認できた数字を用いる。

================================================================
3. 最重要の選定方針
================================================================

データがすぐ手に入る論文から実験すること。

以下の順に優先する。

Priority 1
・公開データがダウンロード可能
・公開コードがある
・前処理前の入力と正解ラベルが揃う
・計算量が現実的

Priority 2
・公開データがダウンロード可能
・コードはないが方法記載から再実装可能

Priority 3
・公開先は不明だが、既存の公共データベースに由来する

Priority 4
・データ利用申請や著者への問い合わせが必要

Priority 5
・非公開データ
・再現に必要な情報が著しく不足

Priority 4と5は記録して保留し、別の論文に進むこと。

申請や著者への問い合わせで作業を停止しない。
公開された代替の配布先があれば確認する。

ただし、同じ疾患の別データセットを使った実験は原著の再現成功として扱わない。

取得可能性は実際にダウンロード、展開、読み込み、ラベル照合を行って判断する。

GitHubやデータベースへのリンクが存在するだけでは取得成功と判定しない。

特に、特徴選択後の行列しか手に入らない場合は、特徴選択リーケージの除去を検証できないことに注意する。

================================================================
4. 初期候補論文112報
================================================================

以下のDOIを最初に機械可読なTSVに変換すること。

これらはリーケージの疑いがある予備候補であり、誤りが確定した論文のリストではない。

DOIから原著、Supplementary Materials、データ公開情報、コード、訂正記事を取得して再判定する。

------------------------------------------------
4.1 既に予備再解析を行った1報
------------------------------------------------

P1291 10.3390/genes8100243

------------------------------------------------
4.2 公開データ・コードの入手先候補がある37報
------------------------------------------------

以下を最優先で調査、取得、実行する。

P1221 10.1016/j.acax.2019.100005
P0783 10.1038/s41746-026-02413-y
P1365 10.1186/s13321-025-01066-5
P0321 10.3390/metabo16070516
P0040 10.1186/s12920-026-02418-2
P0798 10.17179/excli2022-5602
P0849 10.1038/s41598-025-26583-z
P1287 10.3390/ijms17050696
P1008 10.1080/20008066.2025.2594266
P0181 10.1093/bioinformatics/btag873
P0291 10.3390/ijms27188315
W2102 10.1038/s41598-026-67949-1
P0068 10.1093/bioadv/vbag213
P0503 10.1177/25424823261449503
P0855 10.1371/journal.pone.0336764
P0085 10.3390/diagnostics16203413
P0315 10.3389/fped.2026.1853322
P0441 10.1093/nar/gks771
P0172 10.3390/brainsci16020181
P0217 10.3390/biomedicines14081708
P0417 10.1186/s12859-019-2942-y
W2208 10.1371/journal.pone.0011900
P0743 10.3390/ijms272310726
P0047 10.1016/j.bbrep.2026.102683
P0108 10.3389/fonc.2026.1951823
P0008 10.3389/fnut.2026.1933838
P0174 10.1038/s41598-026-66914-2
P0958 10.3390/bioengineering13040475
P0336 10.3389/fmicb.2026.1824965
P0337 10.1186/s12967-026-08138-6
W2006 10.1038/s41598-026-59906-9
P0740 10.1002/tpg2.70254
P0725 10.1098/rsos.170058
P0934 10.21873/cgp.20589
P0345 10.1186/s12935-026-04370-8
P0493 10.1093/bioinformatics/btag585
P0501 10.3389/fnagi.2026.1981076

公開コードの調査先として以下も利用する。

P1221 https://github.com/kkpsiren/vesi
P1365 https://github.com/srijitseal/PKSmart
P0798 https://github.com/tlerksuthirat/data_driven_PARP1
P0181 https://github.com/zppaper/PathDUET
P0068 https://github.com/kangk1204/MLHeatmap
P0503 https://github.com/martinsria7/Alzheimers-Environment-Analysis
P0085 https://github.com/SibelKervanci/nsclc-driver-mutation-classification
P0172 https://github.com/TalhaImtiaz/SVC-and-ComBat-Scripts
P0417 https://github.com/bips-hb/blockForest
P0108 https://github.com/chenlei1982/PDAC
P0493 https://github.com/netrias/ReadinessClassification

------------------------------------------------
4.3 入手可能性が未確認の27報
------------------------------------------------

P0053 10.1093/g3journal/jkag124
P0745 10.3390/ani16193098
P0354 10.1088/1361-6560/abfa34
P1056 10.1016/j.invent.2025.100879
P1052 10.3389/fpsyg.2026.1654996
P0259 10.1167/tvst.15.8.26
P1045 10.3389/fimmu.2026.1889452
P1080 10.1371/journal.pmed.1004889
P0664 10.3389/fendo.2026.1890712
P0365 10.3390/tropicalmed8030157
P1072 10.1016/j.invent.2024.100773
P0398 10.3390/mps3040077
P0273 10.3389/fpls.2026.1935881
P0302 10.7555/JBR.39.20250294
P0124 10.1038/s41598-026-57746-1
P0527 10.3389/fimmu.2026.1985840
P1339 10.1371/journal.pone.0320921
P0013 10.3389/fneur.2026.1954414
P0523 10.3390/biomedicines14030663
P0735 10.3390/foods15173139
P1030 10.2147/IJGM.S250334
P0799 10.3389/fvets.2021.620327
P0078 10.1556/2006.2026.00060
P0075 10.3389/fmed.2026.1930976
P0576 10.1371/journal.pone.0262098
P1510 10.1007/s00330-020-06991-7
W2206 10.29313/gmhc.v11i3.12119

------------------------------------------------
4.4 申請・利用条件等の確認が必要な42報
------------------------------------------------

P0281 10.1016/j.euros.2026.11.001
P1050 10.3390/ani16223648
P0776 10.1186/s12916-026-04919-4
W2205 10.1186/s41100-026-00702-6
P0203 10.1038/s41598-025-32776-3
P0257 10.3390/metabo16080589
P0524 10.1016/j.heliyon.2024.e41404
P0402 10.1016/j.ebiom.2022.104243
P0155 10.3390/diagnostics16132078
P0911 10.1093/ageing/afaf156
P0030 10.1186/s41747-026-00766-3
P0102 10.1136/bmjhci-2025-101874
P0122 10.1186/s12887-026-06891-7
P0079 10.3390/molecules31040750
P0516 10.2196/86025
P0256 10.1038/s43856-026-01417-9
P0804 10.1038/s41537-021-00162-3
P1040 10.3390/bioengineering13040434
P0926 10.1097/MD.0000000000046828
P0304 10.3389/fcvm.2026.1805304
P1560 10.1038/s41598-024-81652-z
W2013 10.1038/s41598-026-80627-6
W2012 10.1002/cem.70091
P0483 10.3390/jcdd13110552
P0824 10.1186/s12911-026-03827-0
P0033 10.1016/j.isci.2026.116269
P0032 10.3390/bioengineering13111346
P0957 10.2147/IJGM.S595659
P0947 10.2147/RMHP.S535933
P0854 10.3389/fonc.2026.1910803
P0388 10.1038/s44220-024-00259-5
P0272 10.3390/brainsci16080834
P0833 10.1186/s12885-026-17332-0
P0045 10.3390/biomedicines14102188
P0127 10.2147/DDDT.S655367
P0091 10.1016/j.ejro.2026.100828
P0241 10.3390/diagnostics16223759
P0286 10.3389/ftox.2026.1989281
P0326 10.1186/s12880-026-02537-3
P0456 10.3389/fnagi.2026.1816733
P0541 10.3390/ijms262311688
P1042 10.21037/acs-2026-0350

------------------------------------------------
4.5 非公開・一部非公開の可能性がある5報
------------------------------------------------

P0092 10.3390/jcm15176822
P0145 10.3389/fonc.2026.1955800
P0314 10.3390/metabo15030204
P0320 10.3390/proteomes13030035
P0905 10.1002/acm2.70225

================================================================
5. 文献検索の再構築と候補補充
================================================================

上記112報だけでは100報の再解析を達成できない可能性が高い。

データ取得と並行して文献検索を実行し、候補を継続的に補充すること。

Europe PMC REST APIを中心に、PubMed、PMC、OpenAlex、Crossref、出版社サイトを利用する。

Europe PMCの検索API

https://www.ebi.ac.uk/europepmc/webservices/rest/search

全文XML取得

https://www.ebi.ac.uk/europepmc/webservices/rest/{PMCID}/fullTextXML

APIの現行仕様は実行時に公式ドキュメントで確認する。

検索はタイトル・抄録だけでなく、Methods、Results、Figure legends、Supplementary Methodsなどの全文を対象とする。

検索式の例を以下に示す。

Query 1

("before cross-validation"
 OR "prior to cross-validation"
 OR "outside cross-validation"
 OR "outside the cross-validation loop")
AND
("feature selection"
 OR "variable selection"
 OR "gene selection"
 OR "feature extraction")

Query 2

("feature selection was performed on the entire"
 OR "feature selection was performed on the full"
 OR "features were selected using the entire"
 OR "selected on the full dataset"
 OR "selected on the entire dataset")
AND
("cross-validation" OR LOOCV)

Query 3

("PCA was performed on the entire"
 OR "PCA was applied to the entire"
 OR "PCA on the entire dataset"
 OR "PCA was performed on the full"
 OR "PCA was performed on all samples"
 OR "PCA was fitted on the full")
AND
("cross-validation" OR LOOCV)

Query 4

("before cross-validation"
 OR "prior to cross-validation"
 OR "outside the cross-validation"
 OR "prior to data splitting"
 OR "before data splitting")
AND
(PCA
 OR "principal component analysis"
 OR "dimensionality reduction"
 OR autoencoder
 OR "matrix factorization"
 OR "tensor decomposition"
 OR "independent component analysis")

Query 5

("before cross-validation"
 OR "prior to cross-validation"
 OR "prior to splitting"
 OR "before splitting"
 OR "before the train-test split"
 OR "before data splitting")
AND
(SMOTE OR oversampling OR augmentation)
AND "cross-validation"

Query 6

("before cross-validation"
 OR "prior to cross-validation"
 OR "outside the cross-validation loop"
 OR "prior to data splitting"
 OR "before data splitting")
AND
(imputation
 OR standardization
 OR normalization
 OR normalisation
 OR harmonization
 OR ComBat)

Query 7

("tensor decomposition"
 OR "tensor factorization"
 OR "higher-order singular value decomposition"
 OR HOSVD
 OR "Tucker decomposition"
 OR PARAFAC)
AND
("leave-one-out cross-validation"
 OR "k-fold cross-validation"
 OR "fold cross-validation")
AND
(classification OR prediction)

Query 8

("non-negative matrix factorization"
 OR "nonnegative matrix factorization"
 OR NMF
 OR "singular value decomposition"
 OR "matrix decomposition"
 OR "matrix factorization")
AND
("cross-validation" OR LOOCV)
AND
(classification OR prediction)

Query 9

("differentially expressed genes"
 OR "differential expression"
 OR "univariate analysis"
 OR "univariate Cox"
 OR "significant features")
AND
("cross-validation" OR LOOCV)
AND
("machine learning" OR classifier OR prediction)
AND
(GEO OR TCGA OR GitHub)

Query 10

("feature selection" OR PCA OR normalization OR SMOTE)
AND
("entire cohort" OR "whole dataset" OR "all subjects")
AND
("cross-validation" OR LOOCV)
AND
(GitHub OR Zenodo OR Figshare OR Dryad)

検索語を適宜追加すること。

全体で処理したことを明記していない論文についても、全データから得た固定の特徴集合をCVで使用していることがMethodsやFigureから明確に分かる場合は候補に含める。

以下の条件を適宜使用する。

OPEN_ACCESS:Y
IN_PMC:Y
FIRST_PDATE:[1900-01-01 TO 2026-12-31]

レビュー、Editorial、Letter、Commentなどは原著再解析の対象から除外する。

2000年代、2010年代、2020年代の各年代を含める。

最近の論文に偏らないよう年代別検索を行う。
ページ送りを実装し、検索上限による取りこぼしを記録する。

DOI、PMID、PMCID、正規化タイトルで重複除去する。

検索式、日時、ヒット件数、取得件数、全文取得件数、除外理由を記録する。

1,000報に達した時点で100報の再解析候補が不足していれば、2,000報、3,000報と検索を拡大してよい。

著者名による検索や選定は行わない。
田口義弘氏を含む行列分解・テンソル分解研究も、他の研究と同じ基準で扱う。

================================================================
6. 対象分野と実験の多様性
================================================================

生命科学全般を対象とする。

・Bulk RNA-seq
・Microarray
・Single-cell RNA-seq
・Spatial transcriptomics
・Proteomics
・Metabolomics
・Epigenomics
・DNA methylation
・Genomics
・Microbiome
・Multi-omics
・Medical imaging
・Radiomics
・MRI、fMRI
・EEG、ECG
・Clinical data
・Drug discovery
・Molecular descriptors
・Bioinformatics sequence classification
・Plant science
・Agriculture
・Animal science
・Ecology
・Neuroscience
・Psychiatry
・Epidemiology
・その他の生命科学データ

前処理について以下を網羅するよう努める。

・Standardization
・Min-max scaling
・Quantile normalization
・Missing value imputation
・KNN imputation
・Batch effect correction
・ComBat
・Variance filtering
・Differential expression analysis
・t-test
・ANOVA
・Wilcoxon test
・Correlation screening
・Univariate Cox regression
・LASSOによる特徴選択
・Recursive feature elimination
・Boruta
・ReliefF
・Mutual information
・PCA
・SVD
・ICA
・NMF
・PLS
・CP decomposition
・Tucker decomposition
・HOSVD
・Tensor-train decomposition
・Autoencoder
・UMAPなどの表現学習
・SMOTE
・ADASYN
・Random oversampling
・Data augmentation

下流解析について以下を網羅するよう努める。

・Logistic regression
・Linear regression
・LDA
・QDA
・SVM
・Random Forest
・XGBoost
・LightGBM
・k-NN
・Naive Bayes
・Elastic Net
・Cox regression
・Random Survival Forest
・Neural network
・Deep learning
・その他の分類・回帰・生存時間解析

前処理×下流解析の組み合わせを可能な限り多様化する。

同じ組み合わせばかりで100報を埋めない。

論文選定時に以下を使用する。

1. データ取得可能性
2. リーケージの根拠の明確さ
3. 未充足の前処理×下流解析の組み合わせ
4. 分野の多様性
5. 計算可能性

性能低下の大きさは選定基準に含めない。

選定アルゴリズムと実際の選定理由を保存する。

================================================================
7. リーケージの分類と適格性判定
================================================================

論文単位で以下の分類を行う。複数該当を許す。

L1. Supervised feature selection leakage

全データの目的変数を用いて特徴選択した後にCVを実行。

L2. Unsupervised preprocessing leakage

全データの分布を用いて標準化、補完、分散フィルタなどを実行。

L3. Representation learning leakage

全データでPCA、NMF、テンソル分解、Autoencoderなどを学習。

L4. Component selection leakage

全データの群間差、相関、目的変数との関連を使って成分を選択。

L5. Resampling leakage

CV前にSMOTE、複製、データ拡張などを実行。

L6. Hyperparameter selection leakage

評価用CVの結果を用いて特徴数、ランク、モデル、ハイパーパラメータを選択し、同じCV成績を報告。

L7. Combined leakage

複数の経路が同時に存在。

別途、患者・ドナー・施設・反復測定・時系列の分割不備も記録する。
これらの影響は今回の前処理リーケージと分けて評価する。

各論文について以下の証拠レベルを記録する。

E1. 本文に全データを使ったことが明記され、対象のCVとの対応も明確
E2. 本文、数式、図表から処理順が一意に確定
E3. 本文の解釈が曖昧だが公開コードで確認
E4. 疑いはあるが確定できない
E5. 適切な処理を確認
E6. 評価目的が異なるため対象外

本文から明らかな問題がある論文の一覧はE1とE2を中心に作る。
コードから判明したE3は別集計する。

以下の事例を誤ってリーケージ認定しない。

・検体単位で完結する固定変換
・独立した外部データで学習済みの変換
・可視化専用のPCAやUMAP
・予測性能の評価に使っていない探索的解析
・訓練集合内で完結する特徴選択
・外部テストデータが完全に独立している評価
・Transductive learningを明示的に目的とする解析

教師なし前処理でテスト入力を使用した場合に、必ず性能が過大評価されるとは限らない。

帰納的予測とtransductiveな設定を区別し、どの情報がテスト側から訓練側へ入ったかを具体的に記録する。

論文のMethodsで前処理の説明がCVの説明より先に書かれているだけでは、リーケージと断定しない。

本文とコードが矛盾する場合は、両方の証拠を示し、公表結果に対応する版を特定できるまで保留する。

================================================================
8. 原著ごとの再解析設計
================================================================

各論文で以下の条件を構築する。

P. Published

論文に記載された性能値。

A0. Original reproduction

原著コード、原著環境、原著分割を可能な限り忠実に再現した性能。

A. Leaky pipeline

原著の処理順を維持し、Bと共通の外側分割で実行。

B. Leakage-free pipeline

全工程の学習を訓練集合内に移して実行。

C. Partial correction

リーケージ経路を一つずつ修正するアブレーション実験。

D. Simple baseline

必要に応じて単純な分類器、回帰器、特徴選択なしのモデルを追加。

主比較はAとBとする。

PとA0の差は原著再現性の問題。
A0とAの差は分割や比較条件の変更による影響。
AとBの差が今回の主要な評価対象。

原著報告値PからBを直接引いた値を、リーケージ除去の効果として扱わない。

AとBでは以下を可能な限り統一する。

・サンプル
・データセット
・外側fold
・ランダムシード
・予測アルゴリズム
・ハイパーパラメータ候補
・探索予算
・評価指標
・評価対象

原著に特徴数やモデル選択がある場合は、BではNested CVを使用する。

外側CVの各訓練集合内で内側CVを行い、内側CVの各訓練部分から前処理も再学習する。

ハイパーパラメータが事前固定されている場合は、不要なNested CVを追加しない。

複数の問題が同時に存在する場合は、可能な限り以下を比較する。

・原著手順
・特徴選択だけ修正
・次元圧縮だけ修正
・標準化や補完だけ修正
・モデル選択だけ修正
・全工程修正

工程間の交互作用も評価する。
個別の効果を単純加算して全体の効果とみなさない。

================================================================
9. 行列分解・テンソル分解に関する注意事項
================================================================

この研究における重要な対象の一つである。

PCAやテンソル分解を単にfoldごとに実行するだけでは不十分。

未知サンプルを、訓練データだけから得られた表現空間にどう射影するかを明示すること。

【PCA・SVD】

訓練データから中心化、スケーリング、主成分方向を推定する。
テストデータには固定した変換を適用する。
行と列の向き、標本スコアとロードingsの定義を原著と照合する。

【NMF】

訓練データで基底行列を推定する。
基底を固定し、未知サンプルの係数だけをNNLSなどで推定する。
原著の目的関数や制約と整合させる。

【CP decomposition】

訓練テンソルから非標本モードの因子行列を推定する。
それらを固定し、未知サンプルの因子を最小二乗法などで推定する。

【Tucker decomposition・HOSVD】

訓練テンソルから非標本モードの因子行列とコアテンソルを推定する。
未知サンプルについて固定した基底への射影を行う。
必要に応じてコアテンソルの標本モード展開を用い、未知サンプルの座標を最小二乗法で求める。

いずれの場合も、原著と同じ表現を回復できるか、既知の訓練サンプルを用いて検証する。

以下の要素も訓練データ内に閉じること。

・分解ランクの選定
・有意成分の選択
・群間差検定
・特徴量の選択
・成分と目的変数の相関
・区間選択
・テンソル構築に必要な推定処理
・分解後の特徴数の決定

テンソルの構築自体にテストサンプルの正解ラベルが必要な手法では、未知サンプル予測がそもそも定義できるかを検討する。

正当なout-of-sample extensionが定義できない場合、無理に代替法を導入して原著の修正版として扱わない。

その場合は構造上の問題として独立に報告する。

================================================================
10. 最初に実行する実データ実験
================================================================

------------------------------------------------
Experiment 1. ALS発現データ
------------------------------------------------

DOI
10.3390/genes8100243

原著
https://pmc.ncbi.nlm.nih.gov/articles/PMC5664093/

データ
E-MEXP-3260

https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MEXP-3260

CHPファイルの取得先候補

https://ftp.ebi.ac.uk/biostudies/fire/E-MEXP-/260/E-MEXP-3260/Files/

01a.CHPから19a.CHPまでの19ファイルを取得する。
取得先変更時はEBIの公式メタデータから再解決する。

原著およびデータメタデータで確認したうえで以下を再実装する。

・01a～10aは対照
・11a～19aはALS
・対照10例、ALS9例
・22,283プローブ
・MAS 5.0のCHP Signalを使用
・各検体内で平均0、標本標準偏差1に標準化
・プローブ×サンプル行列をSVD
・第2主成分の群間差を評価
・対応する遺伝子側特異ベクトルからプローブを選択
・選択プローブでPCAを再実行
・LDAとLOOCVで分類

原著のプローブ選択については、左特異ベクトルの各要素をその標本標準偏差で割って二乗し、自由度1のカイ二乗分布の上側確率を計算する。
BH補正後0.01未満を採用する。

以下の6条件を比較する。

1. published
全データでプローブ選択、全データで判別用PCA、全体の事前確率。

2. global
全データでプローブ選択、全データで判別用PCA、訓練データの事前確率。

3. global_select
全データでプローブ選択、訓練データで判別用PCA。

4. train_fixed
訓練データでプローブ選択、訓練データで判別用PCA、PC2固定。

5. train_select
訓練データでプローブ選択用PCを再選択、判別用PCはPC2固定。

6. train_both
両方のPCAについて訓練データ内でPCを再選択。

PCの再選択には候補PCごとの両側Welch検定を使用し、最小p値の成分を選ぶ。

この規則は監査側の再実装上の仮定であり、原著の完全な成分選択規則が明示されているわけではない。

過去の予備実験では以下の結果が得られている。

・全データで選択されたプローブ数　101
・訓練データ内で選択されたプローブ数　85～115
・原著相当の正解数　18/19
・訓練内で全工程を実行した正解数　18/19
・Accuracy　94.74%
・Accuracyの変化　0.00 percentage points

この実験を独立に再実装し、予備実験との一致を確認する。

一致しない場合は上流工程から途中値を比較する。
既知の数値に合うように恣意的に設定を変更してはいけない。

この論文は、リーケージに該当する処理を修正してもAccuracyが変化しない可能性を示す重要な例である。

確率予測、AUROC、選択特徴の安定性についても確認する。

------------------------------------------------
Experiment 2. GC-MSとTucker decomposition
------------------------------------------------

DOI
10.1016/j.acax.2019.100005

GitHub
https://github.com/kkpsiren/vesi

関連データ
MTBLS71
MTBLS288

予備調査ではwine_dataset.ipynbのセル38付近で、全試料のTucker分解から試料因子を取得し、その後にLOOCVを実行している可能性が確認されている。

公開コードの版と原著との対応を確認する。

chroms2に含まれるCDFファイル39件について、原著のサンプル構成、正解ラベル、測定数と照合する。

以下を比較する。

・全試料でTucker分解した後にXGBoostでLOOCV
・各訓練集合でTucker分解し、保留試料を射影
・区間選択やランク選択も含めて全工程を訓練内に移す

ワイン以外のデータセットも取得可能なら同様に実行する。

------------------------------------------------
Experiment 3以降の優先候補
------------------------------------------------

P0783
ランニング障害予測、Relief系特徴選択

P1365
分子記述子、標準化、Random Forest回帰

P0321
分光・代謝物・タンパク質データ

P0040
小児髄芽腫、遺伝子選択、生存時間解析

P0798
薬理、分子フィンガープリント

P0849
糖尿病分類、SMOTE-ENN

P1287
miRNA・mRNA、PCA、LDA

P1008
精神医学、欠損値補完と再標本化

P0172
fMRI、ComBat、SVM

P0417
がんマルチオミクス、生存時間解析

P0291
水産育種

P0740
植物育種

以上は優先確認候補である。
原著とデータの実査結果に従って採否を決める。

------------------------------------------------
追加の重要な判定事例
------------------------------------------------

10.3390/genes11121493

HOSVDによる特徴選択と再分解後のLOOCV。
測定種や組織がテンソルの軸であり、目的変数の一部でもある可能性がある。
正解を使わずに未知試料を射影できるか確認する。

10.1016/j.nicl.2021.102765

原著本文のComBatの説明と公開コードで、処理順が異なる可能性がある。
公表値の生成に使用された版を確認するまで保留する。

10.1016/j.celrep.2021.108927

患者を除いた部分テンソルについて分解を再実行している可能性がある。
適切に分割したテンソル分解の陰性対照候補として確認する。

================================================================
11. シミュレーション実験
================================================================

実データの再解析と並行して、リーケージの影響がどのような条件で大きくなるかを理解するためのシミュレーションを行う。

まず小規模なデバッグ用データを用意する。

Positive control

・高次元のランダム特徴行列
・特徴と独立なランダムラベル
・全データでt-testによる特徴選択
・選択後にCVで分類

Negative control

・同一データ
・各訓練集合内で特徴選択
・同一のCV分割で分類

追加条件

・特徴選択なし
・事前固定した特徴集合
・全データPCA
・訓練データPCA
・全データ標準化
・訓練データ標準化
・全データNMF
・訓練データNMF
・全データSMOTE
・訓練データSMOTE

検討するパラメータの例

n = 20, 50, 100, 200, 500
p = 100, 1000, 10000
signal strength = null, weak, medium, strong
class balance = 50:50, 80:20, 95:5
feature correlation = low, medium, high
selected features = 5, 10, 50, 100

実行可能な組み合わせを選び、初期は少数反復で動作を確認し、その後100反復程度を目安に十分なモンテカルロ精度を確保する。

クラス数や特徴量数の制約から成立しない設定は除外する。

すべての組み合わせの総当たりで計算資源を浪費しない。
実データ100報の再解析を優先する。

シミュレーションだけで本研究の主張を成立させない。

================================================================
12. 評価指標と統計解析
================================================================

原著が使用した評価指標を優先する。

分類

・Accuracy
・Balanced Accuracy
・AUROC
・AUPRC
・F1
・MCC
・Sensitivity
・Specificity
・Log loss
・Brier score

回帰

・RMSE
・MAE
・R2
・Pearson correlation
・Spearman correlation

生存時間解析

・C-index
・Time-dependent AUC
・Integrated Brier Score

原著に記載されていない指標を追加する場合は、副次的解析として区別する。

高いほどよい指標では、

Delta = Score_A - Score_B

低いほどよい誤差指標では、

Delta = Error_B - Error_A

とする。

Deltaが正なら修正後の性能低下を意味する。

以下を集計する。

・原著報告性能
・原著再現性能
・リーケージ除去後の性能
・絶対差
・相対差が意味を持つ場合の相対差
・中央値
・四分位範囲
・95%信頼区間
・性能低下した論文の割合
・実質的に変化しなかった論文の割合
・性能が改善した論文の割合

Accuracyなどはpercentage pointsで報告する。

AUROC、Accuracy、RMSE、C-indexなどをそのまま平均しない。
指標別に集計する。

実質的に変化しない範囲は事前に定義する。
必要に応じ、1、2、5 percentage pointsなど複数の閾値について感度分析を行う。

主要解析では論文ごとの代表的な評価対象を事前の規則で選定する。

複数の分類器、データセット、fold、seedを独立した論文とみなしてサンプル数を水増ししない。

論文単位のcluster bootstrapを使用する。
同一の公共データセットを使用した複数の論文について、依存性を考慮した感度分析を行う。

実データ数が十分なら以下の変数との関連を調べる。

・log(n)
・log(p)
・log(p/n)
・選択特徴割合
・分解ランク
・クラス不均衡
・リーケージの種類
・下流予測モデル
・研究分野
・出版年

必要に応じて階層モデルや混合効果モデルを使用する。
少数の論文に対して過剰な説明変数を投入しない。

LOOCVのAUROCは、全保留サンプルのOOF予測を集約して計算する。

================================================================
13. 原著の結論が変わるかの評価
================================================================

本研究では性能の絶対的な変化だけでなく、原著結論の頑健性を評価する。

原著で提案手法が複数の既存手法と比較されている場合、可能な限り比較対象も再実装する。

全手法に公平な分割条件を適用する。

以下を調べる。

・修正前後で最良の手法が入れ替わるか
・提案手法の優位幅が縮小するか
・単純なベースラインとの差が消失するか
・チャンスレベルとの差が維持されるか
・バイオマーカーの選択結果が安定しているか
・選択特徴集合のJaccard index
・選択された潜在成分の安定性
・原著の主要な結論が維持されるか

原著の結論を以下に分類する。

1. Maintained
2. Attenuated
3. Reversed
4. Inconclusive
5. Not assessable

判定基準は実験結果を見る前に定義する。

予測性能が低下したことだけで、生物学的発見全体が無効になったとは主張しない。

================================================================
14. 再現性と品質管理
================================================================

各論文でコード、データ、実験ログを独立に管理する。

少なくとも以下を保存する。

・DOI
・PMID
・PMCID
・論文タイトル
・出版年
・研究分野
・データアクセッション
・取得URL
・取得日時
・SHA256
・公開コードURL
・Git commit
・原著該当箇所
・リーケージ判定根拠
・サンプル数
・特徴量数
・目的変数
・前処理
・次元圧縮
・予測モデル
・評価指標
・CV設定
・乱数seed
・fold分割
・実行環境
・実行時間
・再現できなかった理由

各実験ではOOF predictionをサンプル単位で保存する。

自動テストを作成する。

Test 1
訓練データとテストデータのIDが重複していない。

Test 2
Bのfit処理にテストデータが渡されていない。

Test 3
外側foldを固定した状態で保留ラベルを変更しても、Bの学習結果と予測が変化しない。

Test 4
保留サンプルの入力を変更しても、Bの訓練から得られる変換パラメータや選択特徴が変化しない。

Test 5
Nested CVの内側で前処理が再学習されている。

Test 6
SMOTEやaugmentationによる派生サンプルが親サンプルを介して評価集合と情報共有していない。

Test 7
AとBが同じ実サンプルを評価している。

Test 8
乱数seedを固定したときに結果が再現できる。

原著でSMOTE後の合成サンプルまで評価している場合は、原著再現A0と、実サンプルだけを評価するA/Bを区別する。

小規模なテストデータを必ず用意する。
原著コードと再実装を上流工程から順に実行し、途中値を比較しながらデバッグする。
可能であれば主要実験の独立実装も用意する。

公開された第三者コードは内容を確認し、隔離した環境で実行する。

================================================================
15. プロジェクト構成
================================================================

既存リポジトリがあれば、その構成とAGENTS.mdを確認する。

新規構築の場合は以下を基本とする。

rba-experiments4/
  README.md
  STATUS.md
  Snakefile
  config/
    config.yaml
    primary.yaml
  literature/
    queries/
    search_results.tsv
    screening.tsv
    eligible.tsv
    exclusions.tsv
    data_availability.tsv
    selection.tsv
  data/
    raw/
    processed/
  scripts/
    search/
    screening/
    download/
    preprocessing/
    evaluation/
    statistics/
    visualization/
  studies/
    P1291/
    P1221/
    ...
  simulation/
  tests/
  results/
    reproduction/
    corrected/
    ablation/
    predictions/
    tables/
    figures/
  manuscript/
    paper.qmd
    paper_ja.qmd
    supplement.qmd
    references.bib
  docs/
    analysis_plan.md
    amendments.md
    audits/
    review/
  envs/
  logs/

Snakemakeを基本とし、RとPythonを必要に応じて併用する。

原著がRならR、PythonならPythonを優先する。
特定の実装言語へ無理に統一しない。

conda、micromamba、renv、uv、Docker等を既存環境に合わせて利用する。

取得した大規模データや再配布制限付きデータはGit管理対象から外す。

全実験について途中から再開できるようにする。

================================================================
16. 論文の図表
================================================================

以下を主要図の候補とする。

Figure 1. Study design

・文献選定フロー
・原著パイプラインと修正パイプライン
・リーケージの分類
・再解析対象の分野と手法構成

Figure 2. Overall impact of leakage correction

・修正前後の対応付き散布図
・対角線
・Performance dropの分布
・論文ごとの対応付き性能変化
・性能低下、維持、改善の割合

Figure 3. Effects across preprocessing strategies

・前処理別の性能差
・教師ありと教師なしの比較
・前処理×下流解析のヒートマップ
・組み合わせごとの論文数

Figure 4. Factors associated with performance inflation

・nと性能差
・p/nと性能差
・選択特徴割合と性能差
・リーケージ経路数と性能差

Figure 5. Changes in benchmark conclusions

・修正前後の手法順位
・提案手法とベースラインの性能差
・順位逆転率
・原著結論の維持・弱化・逆転

Figure 6. Representative case studies

・教師あり特徴選択
・PCA
・テンソル分解
・SMOTE
・大きく性能が変化した事例
・性能が維持された事例
・工程別アブレーション

Supplementary Figures

・シミュレーション
・原著再現精度
・OOF予測
・各種感度分析
・データセット再利用の影響
・データ取得可能性の偏り
・特徴選択安定性
・各論文の個別結果

Supplementary Tables

S1. 全検索候補
S2. 本文判定と根拠
S3. データ取得可能性
S4. 再解析対象のメタデータ
S5. 原著値と再現値
S6. 修正前後の性能値
S7. 工程別アブレーション
S8. 手法順位の変化
S9. 除外・再現不能理由
S10. ソフトウェアと実行環境

図表構成は実測結果に応じて調整する。

すべての主要図を独立したPDFおよび編集可能なベクター形式で保存する。
データのない組み合わせをゼロとして描画しない。

================================================================
17. 先行研究調査と新規性
================================================================

以下のテーマについて原著を調査する。

・Data leakage in machine learning
・Selection bias in gene expression classification
・Feature selection bias in cross-validation
・Unsupervised preprocessing bias
・PCA before cross-validation
・SMOTE before cross-validation
・Double dipping in neuroscience
・Circular analysis
・Nested cross-validation
・Reproducibility audits
・Meta-research on machine learning
・Benchmark reanalysis in biomedical research

特に以下の古典的な研究と、その引用・被引用論文を確認する。

・Ambroise and McLachlanによる遺伝子選択バイアス
・Varma and Simonによるモデル選択とCVバイアス
・KriegeskorteらによるCircular analysis
・Moscovich and Rossetによる教師なし前処理とCV
・Kapoor and Narayananによる科学研究におけるdata leakage

論文タイトル、著者、掲載年、DOIを一次情報で確認する。

先行研究について以下を比較表にする。

・対象分野
・調査論文数
・実際の再解析論文数
・シミュレーションの有無
・前処理の種類
・下流解析の種類
・原著コードを再実行したか
・性能差を実測したか
・手法順位の変化を評価したか

本研究の新規性候補は以下である。

・生命科学の複数分野を横断する
・既発表研究の原著パイプラインを再構築する
・約100報規模で対応付きの再解析を行う
・前処理と下流解析の多様な組み合わせを扱う
・教師あり特徴選択と教師なし分解の影響を区別する
・行列分解とテンソル分解を含める
・性能差だけでなく手法順位と原著結論の変化を評価する

既に同等の大規模再解析が存在する場合は、正直にその事実を報告し、差別化できる点を再検討する。

新規性を確認せずに世界初と書かない。

================================================================
18. 論文執筆
================================================================

実験と並行して原稿を作成する。

想定投稿先はGenome Biology、PLOS Computational Biology、Briefings in Bioinformatics、Patternsなどを候補とし、実験規模と結果に応じて検討する。

投稿先はまだ固定しない。

仮タイトル案

How much does preprocessing before cross-validation inflate predictive performance in the life sciences?

または

A retrospective audit of preprocessing-induced data leakage in life science machine learning

結果が出た段階で最適なタイトルに変更する。

原稿は英語版と日本語通読版を作成する。

Quartoを使用し、両方のPDFを生成する。

原稿構成

・Title
・Abstract
・Introduction
・Results
・Discussion
・Methods
・Data availability
・Code availability
・References
・Supplementary information

専門外の生命科学研究者にも、なぜ全データで前処理してからCVすることが問題なのか、どの程度実害があるのかが理解できる文章にする。

作業メモや内部的なPhase名を論文本文に持ち込まない。

以下を徹底する。

・結果を誇張しない
・効果がなかった事例を隠さない
・特定の研究者を攻撃する構成にしない
・手法上の問題と研究不正を混同しない
・本文で示された根拠とコードで確認した根拠を区別する
・原著著者自身が既に認識している限界も記載する
・データ入手可能性による選択バイアスを議論する
・目的抽出した論文から生命科学全体のリーケージ発生率を推定しない
・原著の独立検証まで無効であるかのように書かない
・参考文献や実験値を捏造しない
・著者、所属、研究費、利益相反、倫理声明を勝手に確定しない
・数式を正しく組版する
・不必要な太字や箇条書きを避ける
・同じ内容を何度も繰り返さない
・図表と本文の説明を自然な順序にする

原稿内の数値は可能な限り集計済みTSVから自動挿入する。

英語版、日本語版、Abstract、本文、Figures、Supplementary Tables、README間で数値が一致するようにする。

================================================================
19. 執筆担当、初見読者、検証担当の分離
================================================================

利用可能なら独立したサブエージェントを使用し、以下の3者を分離する。

Agent A. Writer

実験結果と先行研究をもとに論文を執筆する。

Agent B. Cold Reader

研究の内部事情や作業ログを知らない状態で、初見の読者として原稿を読む。

題名から順番に読み、本文の先の内容を事前に与えない。

各段落と図について以下を確認する。

・何を比較しているか理解できるか
・その比較がなぜ必要か理解できるか
・未定義の用語が出てこないか
・結果より先に結論を押し付けていないか
・前提を知らない読者にも理解できるか
・生じた疑問が適切な位置で解消されるか
・実際の図とキャプションだけで意図を理解できるか

Agent C. Verifier

原著、公開コード、実験ログ、OOF予測、集計表、図表、引用文献を照合する。

以下を検証する。

・数値の一致
・母数の一致
・統計解析の妥当性
・再現結果と主張の整合性
・原著の記述の正確さ
・引用文献の実在性
・過剰な一般化
・解析対象の恣意的な除外
・原著と修正版の比較条件の公平性

Writerは指摘を踏まえて改稿する。

改稿後にCold ReaderとVerifierが再評価する。

レビュー結果と修正履歴をdocs/review/に保存する。

独立したコンテキストを用意できない場合は、その制約を明記する。

================================================================
20. 実行フェーズ
================================================================

Phase 0
既存環境とリポジトリの確認。
研究計画、適格条件、主要評価指標、停止規則を文書化。
予備実験以外の結果を見る前に解析方針を固定。

Phase 1
112報のDOIを台帳化。
優先候補のデータとコードを取得。
文献検索パイプラインを構築。

Phase 2
小規模シミュレーションとALS再現実験。
自動テストを構築。

Phase 3
異なる前処理と下流解析の組み合わせで最低5～10報を再解析。
共通の評価基盤を検証。

Phase 4
追加文献を選定し、25報まで拡張。
取得不能な対象は理由を記録し入れ替える。

Phase 5
50報まで拡張。
中間集計、前処理の被覆状況、分野の偏りを確認。

Phase 6
約100報まで拡張。
不足している前処理・分野の候補を追加検索する。

Phase 7
統計解析、アブレーション、感度分析、手法順位の比較、主要図表の完成。

Phase 8
英文原稿、日本語原稿、Supplementary Materials作成。

Phase 9
Cold ReaderとVerifierによる検証。
改稿、全数値照合、PDFの組版確認。

各フェーズ完了後にSTATUS.mdを更新する。

フェーズごとにユーザーの承認を求めて停止する必要はない。

10報、25報、50報、100報到達時には中間結果、図表、原稿を更新し、そのまま次へ進むこと。

================================================================
21. 制約と完了条件
================================================================

・既存の計算環境を利用する
・有料クラウドインスタンスを新規起動しない
・AWS等の課金を勝手に発生させない
・著者へのメール送信やデータ申請を行わない
・アクセス制限を迂回しない
・第三者データの利用条件を守る
・既存研究プロジェクトのファイルを破壊しない
・リモートへのpushや外部公開は行わない
・巨大な生データをGit管理に含めない

100報が技術的に達成できない場合でも、実際に再解析できた全論文について実験と原稿を完成させる。

達成できなかった理由を定量的に整理する。

・データ非公開
・ラベル欠落
・前処理前データ欠落
・コード欠落
・環境再構築不能
・原著記載不足
・リーケージ判定不能
・正当な未知標本への射影が不可能
・計算資源不足
・その他

取得候補やコードの存在だけを再解析成功として数えない。

最終的に日本語で以下を報告する。

1. 検索した論文数
2. 本文を確認した論文数
3. リーケージの明確な根拠があった論文数
4. データを実際に取得できた論文数
5. 原著を再現できた論文数
6. リーケージ除去後まで実験できた論文数
7. 前処理ごとの性能低下量
8. 下流解析ごとの性能低下量
9. 性能がほとんど変化しなかった事例
10. 性能が大幅に低下した事例
11. 提案手法と比較手法の順位が逆転した事例
12. 行列分解とテンソル分解に関する結果
13. 先行研究に対する新規性
14. 論文化の見込みと投稿先候補
15. 残された実験と課題
16. 英文・和文PDFの保存場所

まず現在のリポジトリと計算環境を確認し、上記の研究を開始してください。

実験計画を回答するだけで終了せず、実際にコードを書き、データを取得し、実験を実行し、結果を検証し、原稿を完成させてください。
