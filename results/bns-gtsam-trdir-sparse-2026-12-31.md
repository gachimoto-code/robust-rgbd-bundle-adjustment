# 第1論文 追加作業記録（2026-12-31）

担当機器: MacBook Air M5測定、VM集計・原稿編集。
チェックリスト: `results/paper1-user-checklist-2026-12-31.md`

## 1. B-native-single 80系列・正確ヤコビ行列

- 条件: 80系列×B-native-single 1条件、予算130、正確Jacobian、
  主測定（MacBook Air M5統一）と同一グラフ・初期値。単一スレッド8並列。
  開始時（2026-12-31 13:24 JST）load average 1.90、他の重いジョブなし。
  Python 3.12.16、SciPy 1.18.1、NumPy 2.5.5。
  13:24開始、13:29時点で80/80条件・8/8シャード完了。
- スクリプト: `src/paper1_b_native_single80_mac2_2026_12_31.py`
  （stage87の単一行native損失＋正確Jacobian）、
  集計 `src/paper1_b_native_single80_aggregate_2026_12_31.py`。
- 生データ: `results/paper1-b-native-single80-mac2-2026-12-31-raw/`、
  集計 `results/paper1-b-native-single80-mac2-2026-12-31-summary.csv`、
  `results/paper1-b-native-single80-mac2-2026-12-31-stats.json`。
- 結果: 16複製native比で最終目的関数は80/80系列で高く、
  比の中央値1.008、幾何平均1.009、最大1.033
  （fr3_long_office_household）。ATE比中央値1.000、幾何平均1.001、
  絶対差最大0.44 mm。目的関数回復中央値1.001、対象79/79が0.95以上
  （除外1系列は複製形式と同じfr3_nostructure_notexture_far）。
  ATE回復中央値0.999、対象51/53が0.7以上、対象集合は複製形式と同一。
  形式間の目的関数回復の絶対差は最大0.001。
  内部反復は79系列で129回、fr3_nostructure_notexture_farのみ7,086回。
- 34系列・近似ヤコビ行列の旧値（目的関数比中央値1.019、ATE比中央値
  1.004、最大4.6 mm）とは方向が一致し、結論（元のB対比は単一要因では
  ない、補強的結論は不変）は変わらない。表現効果は正確ヤコビ行列・
  80系列ではより小さい。
- 原稿反映: 本文段落（英日）、限界節の34系列記述、supplement節導入と
  表tab:b-single（80行、英日）を更新。

## 2. 部分集合・旧条件の留保 grep確認

本文・supplement英日をgrepした残存は以下で、いずれも明示された留保
として意図的に残っているもの（B-native-singleの34系列留保は解消済み）。

- 80系列だが近似ヤコビ行列の副次分析: 自作LM・白色化・予算掃引
  （予算130）・候補選択（本文第4・5節、supplement候補選択節・予算節）。
- 予算200/500は診断6系列のみ（本文、supplement予算節）。
- 代表2系列のα用量反応・soft_l1・内部LSMRログは近似ヤコビ行列
  （本文第7節、図キャプション、supplement表tab:alpha/tab:softl1）。
  選択基準（事前登録の診断的対照）は原稿に明記済み。
- 許容値掃引は正確ヤコビ行列・代表4系列（本文、限界節に明記）。
- supplementの大域BA前後ATE表（34系列）と旧対正確ヤコビ行列集計表
  （34系列）は、以前の測定との比較記録として分母を明記して残置。

## 3. GTSAM 80系列・損失A/B

安全確認:
- 出所: Georgia Tech Borg Lab公式（borglab/gtsam）、タグ4.3.0
  （commit 71a25ca）を公式GitHubから取得。公式サイトgtsam.orgも
  4.3.0を安定版・公式wheelとして案内。
- ライセンス: BSD（LICENSE.BSD、simplified BSD）。
- 実行内容: C++ライブラリをローカルビルド（Pythonラッパ・examples・
  tests・unstable無効、TBB無効）し、自作測定プログラム
  `src/paper1_gtsam_2026_12_31.cpp` からLevenberg-Marquardt最適化を実行。
- 外部通信: GitHubからのソース取得と、事前にPyPI公式wheel
  （gtsam==4.3.0）の取得のみ。測定実行はローカルのみ。
- ファイルアクセス: 入力グラフ（bins80）の読み取りと結果JSON出力のみ。
- Homebrewにgtsam formulaはないため公式ソースビルドとした。

条件: g2o/Ceres比較と同一（同一入力グラフ・初期軌跡・ランドマーク
初期値・Huber閾値、スカラー残差ごとのHuber、第1姿勢固定
（Constrained prior）、LM反復上限50、その他はGTSAM既定値、
消去順序COLAMD・multifrontal Cholesky）。

（結果は測定完了後に追記）

## 4. 信頼領域方向計装

（結果は測定完了後に追記）

### 方向計装の結果（追記）

- 条件: 損失A、native/no-curvature、全80系列160条件、予算130、
  正確Jacobian、主測定と同一グラフ・初期値。2026-12-31 13:33開始
  （開始時load average 8.52、GTSAMビルドと競合。方向指標・
  実際/予測比は負荷に影響されない）、14:08に160/160条件完了。
  終端ATEは主測定と全系列一致（最大差0）。
- スクリプト: `src/paper1_tr_direction80_mac2_2026_12_31.py`、
  集計 `src/paper1_tr_direction80_aggregate_2026_12_31.py`。
  生データ `results/paper1-tr-direction80-mac2-2026-12-31-raw/`、
  集計CSV/JSON同名。
- native: 外側反復合計10,320回すべてでcos(g,gn)=1.0（数値精度内、
  最小0.9999999999999992）、sin角中央値0。探索部分空間は1次元に退化。
  実際/予測減少比中央値0.999（99.6%が0.9–1.1）、
  ステップ/信頼半径中央値6.0e-6、実際減少中央値100.4/試行。
- no-curvature: cos中央値0.476、sin角中央値0.879、
  実際/予測比中央値1.011、実際減少中央値0.252/試行、
  LSMR反復中央値98回/呼び出し。
- 判定: 退化仮説は支持される。ただしステップ品質（予測精度）は
  悪くなく、方向多様性とステップ規模の問題として原稿に記述。

## 5. 疎な直接解法（no-curvature Huber）

本人2026-12-31 14:02「疎な直接解法でやってみて」への対応。
原稿への組み込みはせず、判断材料として報告する。

- 実装: `src/paper1_sparse_direct_2026_12_31.cpp`。一次微分重み
  w=rho'(z)による重み付きGauss-Newton方程式を、ランドマーク消去
  （Schur補完）＋疎LDLT（Eigen SimplicialLDLT）で直接解くLM法。
  EigenはMacBook Air M5 Homebrewのeigen@3（既導入）。
- 条件: 80系列×損失A/B=160条件、同一グラフ（bins80）・初期値・
  第1姿勢固定、予算は関数評価130回（初期1回＋試行ごと1回）で
  SciPy名目予算130と同一。2026-12-31 14:28開始（load average 1.40）、
  14:36に160/160完了。8並列。
- 生データ: `results/paper1-sparse-direct80-mac2-2026-12-31-raw/`、
  集計CSV/JSON同名。
- 結果: 損失A GM ATE 0.04803 m（SciPy no-curvature 0.04474 m）、
  損失B 0.04854 m（同0.04523 m）。目的関数比（対no-curvature終端）
  中央値A 1.0004、B 1.0004、最大A 1.075、B 1.186。
  実時間中央値A 16.3秒、B 16.3秒（8並列下。SciPy no-curvature
  中央値171.0秒、g2o 36.5秒、Ceres 43.7秒は条件・並列度が異なる）。
  全160条件が予算130回を使い切り（accepted中央値129回）、
  収束判定では止まっていない。
- 解釈: 中央値では目的関数はno-curvature終端にほぼ達するが、
  一部系列（bonn_static_close_far等）では129回のLM反復でも
  目的関数が数%〜18%高く、GM ATEも悪い。重み付きGNの線形収束が
  遅い系列がある。速さ（1反復あたり）は桁違いに速いが、
  予算130回の関数評価ではSciPy no-curvatureの終端品質に
  全系列では届かない。原稿の主張（SciPy構成での回避策）には
  直接関係しないため、組み込むなら専用ソルバ比較の追加として
  条件差明記のうえが妥当。

### GTSAMの結果（追記）

- 2026-12-31 14:36開始（load average 2.19）、16:43に160/160条件完了。
  8並列、既定COLAMD・multifrontal Cholesky、LM反復上限50。
  途中で16/160時点に初期点で止まる系列を確認し、diagonal damping・
  lambda上限拡大・ランドマーク弱事前分布・METIS・ランドマーク先行順序を
  パイロットで試したが改善せず、既定設定のまま測定した。
- 結果: 損失A GM ATE 0.04603 m、目的関数比中央値0.9999、
  反復中央値14.5回、実時間中央値54.2秒（8並列下）。
  損失B GM ATE 0.04760 m、比中央値0.9999、反復中央値10回、
  実時間中央値39.3秒。
  既定LMが目的関数を減少できず初期値を返した系列は
  損失A 5/80、損失B 6/80（fr2_xyz、fr2_desk_with_person、
  fr2_flowerbouquet、fr3_structure_texture_far/near等）。
  目的関数比最大はA 1.469、B 1.874。
- 比較: g2o GM ATE A 0.04564/B 0.04636 m、Ceres A 0.04578/B 0.04579 m、
  no-curvature A 0.04474/B 0.04523 m。中央値ではGTSAMも回復水準に
  達する。報告する幾何平均には初期軌跡が更新されなかった系列も含まれ、数値的失敗の根本原因は未確定である。原稿には失敗件数を含めて
  記載し、主張には使わない。
- 生データ: `results/paper1-gtsam80-mac2-2026-12-31-raw/`、
  集計CSV/JSON同名、集計スクリプト
  `src/paper1_gtsam80_aggregate_2026_12_31.py`。
