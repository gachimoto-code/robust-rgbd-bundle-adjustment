# 第1論文 計算予算曲線 正確Jacobian測定（2026-12-31〜2027-01-01）

担当機器: Mac2（MacBook Air M5）測定、VM集計・原稿編集。
本人承認: 「はい」（2026-12-31 23:21 JST）。補遺の計算予算曲線節は近似Jacobian実行の報告であり、Astra推奨により同一グラフ・正確Jacobianへ統一した。経緯は原稿に書かず、最初からその条件で測った結果として書いた。

## 条件
- 全80系列（TUM47＋Bonn25＋ICL8、bonn_static除外）×予算10・25・50・100×損失A/B×native SciPy/IRLS＝1,280条件、診断6系列（icl_lr_kt2、bonn_synchronous2、fr2_flowerbouquet、fr3_long_office_household、fr1_desk、fr2_xyz）×予算200・500×損失2×手法2＝48条件、新規計1,328条件。予算130は主測定と同一条件のため主測定値を再利用。
- 主測定と同一グラフ・同一初期値、正確Jacobian（右Jacobian＋クリップ微分0）。予算130以外は正確Jacobianを実装する構造化線形作用素（StructJac）を使用。パイロット（bonn_balloon、A/B scipy100・A irls100・予算130全条件）で疎行列版とのATE差0.04%未満を確認。
- IRLS予算対応: 10:(1,5,5), 25:(2,5,15), 50:(4,5,30), 100:(6,10,40), 130:(8,10,50), 200:(8,15,80), 500:(8,40,180)（外側最大反復・内側関数評価・仕上げ関数評価）。
- Mac2環境 Python 3.12.16、SciPy 1.18.1、NumPy 2.5.5、単一スレッド8並列。単眼＋Depth Pro 2実ペーシング（p1-pacing81、2反復）終了（2027-01-01 01:06 JST）を待って01:10開始、03:03完了（1,328/1,328、失敗0、約1時間53分）。実時間は主張に使わない。
- スクリプト: `src/paper1_budget80_exact_mac2_2026_12_31.py`、集計 `src/paper1_budget80_exact_aggregate_2026_12_31.py`。
- 生データ: `results/paper1-budget80-exact-mac2-2026-12-31-raw/`（shard0-7.json、logs、launch.sh、status.md）、集計 summary/perseries CSV・stats JSON。

## 結果（結論不変）
- 損失A: IRLS予算10 GM ATE 0.0449m < native SciPy予算130 0.0504m。native予算50→130改善はA 0.59%・B 0.37%（原稿表記A 0.6%・B 0.4%）。
- 診断6系列予算500 SciPy/IRLS比: A 1.483、B 1.473。IRLSは予算130以降飽和（A 0.01318→0.01318m、B 0.01327→0.01327m）。
- 全条件のGM ATEは近似Jacobian版と小数第4位まで一致。結論は変わらない。

## 原稿反映
- 本文英日: 追加解法の条件記述（自作LM・白色化は近似Jacobian、候補選択・予算掃引は正確Jacobian）、RQ1節の数値（B 0.3%→0.4%、比1.474→1.473）を更新。
- 補遺英日: 計算予算曲線節を正確Jacobian実行として書き換え（予算130は主測定値、その他は構造化作用素と明記）、図・表を再生成。
- PDF再生成: 英本文20頁、英補遺10頁、日本文21頁、日補遺9頁、未定義参照0。提示PDF更新済み。
- 残る近似Jacobian分析は自作LMと白色化のみ。
