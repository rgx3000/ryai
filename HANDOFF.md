# 引き継ぎメモ / 現状の問題点

## 現状の状態
- 起動用: `start_ryzen.bat`
- Engine生成: `build_engine.bat`
- GUI: F2で設定画面
- GUI表示: HOMEキーで表示/非表示
- 設定保存: `config.json`
- Engine: `best.engine`（TensorRT）

## 既知の注意点 / 問題点
1) **FPSが安定しない**
   - 画面キャプチャ・描画・他プロセス負荷の影響で揺れる。
   - GUI表示中は特に揺れるため、`SHOW_WINDOW=False` が安定。

2) **MODEL_INPUT_SIZE変更時はEngine再生成が必須**
   - `best.engine` は入力サイズ固定。
   - 変更後は `build_engine.bat` を実行して再生成が必要。

3) **AIM_KEYS / TARGET_CLASSES まわり**
   - 空になるとエイムしなくなるため、空の場合はデフォルトに戻す処理あり。
   - GUI入力: `AIM_KEYS` は `V,N,RMB` などカンマ区切り。
   - `TARGET_CLASSES` は `0,1,2` のようにカンマ区切り。

4) **設定の即時反映**
   - 数値系の一部はGUI操作で即時反映＆保存。
   - モデルパス/入力サイズ/クラスID変更は再起動推奨。

5) **TensorRT Engine生成に時間がかかる**
   - `build_engine.bat` は数分かかることがある。
   - 生成完了まで閉じないこと。

## 重要なファイル
- `Ryzen_Aim.py` 本体
- `config.json` 設定保存
- `build_engine.bat` Engine生成
- `start_ryzen.bat` 起動
- `best.onnx` / `best.engine`

## 起動手順（他PC含む）
1. `best.onnx` を配置
2. `build_engine.bat` で engine 生成
3. `start_ryzen.bat` で起動

## 今後の改善候補
- FPS安定化: 描画・キャプチャ負荷の更なる削減
- GUIの再起動不要なリロード機能追加
- AIM_KEYS の専用キー選択UI
