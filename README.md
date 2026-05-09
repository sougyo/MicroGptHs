# MicroGptHs

Andrej Karpathy の [microgpt.py](https://gist.githubusercontent.com/karpathy/8627fe009c40f57531cb18360106ce95/raw/14fb038816c7aae0bb9342c2dbf1a51dd134a5ff/microgpt.py) を Haskell で書き直したものです。

## 概要

- **自動微分**: スカラー値の `Value` ノードによる逆伝播 (micrograd 相当)
- **モデル**: 小型 GPT (トークン埋め込み + 位置埋め込み + Transformer × 1層 + LM ヘッド)
  - RMSNorm、多頭自己注意、ReLU MLP、残差接続
- **最適化**: Adam (線形 LR 減衰)
- **データ**: 人名リスト (`names.txt`) を文字レベルでトークン化

デフォルトのハイパーパラメータ:

| パラメータ | 値 |
|---|---|
| `n_layer` | 1 |
| `n_embd` | 16 |
| `block_size` | 16 |
| `n_head` | 4 |
| `num_steps` | 1000 |
| `learning_rate` | 0.01 |

## 実行方法

### cabal

```bash
cabal run
```

### GHC 直接

```bash
ghc -O2 MicroGpt.hs -package containers -package random -package array -package directory -package process -o microgpt
./microgpt
```

`input.txt` が存在しない場合、起動時に `names.txt` を自動ダウンロードします (`curl` が必要)。

## 依存パッケージ

| パッケージ | 用途 |
|---|---|
| `base` | 標準ライブラリ |
| `containers` | `Data.Map.Strict`, `Data.IntSet` |
| `array` | `Data.Array.IO` (Fisher-Yates シャッフル) |
| `random >= 1.2` | 乱数生成 |
| `directory` | ファイル存在確認 |
| `process` | curl 呼び出し |

## Python 版との対応

| Python | Haskell |
|---|---|
| `class Value` | `data Value` (`IORef Double` で可変フィールドを表現) |
| `p.data -= delta` | `modifyIORef' (vDRef p) (subtract delta)` |
| `random.gauss` | `gauss` (Box-Muller 変換) |
| `random.shuffle` | `shuffleList` (Fisher-Yates) |
| `random.choices` | `weightedSample` |
| `dict` (state_dict) | `Map String [[Value]]` |
| KV キャッシュ (`list.append`) | `IORef [[Value]]` + `modifyIORef'` |
