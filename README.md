## 導入方法
kagayaki上で

```
git clone git@github.com:scoop-n-e/lm-pdf-translater.git
git pull origin exprimental:exprimental 
git checkout exprimental 

# uvのインストール
curl -LsSf https://astral.sh/uv/install.sh | sh
または
wget -qO- https://astral.sh/uv/install.sh | sh

# 依存関係等インストール
uv sync
uv run pre-commit install
```

## 使用方法
翻訳したいpdfをプロジェクトルートに置く

```
qsub -M メールアドレス run_on_pbs.sh
```

