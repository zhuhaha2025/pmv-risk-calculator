# PMV 风险计算器 — 部署说明

这是论文配套的交互式网络工具（Streamlit）。模型为 R 导出的 XGBoost
`best_model_primary.model`，Python 复现内验 AUC 0.712（与 R 预测差值 < 1e-8）。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器打开 http://localhost:8501

## 上线（免费拿公网链接，二选一）

### 方案 A：Streamlit Community Cloud（推荐）
1. 注册 https://share.streamlit.io （用 GitHub 账号）
2. 把本文件夹（app.py + best_model_primary.model + requirements.txt + pmv_model.py）
   推到一个公开 GitHub 仓库根目录
3. 在 share.streamlit.io 点 **New app** → 选择该仓库、分支、主文件 `app.py` → Deploy
4. 得到形如 `https://<app-name>.streamlit.app` 的链接，写进论文

### 方案 B：Hugging Face Spaces
1. 注册 https://huggingface.co → New Space → SDK 选 **Streamlit**
2. 上传 app.py、pmv_model.py、best_model_primary.model、requirements.txt
3. 等待构建完成，得到 `https://huggingface.co/spaces/<user>/<space>` 链接

## 文件清单
- `app.py`：Streamlit 界面
- `pmv_model.py`：模型加载与预测（纯 Python，便于测试/API 复用）
- `best_model_primary.model`：XGBoost 模型（R 导出）
- `requirements.txt`：依赖
- `verify_model_py.py`：一致性校验脚本（复现 AUC 0.712）

## 论文引用建议
在 Methods 或 Data/Code availability 中写：
> The prediction tool is available at [URL]; the underlying model and
> verification script are provided as supplementary materials.
