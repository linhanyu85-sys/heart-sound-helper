# 心音AI应用

## 启动

```bash
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

浏览器打开 `http://127.0.0.1:8000`

## 功能

- 首页总览、历史记录
- 麦克风录音、音频上传、视频上传
- 心音分析进度页
- 结果页展示置信度、关键指标、详细发现、后续建议
- 自动生成并展示心音频谱图
- AI智能解读结果（百炼）
- 上传失败自动清理服务端临时文件
- 支持手动删除前端已选文件

## 模型路径

默认读取：

`项目根目录\models`

可通过环境变量覆盖：

```bash
set HEART_MODEL_DIR=你的模型目录
```

## 百炼AI解读

```bash
set BAILIAN_API_KEY=你的百炼token
set BAILIAN_MODEL=qwen-plus
set BAILIAN_ENABLE_REMOTE=1
set BAILIAN_TIMEOUT_SEC=2.5
```

默认会走本地AI解读以保证速度；设置 `BAILIAN_ENABLE_REMOTE=1` 后才会调用百炼远程解读。

## 密钥文件读取

程序启动时会自动尝试读取 `项目根目录\.heart_secrets`。

你可以先复制模板文件：

```bash
copy .heart_secrets.example .heart_secrets
```

然后把 `.heart_secrets` 里的 `BAILIAN_API_KEY` 改成真实值即可。

如果需要改路径，可设置环境变量：

```bash
set HEART_SECRETS_FILE=你的密钥文件绝对路径
```

## 推理说明

当前版本自动加载 `scaler.pkl` 进行74维特征标准化，并结合心音特征规则输出分类结果。

## 安全说明

- 不要将 token 写入代码或提交到仓库
- 建议仅通过环境变量传入 `BAILIAN_API_KEY`

## Vercel部署

仓库已包含 `vercel.json` 和 `api/index.py`，可直接按 FastAPI 项目部署。

建议在 Vercel 项目环境变量中配置：

```bash
BAILIAN_API_KEY=你的百炼token
BAILIAN_ENABLE_REMOTE=1
BAILIAN_MODEL=qwen3.5-plus
BAILIAN_TIMEOUT_SEC=2.5
```

如需覆盖临时频谱图目录，可配置：

```bash
HEART_GENERATED_DIR=/tmp/heart_generated
```

## Local Full-Model Inference (Windows)

For full algorithm inference (not heuristic fallback), use local dependencies:

```bash
pip install -r requirements-local.txt
```

Recommended Python version: `3.10` to `3.12` (some Torch builds do not support newer versions yet).

New inference behavior:

- If `models/best_model_final.pth` exists, it is loaded first.
- If only `models/best_model_fold*.pth` exist, CV ensemble is loaded automatically.
- `state_dict` checkpoints are now supported and rebuilt with the training-compatible runtime model.

Optional environment variables:

```bash
set HEART_USE_CV_MODELS=1
set HEART_CNN_INPUT_LENGTH=8000
set HEART_MODEL_SAMPLE_RATE=2000
set HEART_FEATURE_STRATEGY=training_compatible
```

`HEART_FEATURE_STRATEGY`:
- `training_compatible` (default): uses source-compatible preprocessing/features before model inference.
- `legacy`: uses the older 74-dim handcrafted features.

If Qwen assist is empty, check response field `llm_assist.reason` and `/api/health`:
- `bailian_remote_enabled` must be `true`
- `bailian_key_loaded` must be `true`

## DashScope Coding Key (sk-sp) Setup

If your key starts with `sk-sp-`, use Coding OpenAI-compatible endpoint:

```bash
set BAILIAN_BASE_URL=https://coding.dashscope.aliyuncs.com/v1
set BAILIAN_MODEL=kimi-k2.5
set BAILIAN_ENABLE_REMOTE=1
set BAILIAN_TIMEOUT_SEC=10
```
