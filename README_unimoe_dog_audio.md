# Uni-MoE-2.0-Omni 犬吠情绪识别部署

这套文件用于在 Linux 服务器上用 Uni-MoE-2.0-Omni 直接听犬吠音频，并输出：

```csv
audio_id,Valence,Detailed emotions
```

新增文件：

```text
unimoe_omni_server.py
annotate_dog_audio_unimoe.py
run_unimoe_dog_annotation_linux.sh
```

## 推荐目录

```text
/root/autodl-tmp/
├── Uni-MoE/
├── Uni-MoE-2.0-Omni/
├── unimoe_omni_server.py
├── annotate_dog_audio_unimoe.py
├── run_unimoe_dog_annotation_linux.sh
└── test_dataset/
    ├── husky/
    └── siba/
```

## 1. 下载代码

```bash
cd /root/autodl-tmp

git clone https://github.com/HITsz-TMG/Uni-MoE.git Uni-MoE
```

如果 GitHub 直连慢，用镜像：

```bash
git clone https://gh-proxy.com/https://github.com/HITsz-TMG/Uni-MoE.git Uni-MoE
```

确认代码目录里有 `uni_moe`：

```bash
find /root/autodl-tmp/Uni-MoE -type d -name uni_moe
```

## 2. 下载模型

```bash
cd /root/autodl-tmp
export HF_ENDPOINT=https://hf-mirror.com

python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='HIT-TMG/Uni-MoE-2.0-Omni', local_dir='Uni-MoE-2.0-Omni', max_workers=16)"
```

## 3. 安装依赖

优先按 Uni-MoE 官方仓库的依赖安装。如果仓库里有 requirements 文件：

```bash
cd /root/autodl-tmp/Uni-MoE
find . -maxdepth 3 -iname '*requirements*'
```

然后安装对应文件，例如：

```bash
python -m pip install -r requirements.txt
```

服务和批量脚本还需要：

```bash
python -m pip install -U fastapi uvicorn pydantic torch transformers accelerate safetensors librosa soundfile
```

## 4. 启动 Uni-MoE 服务

先找到 `uni_moe` 所在目录。假设输出是：

```text
/root/autodl-tmp/Uni-MoE/Uni-MoE-2/uni_moe
```

则启动：

```bash
cd /root/autodl-tmp

export UNIMOE_REPO_DIR=/root/autodl-tmp/Uni-MoE/Uni-MoE-2
export UNIMOE_MODEL_PATH=/root/autodl-tmp/Uni-MoE-2.0-Omni
export UNIMOE_API_KEY=sk-123456
export UNIMOE_DTYPE=bfloat16
export UNIMOE_DEVICE=cuda

python unimoe_omni_server.py --host 0.0.0.0 --port 8090
```

测试服务：

```bash
curl http://127.0.0.1:8090/health
```

## 5. 批量识别犬吠音频

另开一个终端：

```bash
cd /root/autodl-tmp

chmod +x run_unimoe_dog_annotation_linux.sh
./run_unimoe_dog_annotation_linux.sh
```

默认读取：

```text
/root/autodl-tmp/test_dataset/husky
/root/autodl-tmp/test_dataset/siba
```

如果目录叫 `shiba`，脚本会自动使用 `shiba`。

输出：

```text
/root/autodl-tmp/husky.csv
/root/autodl-tmp/siba.csv
```

## 单独识别一个目录

```bash
python annotate_dog_audio_unimoe.py /root/autodl-tmp/test_dataset/husky \
  -o /root/autodl-tmp/husky.csv \
  --base-url http://127.0.0.1:8090 \
  --api-key sk-123456 \
  --label-retries 4 \
  --max-new-tokens 64 \
  --temperature 0
```

## 说明

- 这条流程不需要 CLAP/PANNs/BEATs，也不需要 LogisticRegression/SVM/XGBoost。
- 音频会作为 `{"type": "audio", "audio": "/path/to/file.wav"}` 传入服务。
- `unimoe_omni_server.py` 会按 Uni-MoE 官方方式把 `<audio>` 转为音频 token，并调用 `audios=audio_inputs`。
