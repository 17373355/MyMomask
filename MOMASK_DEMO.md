# MoMask Demo

This demo is written to match the required five-step acceptance table exactly.

## 对应验收表

| 步骤 | 操作 | 预期结果 | 评估准则 |
|---|---|---|---|
| 1 | 准备测试环境，启动数字人系统及行为分析工具。 | 系统、渲染设备、场景模型库与行为分析工具正常启动。 | 与预期结果一致。 |
| 2 | 准备测试数据，加载 HumanML3D 测试样本集。 | 测试数据能够正常加载。 | 与预期结果一致。 |
| 3 | 设置测试条件，加载场景约束、交互任务与多模态输入指令。 | 行为规划、动画生成与特征提取参数配置完成。 | 与预期结果一致。 |
| 4 | 运行数字人行为生成任务（基于语音、文本驱动）。 | 系统能够稳定输出完整的数字人动画序列。 | 与预期结果一致。 |
| 5 | 对生成行为与参考行为提取特征并计算 FID（语音、文本驱动）。 | 得到生成行为 FID 测试结果。 | 生成行为 FID ≤ 0.15。 |

## 主入口

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py ...
```

说明：

- 主体方法仍然是 `momask`
- 第 4 步生成用 `gen_t2m.py`
- 第 5 步 FID 展示优先读取现成 `evaluation.log`
- 可选 `--run-fid-live` 时会重新调用 `eval_t2m_trans_res.py`
- 可选 `--build-gallery` 时会生成本地网页 `index.html`

## 文本驱动演示

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --text-prompt "a person is boxing, throwing various combinations and demonstrating fighting footwork." \
  --serve-gallery
```

## 语音驱动演示

这里采用稳定的服务器方案：

- 输入一个音频文件
- 用 `mgpt` 环境中的 Whisper ASR 转成文本
- 再把文本交给 `momask` 生成动作

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --audio-path /abs/path/to/demo_audio.wav \
  --serve-gallery
```

## 重新计算 FID

如果你不想只复用已有 `evaluation.log`，而是要现场重跑：

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --text-prompt "a person is boxing, throwing various combinations and demonstrating fighting footwork." \
  --run-fid-live \
  --serve-gallery
```

## 结果位置

默认输出根目录：

```text
generation/demo_outputs/momask_demo/text_demo/
```

主要文件：

- `summary.json`
- `animations/**/*.mp4`
- `animations/**/*.bvh`
- `joints/**/*.npy`
- `index.html`（如果加了 `--build-gallery`）

## 无显示器服务器查看

如果服务器没有显示屏，推荐直接让主脚本在结果目录里起服务：

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py ... --serve-gallery
```

然后通过端口转发在本地浏览器打开：

```text
http://127.0.0.1:8000/index.html
```

这样不需要服务器本机显示器。
