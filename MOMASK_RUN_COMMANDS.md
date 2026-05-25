# MoMask Run Commands

## 0. 当前完整演示：一条命令跑完

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --audio-manifest /mnt/data/home/guoruoxi/code/momask-codes/demo_outputs/momask_audio_prep/audio_inputs/manifest.jsonl \
  --render-smpl \
  --smpl-device-id 0 \
  --smpl-cuda-visible-devices 0 \
  --serve-gallery \
  --serve-host 0.0.0.0 \
  --serve-port 8000
  --rerender-smpl
```

## 1. 文本驱动演示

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

## 2. 语音驱动演示

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --audio-manifest /mnt/data/home/guoruoxi/code/momask-codes/demo_outputs/momask_audio_prep/audio_inputs/manifest.jsonl \
  --render-smpl \
  --smpl-device-id 0 \
  --smpl-cuda-visible-devices 0 \
  --serve-gallery \
  --serve-host 0.0.0.0 \
  --serve-port 8000
```

## 3. 现场重跑 FID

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

## 4. 自定义网页端口

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
python run_demo.py \
  --dataset-name t2m \
  --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns \
  --res-name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw \
  --gpu-id 0 \
  --cuda-visible-devices 0 \
  --text-prompt "a person is boxing, throwing various combinations and demonstrating fighting footwork." \
  --serve-gallery \
  --serve-port 8010
```

打开：

```text
http://127.0.0.1:8010/index.html
```

## 5. 对已有结果单独做 SMPL 渲染

```bash
cd /mnt/data/home/guoruoxi/code/momask-codes
conda run -n gvhmr python prepare/render_momask_joints_as_smpl.py \
  --input-root generation/demo_outputs/momask_demo/text_demo \
  --output-root generation/demo_outputs/momask_demo/smpl_render \
  --device-id 0 \
  --num-smplify-iters 150
```

## 6. 默认结果目录

```text
/mnt/data/home/guoruoxi/code/momask-codes/generation/demo_outputs/momask_demo/text_demo
```
