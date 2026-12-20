# 交通标志批量识别与复核助手

本项目是基于 ConvNeXt-Tiny 三模型集成的 25 类交通标志图像分类应用，不是图像分割或目标检测。输入应为以交通标志为主体的图片，不提供整幅道路图像中的目标定位。

## 开源基础与来源

网络实现使用 torchvision.models.convnext_tiny：https://github.com/pytorch/vision 。模型架构参考：https://github.com/facebookresearch/ConvNeXt 。原始 main.py、train_quick.py 和训练权重来自本人提供的竞赛提交包。新增应用入口为 app.py；不将网络架构或已有权重训练工作描述为本次新增成果。

## 具体功能扩展

原接口 predict(image) 仅返回单张图片类别。新增 app.py 支持文件或目录批量识别、Top-3 类别和模型概率展示、可配置低置信度人工复核标记，以及 CSV/JSON 结果导出。批量流程记录无法读取的图片并继续处理。使用确定性预处理代替原接口的随机增强，便于重复演示。模型概率未经校准，不能解释为实际正确率。

## 环境与运行

已验证环境：Windows、Python（本地 pytorch 环境）、torch 2.3.1、torchvision 0.18.1、CUDA 可用。

```powershell
pip install -r requirements.txt
python app.py samples --output demo_results
python app.py samples --threshold 0.99 --output review_results
```

模型 best_competition.pth 放在项目根目录。权重约 167 MB，不通过普通 Git 提交；本地提交包内保留，远程分发需使用 Release 或 Git LFS。数据集保留在本地原始压缩包中。原 train_quick.py 为竞赛训练参考脚本，依赖 GPU 和已有权重；本次未重新训练，不建议直接运行覆盖原权重。

## 运行演示与实验结果

运行演示记录见 demo_results/predictions.csv、predictions.json。每类抽取一张，共 25 张训练来源样本，全部完成推理、无读取错误，默认阈值 0.8 下复核标记数量为 0。此结果仅验证应用流程，不代表独立测试集准确率。

演示步骤：运行上述命令，查看终端汇总，打开 CSV 查看类别、概率和复核标记，再查看 JSON 中 Top-3 结果。提高阈值可观察复核机制。

## 局限

尚未完成独立测试集评估、概率校准或道路场景检测。数据集共 3122 张、25 类，本次只做运行检查，不宣称重新训练或达到竞赛成绩。图像类别标签以权重内的 class_names 为准。
