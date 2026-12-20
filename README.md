# 基于 ConvNeXt 的交通标志批量识别与复核系统

面向交通标志图片整理与辅助审核的计算机视觉课程项目。系统使用 ConvNeXt-Tiny 三模型集成完成 25 类交通标志分类，并提供批量处理、候选类别查询、低置信度标记和结构化结果导出。

项目地址：https://github.com/yayuyang887-hue/traffic-sign-assistant

## 应用场景

用户将以交通标志为主体的图片放入文件夹，运行程序后获得每张图片的预测类别、前三候选类别和模型概率。低于指定阈值的结果标记为待复核，便于人工筛选；结果可导出为 CSV 和 JSON。

任务类型为图像分类：输入图片，输出类别。当前输入应已包含清晰的标志主体，系统不输出位置框或像素掩膜。

## 开源基础和功能扩展

模型实现基于 [torchvision](https://github.com/pytorch/vision) 的 `convnext_tiny`；架构参考 [ConvNeXt](https://github.com/facebookresearch/ConvNeXt)。已有竞赛提交代码与权重作为应用基础，课程扩展集中在推理工作流与结果管理。

| 项目 | 已有接口 | 本次应用扩展 |
| --- | --- | --- |
| 输入 | 单张图像数组 | 单张图片或图片目录 |
| 输出 | 一个类别名称 | 类别、Top-3、概率和待复核标记 |
| 结果管理 | 函数返回值 | CSV/JSON 文件 |
| 推理预处理 | 随机测试增强 | 固定尺寸预处理，便于重复演示 |
| 异常处理 | 调用方处理 | 记录无法读取的图片并继续批量处理 |

## 配置与运行

本地已验证 torch 2.3.1、torchvision 0.18.1 和 CUDA 推理环境。

```powershell
pip install -r requirements.txt
python app.py samples --output demo_results
python app.py samples --threshold 1 --output review_results
```

将 `best_competition.pth` 放在项目根目录。完整作业包包含该权重；GitHub 源码下载包不包含权重。完整包在上传至 Releases 后才可从远程下载，请先检查 [Releases](https://github.com/yayuyang887-hue/traffic-sign-assistant/releases) 是否已有附件。

可将 `samples` 替换成自己的图片路径。默认复核阈值为 0.8，阈值越高，被标记的结果通常越多。模型 softmax 概率只用于排序和筛选，尚未校准。

## 实际运行记录

| 功能检查 | 图片数量 | 读取/推理错误 | 待复核数量 |
| --- | --- | --- | --- |
| 默认阈值 0.8 | 25 | 0 | 0 |
| 阈值 1.0，验证复核分支 | 25 | 0 | 25 |

样本来自原训练来源数据，每类 1 张。这些记录验证了程序执行和导出流程，不能用来报告独立测试准确率。阈值 1.0 是功能检查参数，不是推荐业务参数。本次未重新训练模型。

打开 `运行演示.html` 可查看已保存的结果与样本图片；它是离线结果展示页面。重新推理请运行上述命令。

## 文件说明

- `app.py`：批量识别、Top-3、复核和导出入口。
- `main.py`：模型构建、权重加载和原单图接口。
- `samples/`：25 张功能演示图片。
- `demo_results/`、`review_results/`：实际运行记录。
- `实验报告.md`：实验方法、结果与讨论。
- `train_quick.py`：原竞赛训练参考脚本，依赖 GPU 和已有权重，可能覆盖权重；课程演示无需运行。

## 后续改进

使用未参与训练的数据评估分类性能、校准概率，并完善图形交互。若用于完整道路图片，还需增加目标定位模块。
