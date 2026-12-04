# OARENet

Official implementation of **Occlusion-Aware Road Extraction Network for High-Resolution Remote Sensing Imagery** (IEEE TGRS, 2024). The Swin Transformer and occlusion-aware decoder are in [`networks/`](networks/). Pretrained weights are available under **Releases**.

## Dataset and follow-up paper

The data previously shared with OARENet are now distributed as part of **OurSet** in the follow-up **OurNet** project.

- Download the GeoTIFF imagery and raster labels from [OurSet on Hugging Face](https://huggingface.co/datasets/RainY197/OurSet).
- Find the cropping script and official OurNet train/test splits in the [OurNet README](https://github.com/WanderRainy/OurNet#rebuild-the-official-splits).
- Read the follow-up [OurNet paper](https://ieeexplore.ieee.org/document/11812852), published in *IEEE Transactions on Image Processing*, 2026. DOI `10.1109/TIP.2026.3755613`.

## Run OARENet

Configure the paths in [`setting.py`](setting.py), then run the command for your task.

| Task | Command |
| --- | --- |
| Training | `python train.py` |
| Pixel-level evaluation | `python test_metric.py` |
| Large-image inference | `python large_test.py` |

## References

1. **OARENet.** R. Yang, Y. Zhong, Y. Liu, X. Lu, and L. Zhang, “Occlusion-Aware Road Extraction Network for High-Resolution Remote Sensing Imagery,” *IEEE Transactions on Geoscience and Remote Sensing*, vol. 62, pp. 1–16, 2024, Art. no. 5619316. DOI [10.1109/TGRS.2024.3387945](https://doi.org/10.1109/TGRS.2024.3387945).
2. **GAMSNet.** X. Lu, Y. Zhong, Z. Zheng, et al., “GAMSNet: Globally aware road detection network with multi-scale residual learning,” *ISPRS Journal of Photogrammetry and Remote Sensing*, vol. 175, pp. 340–352, 2021.

## 版权所有

本方法版权归智能化遥感数据提取分析与应用研究组（RSIDEA）所有。该研究组隶属于武汉大学测绘遥感信息工程国家重点实验室（LIESMARS）。OARENet 仅限学术用途，使用时须引用上述 OARENet 论文，禁止任何商业用途。[RSIDEA](https://rsidea.whu.edu.cn/)
