# 基线来源

E053 使用 VAUQ 作者实现，固定提交 `4b1ffb8120067be0210aef5b012d2253794ce11e`。上游检出保留自己的 Git 历史和 Apache-2.0 许可。

从 UQ 根目录准备上游代码。

```sh
git clone https://github.com/deeplearning-wisc/vauq.git baselines/VAUQ/checkout
git -C baselines/VAUQ/checkout checkout --detach 4b1ffb8120067be0210aef5b012d2253794ce11e
```

E053 使用作者发布的 VisualCoT 回答 Token 和标签，在相同补边输入下报告原口径和统一非特殊答案 Token 口径的 VAUQ。比较时保持同题、相同回答和标签。VisualCoT 数据的固定版本见 [实验配置](../experiments/E053_visualcot/config.json)。
