# -*- coding: utf-8 -*-
"""
@File    :   __init__.py
@Time    :   2026/12/21
@Author  :   xiaopangdun
@Email  :   18675381281@163.com
@Version :   1.0
@Desc    :   训练采样器。YAML 通过 class_path 引用具体类。
"""

from .class_weighted_random import ClassWeightedRandomSampler

__all__ = ["ClassWeightedRandomSampler"]
