import torch
import torchvision.models as models
from ultralytics import YOLO

from lovely_deep_learning.model.structure_net import StructureNet
from lovely_deep_learning.model.weight_loader import WeightLoader
from .utils import (
    efficientnet_v2_s_config,
    mobilenet_v2_config,
    mobilenet_v3_large_config,
    mobilenet_v3_small_config,
    regnet_y_32gf_config,
    resnet18_config,
    swin_v2_t_config,
    yolov8_n_config,
)


def test_DAGWeightLoader_resnet18():
    config = resnet18_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    x = torch.randn(1, 3, 224, 224)
    official_out = official_resnet(x)
    dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_efficientnet_v2_s():
    config = efficientnet_v2_s_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    x = torch.randn(1, 3, 224, 224)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_swin_v2_t():
    config = swin_v2_t_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.swin_v2_t(weights=models.Swin_V2_T_Weights.DEFAULT)
    x = torch.randn(1, 3, 256, 256)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_regnet_y_32gf():
    config = regnet_y_32gf_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.regnet_y_32gf(weights=models.RegNet_Y_32GF_Weights.DEFAULT)
    x = torch.randn(1, 3, 224, 224)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_mobilenet_v2():
    config = mobilenet_v2_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    x = torch.randn(1, 3, 224, 224)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_mobilenet_v3_large():
    config = mobilenet_v3_large_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    x = torch.randn(1, 3, 224, 224)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_mobilenet_v3_small():
    config = mobilenet_v3_small_config
    net = StructureNet(config["structure"])
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    x = torch.randn(1, 3, 224, 224)
    official.eval()
    net.eval()
    with torch.no_grad():
        official_out = official(x)
        dag_out = net([x])[0]
    assert torch.allclose(official_out, dag_out, atol=1e-6)


def test_DAGWeightLoader_yolov8_n():
    config = yolov8_n_config
    net = StructureNet(config["structure"])
    net.layers["22"].stride = torch.tensor([8, 16, 32], dtype=torch.float32)
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official_model = YOLO(r"pretrained_models/yolov8n.pt")
    official_model.eval()
    net.eval()
    x = torch.randn(1, 3, 640, 640)
    # rect 验证的 batch 边长是 stride 的倍数，常见不是正方形 640
    x_rect = torch.randn(1, 3, 512, 672)
    with torch.no_grad():
        official_out = official_model.model(x)
        dag_out = net([x])[0]
        official_rect = official_model.model(x_rect)
        dag_rect = net([x_rect])[0]

    # 官方 eval 返回 (inference, raw_list)；DAG Detect.forward 仅返回 raw_list
    assert len(dag_out) == 3
    for i in range(3):
        assert torch.allclose(dag_out[i], official_out[1][i], atol=1e-6)
        assert torch.allclose(dag_rect[i], official_rect[1][i], atol=1e-6)


def test_DAGWeightLoader_yolov8_n_fused_matches_official():
    config = yolov8_n_config
    net = StructureNet(config["structure"])
    net.layers["22"].stride = torch.tensor([8, 16, 32], dtype=torch.float32)
    WeightLoader(**config["weight_loader"]["init_args"]).load(net)
    official_model = YOLO(r"pretrained_models/yolov8n.pt")
    official_model.model.fuse()
    official_model.eval()
    for module in net.modules():
        if module is net:
            continue
        fuse = getattr(module, "fuse", None)
        if callable(fuse):
            fuse()
    net.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        official_out = official_model.model(x)
        dag_out = net([x])[0]
    assert len(dag_out) == 3
    for i in range(3):
        assert torch.allclose(dag_out[i], official_out[1][i], atol=1e-5)


def test_integer_child_names_from_yaml_reload():
    """Lightning 存盘会去掉数字层名的引号，YAML 再读回来是 int。"""
    structure = {
        "inputs": [{"name": "input", "shape": [3, 8, 8]}],
        "outputs": [{"name": "classification", "from": ["head"]}],
        "layers": [
            {
                "name": "head",
                "from": ["input"],
                "module": "torch.nn.Sequential",
                "children": [
                    {"name": 0, "module": "torch.nn.Flatten", "args": {"start_dim": 1}},
                    {
                        "name": 1,
                        "module": "torch.nn.Linear",
                        "args": {"in_features": 192, "out_features": 2},
                    },
                ],
            }
        ],
    }
    net = StructureNet(structure)
    out = net(torch.randn(2, 3, 8, 8))[0]
    assert out.shape == (2, 2)
    assert "0" in net.layers["head"]._modules
