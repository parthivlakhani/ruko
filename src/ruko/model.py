"""The turn detector: Whisper-tiny with attention pooling, warm-started from Smart Turn v3.2.

Following Next-Turn (arXiv 2606.18094), a second head learns how long until the caller speaks
again. It only shapes training: the exported model returns P(finished).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ruko.audio import HOP, N_MELS, WINDOW

WIDTH, HEADS, LAYERS, POSITIONS = 384, 6, 4, WINDOW // HOP // 2


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, WIDTH)
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v_proj = nn.Linear(WIDTH, WIDTH)
        self.out_proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (
            proj(x).unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(WIDTH)
        self.self_attn = Attention()
        self.final_layer_norm = nn.LayerNorm(WIDTH)
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class Encoder(nn.Module):
    """Whisper's encoder. Parameter names match Hugging Face so pretrained weights load directly."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(N_MELS, WIDTH, 3, padding=1)
        self.conv2 = nn.Conv1d(WIDTH, WIDTH, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(POSITIONS, WIDTH)
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(LAYERS))
        self.layer_norm = nn.LayerNorm(WIDTH)

    def forward(self, mel: Tensor) -> Tensor:
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.embed_positions.weight
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class TurnDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.pool_attention = nn.Sequential(nn.Linear(WIDTH, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(
            nn.Linear(WIDTH, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        )  # fmt: skip
        self.resume_head = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, mel: Tensor) -> tuple[Tensor, Tensor]:
        """Logits for "finished" and for the (scaled) time until the caller speaks again."""
        hidden = self.encoder(mel)
        pooled = (hidden * self.pool_attention(hidden).softmax(1)).sum(1)
        return self.classifier(pooled).squeeze(-1), self.resume_head(pooled).squeeze(-1)


def _read_onnx_weights(onnx_path: Path) -> dict[str, Tensor]:
    """Recover parameter names from the exported graph.

    Exporting turned every linear layer into MatMul(x, W.T) + bias and dropped the weight's name.
    The bias keeps its name, so it identifies the weight. Only `k_proj` has no bias, and those
    appear once per encoder layer, in order.
    """
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(onnx_path)).graph
    arrays = {i.name: np.array(numpy_helper.to_array(i)) for i in graph.initializer}
    weights = {n.removeprefix("inner."): a for n, a in arrays.items() if n.startswith("inner.")}
    bias_added_to = {
        node.input[k]: node.input[1 - k].removeprefix("inner.")
        for node in graph.node
        if node.op_type == "Add"
        for k in (0, 1)
        if node.input[1 - k].endswith(".bias")
    }
    layer = 0
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in arrays:
            continue
        bias = bias_added_to.get(node.output[0])
        if bias is None:
            bias, layer = f"encoder.layers.{layer}.self_attn.k_proj.bias", layer + 1
        weights[bias.removesuffix("bias") + "weight"] = arrays[node.input[1]].T
    return {name: torch.from_numpy(array.copy()) for name, array in weights.items()}


def load_smart_turn(model: TurnDetector, onnx_path: Path) -> None:
    """Warm-start from Smart Turn. Only `resume_head`, which it does not have, stays random."""
    weights = _read_onnx_weights(onnx_path)
    # Smart Turn hears 8 s with the newest audio last, so a shorter window keeps the last positions.
    positions = "encoder.embed_positions.weight"
    weights[positions] = weights[positions][-POSITIONS:]
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(not name.startswith("resume_head") for name in missing):
        raise ValueError(f"weights do not match: missing {missing}, unexpected {unexpected}")


class _Export(nn.Module):
    def __init__(self, model: TurnDetector):
        super().__init__()
        self.model = model

    def forward(self, input_features: Tensor) -> Tensor:
        return self.model(input_features)[0].sigmoid().unsqueeze(-1)


def export_onnx(model: TurnDetector, target: Path) -> None:
    """Write an int8 ONNX file with the same input and output as Smart Turn."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    full = target.with_suffix(".fp32.onnx")
    torch.onnx.export(
        _Export(model).eval(), (torch.zeros(1, N_MELS, 2 * POSITIONS),), str(full),
        input_names=["input_features"], output_names=["p_finished"],
        opset_version=17, dynamo=False,
    )  # fmt: skip
    quantize_dynamic(full, target, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
