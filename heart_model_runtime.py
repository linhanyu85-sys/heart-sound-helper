from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn as nn
except Exception: 
    torch = None
    nn = None

try:
    import librosa
except Exception: 
    librosa = None


@dataclass
class RuntimeModelSpec:
    transformer_input_dim: int
    num_classes: int


def runtime_available() -> bool:
    return torch is not None and nn is not None and librosa is not None


def runtime_unavailable_reason() -> str:
    missing: list[str] = []
    if torch is None or nn is None:
        missing.append("torch")
    if librosa is None:
        missing.append("librosa")
    if not missing:
        return ""
    return "missing_dependency_" + "_".join(missing)


def infer_state_dict_spec(
    state_dict: dict[str, Any],
    fallback_input_dim: int = 74,
    fallback_num_classes: int = 5,
) -> RuntimeModelSpec:
    input_dim = fallback_input_dim
    num_classes = fallback_num_classes

    weight = state_dict.get("transformer_branch.input_proj.0.weight")
    if hasattr(weight, "shape") and len(weight.shape) == 2:
        input_dim = int(weight.shape[1])

    cls_weight = state_dict.get("classifier.8.weight")
    if hasattr(cls_weight, "shape") and len(cls_weight.shape) >= 1:
        num_classes = int(cls_weight.shape[0])
    else:
        aux_weight = state_dict.get("class_specific_attention.weight")
        if hasattr(aux_weight, "shape") and len(aux_weight.shape) >= 1:
            num_classes = int(aux_weight.shape[0])

    return RuntimeModelSpec(transformer_input_dim=input_dim, num_classes=num_classes)


if runtime_available():

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 5000, periodicity: int = 1000):
            super().__init__()
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(float(periodicity))) / d_model))
            pe = torch.zeros(max_len, 1, d_model)
            pe[:, 0, 0::2] = torch.sin(position * div_term * 0.7)
            pe[:, 0, 1::2] = torch.cos(position * div_term * 0.7)
            self.register_buffer("pe", pe)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pe[: x.size(0)]


    class TransformerBranch(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int = 64, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.3):
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.output_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 64),
            )
            self._init_weights()

        def _init_weights(self) -> None:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            batch_size, seq_len, input_dim = x.shape
            x = x.reshape(batch_size * seq_len, input_dim)
            x = self.input_proj(x)
            x = x.reshape(batch_size, seq_len, -1)
            if seq_len > 1:
                x = x.permute(1, 0, 2)
                x = PositionalEncoding(x.size(2))(x)
                x = x.permute(1, 0, 2)
            x = self.transformer_encoder(x)
            x_mean = x.mean(dim=1)
            x_max = x.max(dim=1)[0]
            x = x_mean + 0.5 * x_max
            return self.output_proj(x)


    class CNNSpectrogramBranch(nn.Module):
        def __init__(self, input_length: int, sample_rate: int = 2000):
            super().__init__()
            self.sample_rate = sample_rate
            self.n_fft = 512
            self.hop_length = 128
            self.n_mels = 64
            self.mel_transform = torch.FloatTensor(
                librosa.filters.mel(
                    sr=sample_rate,
                    n_fft=self.n_fft,
                    n_mels=self.n_mels,
                    fmin=20,
                    fmax=700,
                )
            ).unsqueeze(0)
            time_steps = (input_length + self.hop_length - 1) // self.hop_length

            self.signal_conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=21, stride=3, padding=10),
                nn.BatchNorm1d(16),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
                nn.Dropout(0.3),
                nn.Conv1d(16, 32, kernel_size=15, stride=2, padding=7),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
                nn.Dropout(0.3),
            )

            self.spec_conv = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2)),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2), padding=1),
                nn.Dropout(0.3),
                nn.Conv2d(16, 32, kernel_size=(5, 3), stride=(1, 1), padding=(2, 1)),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
                nn.Dropout(0.3),
            )

            self.mvp_feature_extractor = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=(5, 5), stride=(1, 1), padding=2),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
                nn.Conv2d(16, 16, kernel_size=(3, 3), stride=(1, 1), padding=1),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )

            with torch.no_grad():
                dummy_spec = torch.zeros(1, 1, self.n_mels, time_steps)
                spec_out = self.spec_conv(dummy_spec)
                spec_flat_size = int(torch.prod(torch.tensor(spec_out.size()[1:])))
                mvp_out = self.mvp_feature_extractor(dummy_spec)
                mvp_flat_size = int(torch.prod(torch.tensor(mvp_out.size()[1:])))

                dummy_signal = torch.zeros(1, 1, input_length)
                signal_out = self.signal_conv(dummy_signal)
                signal_flat_size = int(torch.prod(torch.tensor(signal_out.size()[1:])))

            self.fusion_conv = nn.Sequential(
                nn.Linear(spec_flat_size + signal_flat_size + mvp_flat_size, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                x = x.unsqueeze(1)

            signal_features = self.signal_conv(x)
            signal_flat = signal_features.reshape(signal_features.size(0), -1)

            x_signal = x.squeeze(1)
            stft = torch.stft(
                x_signal,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=torch.hann_window(self.n_fft, device=x.device),
                return_complex=True,
            )
            stft_abs = torch.abs(stft)
            mel_transform = self.mel_transform.to(x.device)
            mel_spec = torch.matmul(mel_transform, stft_abs)
            mel_spec = torch.log1p(mel_spec.clamp(min=1e-7))
            mel_spec = mel_spec.unsqueeze(1)

            spec_features = self.spec_conv(mel_spec)
            spec_flat = spec_features.reshape(spec_features.size(0), -1)

            mvp_features = self.mvp_feature_extractor(mel_spec)
            mvp_flat = mvp_features.reshape(mvp_features.size(0), -1)

            combined = torch.cat([signal_flat, spec_flat, mvp_flat], dim=1)
            return self.fusion_conv(combined)


    class AudioToImageBranch(nn.Module):
        def __init__(self, input_length: int, sample_rate: int = 2000):
            super().__init__()
            self.sample_rate = sample_rate
            self.n_fft = 1024
            self.hop_length = 256
            self.n_mels = 128
            self.time_steps = (input_length + self.hop_length - 1) // self.hop_length
            self.mel_transform = torch.FloatTensor(
                librosa.filters.mel(
                    sr=sample_rate,
                    n_fft=self.n_fft,
                    n_mels=self.n_mels,
                    fmin=20,
                    fmax=700,
                )
            ).unsqueeze(0)

            self.cnn = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )

            with torch.no_grad():
                dummy_input = torch.zeros(1, 1, self.n_mels, self.time_steps)
                dummy_output = self.cnn(dummy_input)
                flat_size = int(torch.prod(torch.tensor(dummy_output.size()[1:])))

            self.projection = nn.Sequential(
                nn.Linear(flat_size, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                x = x.unsqueeze(1)

            x_signal = x.squeeze(1)
            stft = torch.stft(
                x_signal,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=torch.hann_window(self.n_fft, device=x.device),
                return_complex=True,
            )
            stft_abs = torch.abs(stft)
            mel_transform = self.mel_transform.to(x.device)
            mel_spec = torch.matmul(mel_transform, stft_abs)
            mel_spec = torch.log1p(mel_spec.clamp(min=1e-7))
            mel_spec = mel_spec.unsqueeze(1)

            features = self.cnn(mel_spec)
            features = features.reshape(features.size(0), -1)
            return self.projection(features)


    class ThreeWayFusion(nn.Module):
        def __init__(self, dim1: int, dim2: int, dim3: int, hidden_dim: int = 64, num_heads: int = 2, dropout: float = 0.3):
            super().__init__()
            self.proj1 = nn.Sequential(nn.Linear(dim1, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.proj2 = nn.Sequential(nn.Linear(dim2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.proj3 = nn.Sequential(nn.Linear(dim3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

            self.cross_attn1 = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.cross_attn2 = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.cross_attn3 = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

            self.attn_norm1 = nn.LayerNorm(hidden_dim)
            self.attn_norm2 = nn.LayerNorm(hidden_dim)
            self.attn_norm3 = nn.LayerNorm(hidden_dim)
            self.self_attn_norm = nn.LayerNorm(hidden_dim)

            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )

            self.alpha = nn.Parameter(torch.tensor(1.0 / 3))
            self.beta = nn.Parameter(torch.tensor(1.0 / 3))
            self.gamma = nn.Parameter(torch.tensor(1.0 / 3))
            self.delta = nn.Parameter(torch.tensor(0.3))
            self.class_attention = nn.Linear(hidden_dim, 5)

        def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
            x1_proj = self.proj1(x1).unsqueeze(1)
            x2_proj = self.proj2(x2).unsqueeze(1)
            x3_proj = self.proj3(x3).unsqueeze(1)

            x1_attn, _ = self.cross_attn1(x1_proj, x2_proj, x3_proj)
            x1_fused = self.attn_norm1(x1_proj + x1_attn)
            x2_attn, _ = self.cross_attn2(x2_proj, x1_proj, x3_proj)
            x2_fused = self.attn_norm2(x2_proj + x2_attn)
            x3_attn, _ = self.cross_attn3(x3_proj, x1_proj, x2_proj)
            x3_fused = self.attn_norm3(x3_proj + x3_attn)

            combined = torch.cat([x1_fused, x2_fused, x3_fused], dim=1)
            self_attn_out, _ = self.self_attn(combined, combined, combined)
            combined = self.self_attn_norm(combined + self_attn_out)

            x1_final = combined[:, 0, :]
            x2_final = combined[:, 1, :]
            x3_final = combined[:, 2, :]

            _ = torch.softmax(self.class_attention(x1_final + x2_final + x3_final), dim=1)
            ffn_out = self.ffn(torch.cat([x1_final, x2_final, x3_final], dim=1))

            return self.alpha * x1_final + self.beta * x2_final + self.gamma * x3_final + self.delta * ffn_out


    class ThreeChannelModel(nn.Module):
        def __init__(self, transformer_input_dim: int, cnn_input_length: int, sample_rate: int = 2000, num_classes: int = 5):
            super().__init__()
            self.transformer_branch = TransformerBranch(
                input_dim=transformer_input_dim,
                num_heads=4,
                hidden_dim=64,
                num_layers=1,
            )
            self.cnn_branch = CNNSpectrogramBranch(input_length=cnn_input_length, sample_rate=sample_rate)
            self.image_branch = AudioToImageBranch(input_length=cnn_input_length, sample_rate=sample_rate)
            self.fusion = ThreeWayFusion(dim1=64, dim2=64, dim3=64, hidden_dim=64)
            self.classifier = nn.Sequential(
                nn.Linear(64, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(64, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(64, num_classes),
            )
            self.class_specific_attention = nn.Linear(64, num_classes)
            self._initialize_weights()

        def _initialize_weights(self) -> None:
            for module in self.modules():
                if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, 0, 0.02)
                    nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.MultiheadAttention):
                    if hasattr(module, "in_proj_weight"):
                        nn.init.kaiming_normal_(module.in_proj_weight, mode="fan_in", nonlinearity="relu")
                    if hasattr(module, "out_proj") and hasattr(module.out_proj, "weight"):
                        nn.init.kaiming_normal_(module.out_proj.weight, mode="fan_in", nonlinearity="relu")

        def forward(self, x_transformer: torch.Tensor, x_cnn: torch.Tensor) -> torch.Tensor:
            x_t = self.transformer_branch(x_transformer)
            x_c = self.cnn_branch(x_cnn)
            x_i = self.image_branch(x_cnn)
            fused = self.fusion(x_t, x_c, x_i)
            _ = torch.softmax(self.class_specific_attention(fused), dim=1)
            return self.classifier(fused)


    def build_three_channel_model(
        transformer_input_dim: int,
        cnn_input_length: int,
        sample_rate: int = 2000,
        num_classes: int = 5,
    ) -> nn.Module:
        return ThreeChannelModel(
            transformer_input_dim=transformer_input_dim,
            cnn_input_length=cnn_input_length,
            sample_rate=sample_rate,
            num_classes=num_classes,
        )

else:

    def build_three_channel_model(  
        transformer_input_dim: int,
        cnn_input_length: int,
        sample_rate: int = 2000,
        num_classes: int = 5,
    ):
        raise RuntimeError(runtime_unavailable_reason())
