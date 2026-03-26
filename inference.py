from __future__ import annotations

from pathlib import Path
from typing import Any
import importlib.util
import json
import os
import re

import numpy as np
import pandas as pd
import pickle
import requests

from features import extract_74_features, extract_cnn_inference_input
from heart_model_runtime import (
    build_three_channel_model,
    infer_state_dict_spec,
    runtime_available,
    runtime_unavailable_reason,
)
from training_compatible_features import build_training_compatible_inputs


class HeartSoundInferenceService:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.scaler = None
        self.scaler_loaded = False
        self.backend_mode = "heuristic"
        self.torch_available = False
        self.torch_models: list[Any] = []
        self.torch_load_error = ""
        self.torch_model_source = ""
        self.class_names = ["N", "MVP", "MS", "MR", "AS"]
        self.feature_strategy = "training_compatible"
        self.cnn_input_length = 8000
        self.model_sample_rate = 2000

        self.llm_api_key = ""
        self.llm_model = "qwen-plus"
        self.llm_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.llm_timeout_sec = 20.0
        self.llm_remote_enabled = False
        self.llm_fusion_enabled = True

        self.metrics_cache: dict[str, Any] = {}
        self._load_assets()

    def _load_assets(self) -> None:
        scaler_path = self.model_dir / "scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
            self.scaler_loaded = True

        self.llm_api_key = os.getenv("BAILIAN_API_KEY", "").strip()
        base_env = os.getenv("BAILIAN_BASE_URL", "").strip()
        if base_env:
            self.llm_base_url = base_env.rstrip("/")
        elif self.llm_api_key.startswith("sk-sp-"):
            self.llm_base_url = "https://coding.dashscope.aliyuncs.com/v1"
            if not os.getenv("BAILIAN_MODEL"):
                self.llm_model = "qwen3.5-plus"

        remote_flag = os.getenv("BAILIAN_ENABLE_REMOTE", "").strip()
        if remote_flag == "":
            self.llm_remote_enabled = bool(self.llm_api_key)
        else:
            self.llm_remote_enabled = remote_flag == "1"

        if os.getenv("BAILIAN_MODEL"):
            self.llm_model = os.getenv("BAILIAN_MODEL", "qwen-plus").strip()
        if os.getenv("BAILIAN_TIMEOUT_SEC"):
            self.llm_timeout_sec = float(os.getenv("BAILIAN_TIMEOUT_SEC", "20"))
        self.llm_fusion_enabled = os.getenv("HEART_ENABLE_LLM_FUSION", "1").strip() == "1"

        if os.getenv("HEART_CLASS_NAMES"):
            self.class_names = [x.strip() for x in os.getenv("HEART_CLASS_NAMES", "").split(",") if x.strip()]
        if os.getenv("HEART_FEATURE_STRATEGY"):
            self.feature_strategy = os.getenv("HEART_FEATURE_STRATEGY", "training_compatible").strip().lower()
        if os.getenv("HEART_CNN_INPUT_LENGTH"):
            self.cnn_input_length = max(1024, int(os.getenv("HEART_CNN_INPUT_LENGTH", "8000")))
        if os.getenv("HEART_MODEL_SAMPLE_RATE"):
            self.model_sample_rate = max(500, int(os.getenv("HEART_MODEL_SAMPLE_RATE", "2000")))

        self.metrics_cache = self._load_metrics()
        self._load_torch_models()

    def _default_transformer_input_dim(self) -> int:
        if self.scaler is not None and hasattr(self.scaler, "n_features_in_"):
            try:
                return int(self.scaler.n_features_in_)
            except Exception:
                return 74
        return 74

    def _resolve_target_model_paths(self) -> list[Path]:
        explicit = os.getenv("HEART_MODEL_FILE", "").strip()
        final_candidates = [
            "best_model_final.pth",
            "final_model.pth",
            "model_final.pth",
            "best_model.pth",
        ]
        final_paths = [self.model_dir / n for n in final_candidates if (self.model_dir / n).exists()]
        fold_paths = sorted(self.model_dir.glob("best_model_fold*.pth"))

        if explicit:
            p = Path(explicit)
            if not p.is_absolute():
                p = self.model_dir / p
            self.torch_model_source = "explicit"
            return [p]

        if final_paths:
            self.torch_model_source = "final"
            return [final_paths[0]]

        if fold_paths:
            use_cv = os.getenv("HEART_USE_CV_MODELS", "1").strip() != "0"
            if use_cv:
                self.torch_model_source = "cv_ensemble_auto"
                return fold_paths
            self.torch_model_source = "cv_single"
            return [fold_paths[0]]

        self.torch_model_source = ""
        return []

    def _extract_state_dict(self, obj: Any) -> dict[str, Any] | None:
        if not isinstance(obj, dict):
            return None

        candidate = obj
        for key in ("state_dict", "model_state_dict", "ema", "model"):
            if key in obj and isinstance(obj[key], dict):
                candidate = obj[key]
                break

        if not isinstance(candidate, dict):
            return None

        cleaned: dict[str, Any] = {}
        for key, value in candidate.items():
            if not hasattr(value, "shape"):
                continue
            name = str(key)
            if name.startswith("module."):
                name = name[len("module.") :]
            cleaned[name] = value

        if not cleaned:
            return None
        if all(k.startswith("model.") for k in cleaned):
            cleaned = {k[len("model.") :]: v for k, v in cleaned.items()}
        return cleaned

    def _load_single_torch_model(self, torch_mod: Any, path: Path) -> tuple[Any | None, str]:
        try:
            model = torch_mod.jit.load(str(path), map_location="cpu")
            model.eval()
            return model, ""
        except Exception:
            pass

        try:
            obj = torch_mod.load(str(path), map_location="cpu")
        except Exception as exc:
            return None, f"{path.name}: {exc}"

        if hasattr(obj, "eval"):
            try:
                obj.eval()
                return obj, ""
            except Exception:
                pass

        state_dict = self._extract_state_dict(obj)
        if state_dict is None:
            return None, f"{path.name}: unsupported_model_payload"

        if not runtime_available():
            reason = runtime_unavailable_reason() or "runtime_model_missing_dependency"
            return None, f"{path.name}: {reason}"

        spec = infer_state_dict_spec(
            state_dict=state_dict,
            fallback_input_dim=self._default_transformer_input_dim(),
            fallback_num_classes=len(self.class_names),
        )
        try:
            model = build_three_channel_model(
                transformer_input_dim=spec.transformer_input_dim,
                cnn_input_length=self.cnn_input_length,
                sample_rate=self.model_sample_rate,
                num_classes=spec.num_classes,
            )
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            return model, ""
        except Exception as exc:
            return None, f"{path.name}: build_from_state_dict_failed: {exc}"

    def _load_torch_models(self) -> None:
        target_paths = self._resolve_target_model_paths()
        if not target_paths:
            return

        self.backend_mode = "trained_model_unavailable"
        if importlib.util.find_spec("torch") is None:
            self.torch_load_error = "torch_not_installed"
            return
        try:
            import torch
        except Exception as exc:
            self.torch_load_error = str(exc)
            return

        self.torch_available = True
        loaded: list[Any] = []
        errors: list[str] = []
        for path in target_paths:
            model, err = self._load_single_torch_model(torch_mod=torch, path=path)
            if model is not None:
                loaded.append(model)
            elif err:
                errors.append(err)

        self.torch_models = loaded
        if self.torch_models:
            self.backend_mode = "trained_model"
            self.torch_load_error = ""
        else:
            self.torch_load_error = " | ".join(errors) if errors else "cannot_load_pth"

    def _predict_with_torch(self, feat_row: np.ndarray, cnn_row: np.ndarray | None = None) -> dict[str, float] | None:
        if not self.torch_models or not self.torch_available:
            return None

        import torch

        probs_acc: list[np.ndarray] = []
        x_feat = torch.tensor(feat_row.astype(np.float32), dtype=torch.float32)
        x_cnn = torch.tensor(cnn_row.astype(np.float32), dtype=torch.float32) if cnn_row is not None else None

        for model in self.torch_models:
            try:
                with torch.no_grad():
                    if x_cnn is not None:
                        try:
                            out = model(x_feat, x_cnn)
                        except TypeError:
                            out = model(x_feat)
                    else:
                        out = model(x_feat)
            except Exception:
                continue

            if isinstance(out, (list, tuple)):
                out = out[0]
            if hasattr(out, "detach"):
                arr = out.detach().cpu().numpy()
            else:
                arr = np.asarray(out)
            arr = np.asarray(arr, dtype=np.float32).reshape(1, -1)
            if arr.shape[1] < 2:
                continue

            n_cls = min(arr.shape[1], len(self.class_names))
            arr = arr[:, :n_cls]
            if np.all(arr >= 0) and np.allclose(np.sum(arr, axis=1), 1.0, atol=1e-2):
                p = arr[0]
            else:
                ex = np.exp(arr - np.max(arr, axis=1, keepdims=True))
                p = (ex / np.sum(ex, axis=1, keepdims=True))[0]
            probs_acc.append(p.astype(np.float32))

        if not probs_acc:
            return None
        mean_p = np.mean(np.vstack(probs_acc), axis=0)
        mean_p = mean_p / (np.sum(mean_p) + 1e-10)
        labels = self.class_names[: mean_p.shape[0]]
        return {k: round(float(v), 4) for k, v in zip(labels, mean_p)}

    def _heuristic_probs(self, feat: np.ndarray, meta: dict[str, Any], mode: str = "normal") -> dict[str, float]:
        bpm = float(meta["bpm_estimate"])
        quality = float(meta["quality_score"])
        regular = float(meta["rhythm_regular_score"])
        dom = float(meta.get("dominant_freq_hz", 0.0))
        mid_r = float(meta.get("mid_band_ratio", 0.0))
        high_r = float(meta.get("high_band_ratio", 0.0))

        out_of_range = 0.0
        if bpm < 55:
            out_of_range = min(1.0, (55 - bpm) / 25.0)
        elif bpm > 105:
            out_of_range = min(1.0, (bpm - 105) / 35.0)
        irregular = 1.0 - regular
        quality_penalty = 1.0 - quality
        murmur = float(np.clip(0.5 * mid_r + 0.3 * high_r + 0.2 * (1.0 if dom >= 160.0 else 0.0), 0.0, 1.0))

        if mode == "sensitive":
            risk = float(np.clip(0.50 * murmur + 0.25 * irregular + 0.15 * out_of_range + 0.10 * quality_penalty, 0.0, 0.97))
        else:
            risk = float(np.clip(0.35 * murmur + 0.35 * irregular + 0.20 * out_of_range + 0.10 * quality_penalty, 0.0, 0.95))

        normal = float(np.clip(1.0 - risk, 0.05, 0.95))
        abnormal = 1.0 - normal
        return {
            "N": round(normal, 4),
            "MVP": round(abnormal * 0.45, 4),
            "MS": round(abnormal * 0.22, 4),
            "MR": round(abnormal * 0.18, 4),
            "AS": round(abnormal * 0.15, 4),
        }

    def _recommendations(self, label: str, meta: dict[str, Any]) -> list[str]:
        recs: list[str] = []
        bpm = float(meta["bpm_estimate"])
        if label == "N":
            recs.append("当前结果相对稳定，建议固定时间重复测量观察趋势。")
        else:
            recs.append("建议携带本次记录咨询心内科医生进行进一步评估。")
        if bpm < 55 or bpm > 105:
            recs.append("检测到心率偏离静息常见范围，建议休息后复测。")
        if float(meta["quality_score"]) < 0.55:
            recs.append("信号质量偏低，建议在安静环境重新录制。")
        if not recs:
            recs.append("请继续保持规律作息与适量运动。")
        return recs

    def _load_metrics(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        path = self.model_dir / "cross_validation_results.csv"
        if not path.exists():
            return result
        try:
            df = pd.read_csv(path)
            if "accuracy" in df.columns:
                result["cv_accuracy_mean"] = round(float(df["accuracy"].mean()), 4)
            if "auc" in df.columns:
                result["cv_auc_mean"] = round(float(df["auc"].mean()), 4)
            if "f1" in df.columns:
                result["cv_f1_mean"] = round(float(df["f1"].mean()), 4)
        except Exception:
            return result
        return result

    def _local_ai_insight(self, result: dict[str, Any]) -> str:
        label = result["class_label"]
        conf = float(result["confidence"]) * 100
        m = result["metrics"]
        return (
            f"健康小助手判断：{label}（置信度约 {conf:.1f}%）。"
            f" 心率约 {m['bpm_estimate']} BPM，节律规则度 {m['rhythm_regular_score']}，"
            f"主频约 {m.get('dominant_freq_hz', 0)} Hz。"
            " 本结果仅供健康参考，不替代临床诊断。"
        )

    def _build_llm_payload_input(self, result: dict[str, Any]) -> dict[str, Any]:
        m = result["metrics"]
        return {
            "status_label": result["status_label"],
            "class_label": result["class_label"],
            "confidence": result["confidence"],
            "class_probs": result["class_probs"],
            "time_domain": {
                "bpm_estimate": m["bpm_estimate"],
                "duration_sec": m["duration_sec"],
                "rhythm_regular_score": m["rhythm_regular_score"],
                "noise_db": m["noise_db"],
            },
            "frequency_domain": {
                "dominant_freq_hz": m.get("dominant_freq_hz"),
                "low_band_ratio": m.get("low_band_ratio"),
                "mid_band_ratio": m.get("mid_band_ratio"),
                "high_band_ratio": m.get("high_band_ratio"),
            },
            "findings": result["findings"],
        }

    def _llm_chat_url(self) -> str:
        return self.llm_base_url.rstrip("/") + "/chat/completions"

    def _sanitize_assistant_text(self, text: str, max_len: int = 520) -> str:
        cleaned = text.strip().replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
        cleaned = re.sub(r"(?m)^\s*[#>\-*]+\s*", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*\d+\s*[\.\)\-、:：]\s*", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*[•●◦◆◇]+\s*", "", cleaned)
        cleaned = cleaned.replace("|", " ")
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\b(?:qwen[\w.\-]*|kimi[\w.\-]*|moonshot[\w.\-]*)\b", "健康小助手", cleaned, flags=re.IGNORECASE)
        # Remove most emoji/symbol clutter to keep medical text readable.
        cleaned = re.sub(r"[\U0001F300-\U0001FAFF]", "", cleaned)
        lines: list[str] = []
        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.fullmatch(r"[\W_]+", line):
                continue
            lines.append(line)
        cleaned = "\n".join(lines) if lines else cleaned
        return cleaned[:max_len].strip()

    def _format_summary_sections(self, obj: dict[str, Any]) -> str:
        overall = self._sanitize_assistant_text(str(obj.get("overall", "")), max_len=140)
        rhythm = self._sanitize_assistant_text(str(obj.get("rhythm", "")), max_len=140)
        spectrum = self._sanitize_assistant_text(str(obj.get("spectrum", "")), max_len=140)
        advice = self._sanitize_assistant_text(str(obj.get("advice", "")), max_len=140)
        lines: list[str] = []
        if overall:
            lines.append(f"总体判断：{overall}")
        if rhythm:
            lines.append(f"时域节律：{rhythm}")
        if spectrum:
            lines.append(f"频域特征：{spectrum}")
        if advice:
            lines.append(f"后续建议：{advice}")
        return "\n".join(lines).strip()

    def _remote_chat(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> tuple[bool, str]:
        if not self.llm_remote_enabled or not self.llm_api_key:
            return False, ""
        payload = {
            "model": self.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            res = requests.post(
                self._llm_chat_url(),
                headers={
                    "Authorization": f"Bearer {self.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.llm_timeout_sec,
            )
            if res.status_code != 200:
                return False, ""
            data = res.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if not content:
                return False, ""
            return True, content
        except Exception:
            return False, ""

    def _call_bailian(self, result: dict[str, Any]) -> str:
        if not self.llm_remote_enabled or not self.llm_api_key:
            return self._local_ai_insight(result)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是健康小助手。"
                    "只返回JSON，不要markdown，不要代码块，不要暴露模型名称。"
                ),
            },
            {
                "role": "user",
                "content": (
                    "请基于心音结构化结果输出JSON，字段仅包含："
                    "overall, rhythm, spectrum, advice。"
                    "每个字段1句话，医学谨慎，中文，不超过45字。"
                    f" 数据：{self._build_llm_payload_input(result)}"
                ),
            },
        ]
        ok, content = self._remote_chat(messages=messages, temperature=0.25, max_tokens=240)
        if not ok:
            return self._local_ai_insight(result)
        obj = self._extract_json(content)
        if obj:
            formatted = self._format_summary_sections(obj)
            if formatted:
                return formatted
        cleaned = self._sanitize_assistant_text(content, max_len=560)
        if cleaned:
            return cleaned
        return self._local_ai_insight(result)

    def _extract_json(self, text: str) -> dict[str, Any] | None:
        raw = text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        candidates: list[str] = [raw]
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            candidates.append(m.group(0))
        if (
            ("suggested_label" in raw or "risk_level" in raw or "reason" in raw or "advice" in raw)
            and "{" not in raw
            and "}" not in raw
        ):
            candidates.append("{" + raw.strip().strip(",") + "}")

        for c in candidates:
            for trial in (c, c.replace("'", '"')):
                try:
                    obj = json.loads(trial)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
        return None

    def _extract_assist_fields(self, text: str) -> dict[str, Any] | None:
        if not text.strip():
            return None
        raw = text.replace("\r\n", "\n").replace("\r", "\n")

        def _pick(key: str, next_keys: list[str]) -> str:
            m = re.search(rf'"?{key}"?\s*[:：]\s*', raw, flags=re.IGNORECASE)
            if not m:
                return ""
            start = m.end()
            end = len(raw)
            tail = raw[start:]
            for nk in next_keys:
                m2 = re.search(rf'"?{nk}"?\s*[:：]\s*', tail, flags=re.IGNORECASE)
                if m2:
                    end = min(end, start + m2.start())
            value = raw[start:end].strip().strip(",").strip()
            value = value.strip('"').strip("'").strip()
            return value

        label = _pick("suggested_label", ["risk_level", "reason", "advice"]).upper()
        risk = _pick("risk_level", ["suggested_label", "reason", "advice"]).lower()
        reason = _pick("reason", ["advice", "suggested_label", "risk_level"])
        advice = _pick("advice", ["reason", "suggested_label", "risk_level"])

        if not any([label, risk, reason, advice]):
            return None
        return {
            "suggested_label": label,
            "risk_level": risk,
            "reason": reason,
            "advice": advice,
        }

    def _call_bailian_assist(self, result: dict[str, Any]) -> dict[str, Any]:
        if not self.llm_remote_enabled or not self.llm_api_key:
            return {
                "enabled": False,
                "used_remote": False,
                "suggested_label": "",
                "risk_level": "",
                "reason": "健康小助手当前使用本地模式。",
                "advice": "",
                "applied": False,
            }

        messages = [
            {
                "role": "system",
                "content": "你是健康小助手。只返回JSON，不要markdown，不要暴露模型信息。",
            },
            {
                "role": "user",
                "content": (
                    "基于结构化结果输出JSON。"
                    "字段: suggested_label(N/MVP/MS/MR/AS/UNCERTAIN), risk_level(low/medium/high), reason, advice。"
                    "reason和advice必须是中文完整句子，不要英文键值解释。"
                    f" 数据: {self._build_llm_payload_input(result)}"
                ),
            },
        ]
        ok, content = self._remote_chat(messages=messages, temperature=0.1, max_tokens=180)
        if not ok:
            return {
                "enabled": False,
                "used_remote": True,
                "suggested_label": "",
                "risk_level": "",
                "reason": "健康小助手云端判读暂不可用，已保留本地模型结果。",
                "advice": "",
                "applied": False,
            }

        obj = self._extract_json(content)
        if not obj:
            obj = self._extract_assist_fields(content)
        if not obj:
            return {
                "enabled": True,
                "used_remote": True,
                "suggested_label": "UNCERTAIN",
                "risk_level": "medium",
                "reason": "健康小助手未返回规范复核结论，建议结合本地结果并复测。",
                "advice": "请将收音设备放在图中 M 处（二尖瓣区），安静环境连续录制 5-10 秒后复测。",
                "applied": False,
            }

        label = str(obj.get("suggested_label", "")).upper().strip()
        if label not in {"N", "MVP", "MS", "MR", "AS", "UNCERTAIN"}:
            label = "UNCERTAIN"
        reason = self._sanitize_assistant_text(str(obj.get("reason", "")), max_len=240)
        advice = self._sanitize_assistant_text(str(obj.get("advice", "")), max_len=240)
        if not reason or re.search(r"(suggested_label|risk_level|reason|advice)", reason, flags=re.IGNORECASE):
            reason = "复核结果尚不稳定，建议结合本地模型结果与临床情况综合判断。"
        if not advice or re.search(r"(suggested_label|risk_level|reason|advice)", advice, flags=re.IGNORECASE):
            advice = "请将收音设备放在图中 M 处（二尖瓣区），安静环境连续录制 5-10 秒后复测。"
        return {
            "enabled": True,
            "used_remote": True,
            "suggested_label": label,
            "risk_level": str(obj.get("risk_level", "medium")).lower().strip(),
            "reason": reason,
            "advice": advice,
            "applied": False,
        }

    def apply_llm_fusion(self, result: dict[str, Any], assist: dict[str, Any]) -> dict[str, Any]:
        if not self.llm_fusion_enabled or not assist.get("enabled"):
            return result
        suggested = assist.get("suggested_label", "")
        if suggested in {"", "UNCERTAIN"}:
            return result
        if result.get("class_label") == "N" and suggested != "N" and float(result.get("confidence", 0.0)) <= 0.9:
            result["primary_class_label"] = result["class_label"]
            result["primary_status_label"] = result["status_label"]
            result["class_label"] = suggested
            result["status_label"] = "建议复查"
            result["fusion_note"] = "健康小助手提示：为安全起见，建议结合临床复查。"
            assist["applied"] = True
        return result

    def generate_ai_summary(self, result: dict[str, Any]) -> str:
        return self._call_bailian(result)

    def generate_llm_assist(self, result: dict[str, Any]) -> dict[str, Any]:
        return self._call_bailian_assist(result)

    def generate_chat_reply(self, message: str, context: str = "") -> dict[str, Any]:
        text = (message or "").strip()
        if not text:
            return {"ok": False, "reply": "健康小助手未收到问题，请重新输入。", "used_remote": False}

        messages = [
            {
                "role": "system",
                "content": (
                    "你是健康小助手。回答风格：中文、简洁、友好、医学谨慎。"
                    "不做确诊，不暴露真实模型名称。"
                    "只输出纯文本，不用markdown、序号、星号、emoji。"
                ),
            },
        ]
        if context.strip():
            messages.append({"role": "user", "content": f"已知上下文：{context[:800]}"})
        messages.append({"role": "user", "content": text})

        ok, content = self._remote_chat(messages=messages, temperature=0.35, max_tokens=420)
        if ok:
            reply = self._sanitize_assistant_text(content, max_len=1200)
            if reply:
                lines = [x.strip() for x in reply.splitlines() if x.strip()]
                if len(lines) > 6:
                    reply = "\n".join(lines[:6])
                return {"ok": True, "reply": reply, "used_remote": True}

        fallback = (
            "健康小助手暂时无法连接云端。"
            "你可以继续提问，我会基于当前分析结果给出本地建议。"
        )
        return {"ok": True, "reply": fallback, "used_remote": False}

    def predict_from_file(self, audio_path: Path, include_ai_summary: bool = True, mode: str = "normal") -> dict[str, Any]:
        feat_legacy, meta = extract_74_features(audio_path=audio_path)
        model_feat = feat_legacy.astype(np.float32)
        model_cnn: np.ndarray | None = None

        if self.feature_strategy != "legacy":
            try:
                feat_tc, cnn_tc = build_training_compatible_inputs(
                    audio_path=audio_path,
                    sample_rate=self.model_sample_rate,
                    target_cnn_length=self.cnn_input_length,
                    expected_feature_length=self._default_transformer_input_dim(),
                )
                model_feat = feat_tc.astype(np.float32)
                model_cnn = cnn_tc.astype(np.float32)
            except Exception as exc:
                if not self.torch_load_error:
                    self.torch_load_error = f"training_compatible_prepare_failed: {exc}"

        feat_row = model_feat.reshape(1, -1)
        if self.scaler is not None:
            feat_row = self.scaler.transform(feat_row)

        cnn_row: np.ndarray | None = None
        if self.torch_models and self.torch_available:
            try:
                if model_cnn is None:
                    cnn_signal = extract_cnn_inference_input(
                        audio_path=audio_path,
                        target_sr=self.model_sample_rate,
                        target_length=self.cnn_input_length,
                    )
                    model_cnn = cnn_signal
                cnn_row = model_cnn.reshape(1, -1)
            except Exception as exc:
                if not self.torch_load_error:
                    self.torch_load_error = f"cnn_input_prepare_failed: {exc}"

        probs = self._predict_with_torch(feat_row, cnn_row=cnn_row)
        if probs is None:
            probs = self._heuristic_probs(feat=feat_row[0], meta=meta, mode=mode)
            if self.backend_mode != "trained_model":
                self.backend_mode = "heuristic_fallback"

        labels = list(probs.keys())
        best = max(labels, key=lambda x: probs[x])
        confidence = float(probs[best])
        result_label = "心律正常" if best == "N" else "建议复查"

        findings = [
            {
                "name": "节律规则性",
                "value": "良好" if meta["rhythm_regular_score"] >= 0.65 else "需关注",
                "ok": meta["rhythm_regular_score"] >= 0.65,
            },
            {
                "name": "信号质量",
                "value": "高" if meta["quality_score"] >= 0.7 else "中等",
                "ok": meta["quality_score"] >= 0.6,
            },
            {
                "name": "心率估计",
                "value": f"{meta['bpm_estimate']} BPM",
                "ok": 55 <= float(meta["bpm_estimate"]) <= 105,
            },
            {
                "name": "主频峰值",
                "value": f"{meta['dominant_freq_hz']} Hz",
                "ok": float(meta["dominant_freq_hz"]) <= 180,
            },
            {
                "name": "频段占比",
                "value": f"{meta['low_band_ratio']}/{meta['mid_band_ratio']}/{meta['high_band_ratio']}",
                "ok": float(meta["high_band_ratio"]) <= 0.45,
            },
        ]

        result = {
            "status_label": result_label,
            "class_label": best,
            "confidence": round(confidence, 4),
            "class_probs": probs,
            "metrics": meta,
            "findings": findings,
            "recommendations": self._recommendations(best, meta),
            "model_profile": {
                "backend_mode": self.backend_mode,
                "scaler_loaded": self.scaler_loaded,
                "model_dir": str(self.model_dir),
                "torch_available": self.torch_available,
                "torch_models_loaded": len(self.torch_models),
                "torch_model_source": self.torch_model_source,
                "torch_load_error": self.torch_load_error,
                "feature_strategy": self.feature_strategy,
                "cnn_input_length": self.cnn_input_length,
                "model_sample_rate": self.model_sample_rate,
                **self.metrics_cache,
            },
        }
        if include_ai_summary:
            result["ai_summary"] = self._call_bailian(result)
        return result
