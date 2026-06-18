"""
云端 TTS 提供商抽象层
====================

把第三方云端 TTS（当前：60db）封装成统一接口，让它们走与本地 Qwen3-TTS
完全一致的"逐句生成"管线：每句返回 24kHz 单声道 PCM-16 的 numpy 音频，
由调用方写成 WAV（与本地模型输出格式完全一致），从而复用前端的句子编辑器、
重新生成、合并、字幕、撤销等全部逻辑。

新增一个提供商（例如 ElevenLabs）只需：
  1. 写一个继承 CloudTTSProvider 的类
  2. 在 CLOUD_PROVIDERS 注册表里加一行
其余后端/前端代码无需改动。

API Key 从环境变量读取（支持项目根目录的 .env 文件）：
  SIXTYDB_API_KEY      —— 60db 密钥
  SIXTYDB_BASE_URL     —— 可选，覆盖 60db 接口地址（默认 https://api.60db.ai）
"""

import io
import os
import base64
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

SAMPLE_RATE = 24000  # 与本地 Qwen3-TTS 管线保持一致


# ===== .env 加载（无需 python-dotenv 依赖） =====
def _load_dotenv():
    """读取项目根目录 .env，把未设置的键写入 os.environ（已存在的环境变量优先）。"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception as e:
        print(f"[云端] .env 加载失败（忽略）: {e}")


_load_dotenv()


# ===== 音频工具 =====
def _to_24k_mono(audio: np.ndarray, src_sr: int) -> np.ndarray:
    """转单声道 + 重采样到 24kHz，返回 float32。"""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # 多声道 → 单声道
    audio = audio.astype(np.float32)
    if src_sr != SAMPLE_RATE and len(audio) > 1:
        target_len = max(1, int(round(len(audio) * SAMPLE_RATE / src_sr)))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


def _decode_audio_b64(audio_b64: str) -> np.ndarray:
    """把 base64 音频（WAV/任意 soundfile 可读格式）解码为 24kHz 单声道 float32。"""
    raw = base64.b64decode(audio_b64)
    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    return _to_24k_mono(data, sr)


# ===== 提供商基类 =====
class CloudProviderError(RuntimeError):
    """云端提供商调用错误（携带可读信息，供接口层转成 HTTP 错误）。"""


class CloudTTSProvider:
    id = "base"
    name = "Base"

    def is_configured(self) -> bool:
        """是否已配置（有 API key）。"""
        raise NotImplementedError

    def synthesize(self, text: str, voice_id: str = None, language: str = None, **opts) -> np.ndarray:
        """合成单句，返回 24kHz 单声道 float32 numpy 音频。"""
        raise NotImplementedError

    def list_voices(self) -> list:
        """返回声音列表 [{voice_id, name, language, gender, ...}]。"""
        raise NotImplementedError

    def transcribe(self, file_bytes: bytes, filename: str, **opts) -> dict:
        """语音转文字，返回原始 JSON dict。未实现则抛错。"""
        raise CloudProviderError(f"{self.name} 不支持语音转文字")


# ===== 60db 实现 =====
class SixtyDBProvider(CloudTTSProvider):
    id = "sixtydb"
    name = "60db"

    def __init__(self):
        self.api_key = os.environ.get("SIXTYDB_API_KEY", "").strip()
        self.base_url = os.environ.get("SIXTYDB_BASE_URL", "https://api.60db.ai").rstrip("/")
        self.timeout = float(os.environ.get("SIXTYDB_TIMEOUT", "120"))

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _require(self):
        if requests is None:
            raise CloudProviderError("缺少 requests 依赖，请运行: pip install requests")
        if not self.api_key:
            raise CloudProviderError("未配置 SIXTYDB_API_KEY，请在 .env 中设置")

    def synthesize(self, text: str, voice_id: str = None, language: str = None, **opts) -> np.ndarray:
        self._require()
        payload = {
            "text": text,
            "output_format": "wav",  # 要 WAV，方便统一解码
            "enhance": opts.get("enhance", True),
            "speed": float(opts.get("speed", 1)),
            "stability": float(opts.get("stability", 50)),
            "similarity": float(opts.get("similarity", 75)),
        }
        if voice_id:
            payload["voice_id"] = voice_id

        try:
            resp = requests.post(
                f"{self.base_url}/tts-synthesize",
                headers={**self._headers(), "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise CloudProviderError(f"60db 网络错误: {e}")

        if resp.status_code != 200:
            raise CloudProviderError(f"60db 合成失败 [{resp.status_code}]: {resp.text[:300]}")

        try:
            data = resp.json()
        except ValueError:
            raise CloudProviderError("60db 返回非 JSON 响应")

        if not data.get("success", True):
            raise CloudProviderError(f"60db 合成失败: {data.get('message', '未知错误')}")

        audio_b64 = data.get("audio_base64")
        if not audio_b64:
            raise CloudProviderError("60db 响应缺少 audio_base64")

        return _decode_audio_b64(audio_b64)

    def list_voices(self) -> list:
        self._require()
        try:
            resp = requests.get(
                f"{self.base_url}/myvoices",
                headers=self._headers(),
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise CloudProviderError(f"60db 网络错误: {e}")

        if resp.status_code != 200:
            raise CloudProviderError(f"获取声音列表失败 [{resp.status_code}]: {resp.text[:300]}")

        data = resp.json()
        voices = []
        for v in data.get("data", []):
            labels = v.get("labels", {}) or {}
            voices.append({
                "voice_id": v.get("voice_id"),
                "name": v.get("name", v.get("voice_id")),
                "category": v.get("category"),
                "model": v.get("model"),
                "language": labels.get("language_name") or labels.get("language"),
                "gender": labels.get("gender"),
                "accent": labels.get("accent"),
                "description": v.get("description"),
            })
        return voices

    def transcribe(self, file_bytes: bytes, filename: str, **opts) -> dict:
        self._require()
        form = {}
        if opts.get("language"):
            form["language"] = opts["language"]
        if opts.get("diarize"):
            form["diarize"] = "true"
        if opts.get("context"):
            form["context"] = opts["context"]
        if opts.get("return_timestamps"):
            form["return_timestamps"] = opts["return_timestamps"]

        files = {"file": (filename or "audio.wav", file_bytes)}
        try:
            resp = requests.post(
                f"{self.base_url}/stt",
                headers=self._headers(),
                data=form,
                files=files,
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise CloudProviderError(f"60db 网络错误: {e}")

        if resp.status_code != 200:
            raise CloudProviderError(f"语音转文字失败 [{resp.status_code}]: {resp.text[:300]}")
        return resp.json()


# ===== 注册表 =====
# 新增提供商：写一个 CloudTTSProvider 子类，在此处加一行即可。
CLOUD_PROVIDERS = {
    SixtyDBProvider.id: SixtyDBProvider(),
    # "elevenlabs": ElevenLabsProvider(),  # 未来扩展
}


def get_cloud_provider(provider_id: str) -> CloudTTSProvider:
    provider = CLOUD_PROVIDERS.get(provider_id)
    if provider is None:
        raise CloudProviderError(f"未知的云端提供商: {provider_id}")
    return provider


def list_provider_status() -> list:
    """返回所有云端提供商及其配置状态，供前端探测。"""
    return [
        {"id": p.id, "name": p.name, "configured": p.is_configured()}
        for p in CLOUD_PROVIDERS.values()
    ]
