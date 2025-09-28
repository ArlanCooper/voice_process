#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 FunASR + Silero-VAD 的“句级”实时语音识别 Demo。
当检测到连续 SILENCE_SECONDS 静音后，将缓存音频送入 ASR 模型进行整句识别。
"""

from __future__ import annotations

import os
from typing import Dict, Tuple, List

import numpy as np
import torch
import torchaudio
import gradio as gr
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from silero_vad import load_silero_vad, get_speech_timestamps
from loguru import logger

# -------------------- 常量配置 --------------------
SAMPLE_RATE: int = 16_000
CHUNK_SECONDS: float = 1.0
CHUNK_SIZE: int = int(SAMPLE_RATE * CHUNK_SECONDS)

SILENCE_SECONDS: float = 1.0
SILENCE_CHUNKS: int = int(SILENCE_SECONDS / CHUNK_SECONDS)

# ASR 模型路径，建议通过环境变量注入
ASR_MODEL_PATH: str = os.getenv("ASR_MODEL_PATH", "/home/octopus/data/llm_list/SenseVoiceSmall")
DEVICE: str = "cuda:3"

# VAD 阈值参数
VAD_THRESHOLD: float = 0.7
VAD_MIN_SPEECH_MS: int = 250
VAD_MIN_SILENCE_MS: int = 500
VAD_WINDOW_SAMPLES: int = 512


# -------------------- 工具函数 --------------------
def audio_to_tensor(audio: Tuple[int, np.ndarray]) -> np.ndarray:
    """
    将 Gradio 返回的 (sample_rate, waveform) 统一成 16k 单通道 float32 numpy 数组。

    Args:
        audio: (sr, waveform)，其中 waveform 可能为 int16/float32，立体声或单通道。

    Returns:
        一维 float32 numpy 数组，采样率 16k。
    """
    sr, y = audio

    # 1. 类型转换与归一化
    if y.dtype != np.float32:
        y = y.astype(np.float32)
        if y.max() > 1.0:          # 表明是 int16 范围
            y /= 32768.0

    # 2. 立体声 -> 单通道
    if y.ndim > 1:
        y = y.mean(axis=1)

    # 3. 重采样
    y_tensor = torch.from_numpy(y)
    if sr != SAMPLE_RATE:
        y_tensor = torchaudio.functional.resample(
            y_tensor, orig_freq=sr, new_freq=SAMPLE_RATE
        )

    return y_tensor.numpy()


def is_speech(chunk: np.ndarray) -> bool:
    """
    使用 Silero-VAD 判断当前 chunk 是否包含有效语音。

    Returns:
        True  -> 有语音
        False -> 静音
    """
    speech_ts: List[dict] = get_speech_timestamps(
        torch.from_numpy(chunk).float(),
        vad_model,
        sampling_rate=SAMPLE_RATE,
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=VAD_MIN_SPEECH_MS,
        min_silence_duration_ms=VAD_MIN_SILENCE_MS,
        window_size_samples=VAD_WINDOW_SAMPLES,
        return_seconds=True,
    )
    logger.info(f"speech_ts is {speech_ts}")
    logger.debug(f"VAD 返回片段数: {len(speech_ts)}")
    return len(speech_ts) > 0


def asr_once(waveform: np.ndarray) -> str:
    """
    将整段音频送入 FunASR 进行识别。

    Args:
        waveform: 一维 float32 numpy 数组，采样率 16k。

    Returns:
        识别文本，可能为空。
    """
    # FunASR 需要 int16 bytes
    pcm_bytes = (waveform * 32767).astype(np.int16).tobytes()
    try:
        res = asr_model.generate(input=pcm_bytes)
        if not res:
            return ""
        text = rich_transcription_postprocess(res[0]["text"])
        logger.debug(f"ASR 结果: {text}")
        return text
    except Exception as exc:
        logger.exception(f"ASR 识别异常: {exc}")
        return ""


# -------------------- 状态管理 --------------------
class StreamState:
    """管理音频缓存、静音计数与识别结果。"""

    def __init__(self) -> None:
        self.buffer: List[np.ndarray] = []
        self.silence_chunks: int = 0
        self.text: str = ""

    def reset(self) -> None:
        self.buffer.clear()
        self.silence_chunks = 0

    def append_audio(self, chunk: np.ndarray) -> None:
        self.buffer.append(chunk)

    def concat_audio(self) -> np.ndarray:
        """将缓存的所有 chunk 拼接成一整段音频。"""
        return np.concatenate(self.buffer) if self.buffer else np.array([], dtype=np.float32)


# -------------------- Gradio 流式回调 --------------------
def process_stream(
    audio: Tuple[int, np.ndarray] | None, state: StreamState
) -> Tuple[StreamState, str]:
    """
    Gradio 每次推流会调用此函数。

    Returns:
        (更新后的 state, 当前识别文本)
    """
    if audio is None:
        return state, state.text

    # 1. 格式统一
    chunk = audio_to_tensor(audio)

    # 2. 缓存 & VAD
    state.append_audio(chunk)
    if is_speech(chunk):
        state.silence_chunks = 0
    else:
        state.silence_chunks += 1
    logger.info(f"state.silence_chunks is {state.silence_chunks}")

    # 3. 检测到足够静音 -> 整句识别
    if state.silence_chunks >= SILENCE_CHUNKS and state.buffer:
        whole = state.concat_audio()
        text = asr_once(whole)
        state.text += text + " "
        state.reset()

    return state, state.text


# -------------------- 模型初始化 --------------------
def init_models() -> Tuple[AutoModel, torch.nn.Module]:
    logger.info("加载 ASR 模型...")
    asr = AutoModel(model=ASR_MODEL_PATH, device=DEVICE, disable_update=True)

    logger.info("加载 VAD 模型...")
    vad = load_silero_vad()

    return asr, vad


asr_model, vad_model = init_models()


# -------------------- Gradio UI --------------------
def make_gradio_demo() -> gr.Blocks:
    with gr.Blocks(title="句级语音识别") as demo:
        gr.Markdown("## 🎤 句级语音识别（VAD 断句 + FunASR）")
        state = gr.State(value=StreamState())
        mic = gr.Audio(
            sources=["microphone"],
            type="numpy",
            streaming=True,
            label="请说话",
        )
        output = gr.Textbox(label="识别结果", lines=5, max_lines=10)

        mic.stream(
            fn=process_stream,
            inputs=[mic, state],
            outputs=[state, output],
            stream_every=0.5,
            time_limit=600,  # 10 分钟自动停止，防止显存泄漏
        )

    return demo


# -------------------- 入口 --------------------
if __name__ == "__main__":
    demo = make_gradio_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=8034,
        share=True
    )
