# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""
Ultra low-latency NDI output for the renderer.

This module exists so that when the only goal is feeding Resolume (or any
other NDI consumer), the rendered frames can be sent directly from the
renderer process with the absolute minimum number of copies and hops.

When enabled (via NDI_SOURCE_NAME env var), the renderer will emit both
video and the driving audio over NDI immediately after each frame is
produced — before the bytes ever travel over HTTP to the streamer.

This is the lowest latency path currently possible from AVTR-1 to Resolume
when using the existing split renderer + streamer architecture.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import logging

import numpy as np

try:
    import ndi  # type: ignore[import-not-found]
except ImportError:
    ndi = None  # type: ignore[assignment]


_LOGGER = logging.getLogger(__name__)

# Standard for VJ / broadcast tools
NDI_AUDIO_SAMPLE_RATE = 48_000
NDI_AUDIO_CHANNELS = 1

# AVTR-1 always renders at 25 fps, 720x1280 (height, width)
VIDEO_HEIGHT = 720
VIDEO_WIDTH = 1280
VIDEO_FPS = 25


def is_ndi_available() -> bool:
    return ndi is not None


class NDISender:
    """
    Thread-friendly NDI sender.

    Designed to be created once in the renderer lifespan and then fed
    frames from the render worker threads with minimal overhead.
    """

    def __init__(self, source_name: str = "AVTR-1") -> None:
        self.source_name = source_name
        self._sender: Any = None
        self._initialized = False

    def start(self) -> bool:
        if not is_ndi_available():
            _LOGGER.error(
                "NDI output requested but ndi-python is not installed. "
                "Install the NDI SDK from https://ndi.video then: pip install ndi-python"
            )
            return False

        if not ndi.initialize():
            _LOGGER.error("Failed to initialize NDI library")
            return False

        send_create = ndi.SendCreate()
        send_create.ndi_name = self.source_name
        # We control timing from the render loop
        send_create.clock_video = False
        send_create.clock_audio = False

        self._sender = ndi.send_create(send_create)
        if self._sender is None:
            _LOGGER.error("Failed to create NDI sender '%s'", self.source_name)
            ndi.destroy()
            return False

        self._initialized = True
        _LOGGER.info(
            "NDI sender active from renderer (lowest latency path): %s",
            self.source_name,
        )
        return True

    def send_frame(
        self,
        frame_bytes: bytes,
        *,
        audio_bytes: bytes | None = None,
        sample_rate: int = 16_000,
    ) -> None:
        """
        Send one video frame + optional associated audio to NDI.

        This is safe to call from the render worker threads.
        """
        if not self._sender:
            return

        # Video: the renderer always gives us YUV I420 at this point
        try:
            yuv = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(
                VIDEO_HEIGHT * 3 // 2, VIDEO_WIDTH
            )
            # Convert to BGRA for broad NDI compatibility (fast enough at 720p25)
            import av

            vf = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
            bgra = vf.to_ndarray(format="bgra")
        except Exception as exc:
            _LOGGER.warning("NDI video conversion failed", error=str(exc))
            return

        video_frame = ndi.VideoFrameV2()
        video_frame.xres = VIDEO_WIDTH
        video_frame.yres = VIDEO_HEIGHT
        video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_BGRA
        video_frame.frame_rate_N = VIDEO_FPS
        video_frame.frame_rate_D = 1
        video_frame.data = bgra
        video_frame.line_stride_in_bytes = bgra.strides[0]

        ndi.send_send_video_v2(self._sender, video_frame)

        # Audio (best effort — slice of the driving audio for this frame)
        if audio_bytes:
            try:
                self._send_audio(audio_bytes, sample_rate)
            except Exception as exc:
                _LOGGER.warning("NDI audio send failed", error=str(exc))

    def _send_audio(self, audio_bytes: bytes, sample_rate: int) -> None:
        if not audio_bytes:
            return

        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # Resample to 48 kHz if needed (cheap at these sizes)
        if sample_rate != NDI_AUDIO_SAMPLE_RATE:
            import soxr

            samples = soxr.resample(
                samples, sample_rate, NDI_AUDIO_SAMPLE_RATE, quality="QQ"
            ).astype(np.float32)

        audio_frame = ndi.AudioFrameV2()
        audio_frame.sample_rate = NDI_AUDIO_SAMPLE_RATE
        audio_frame.no_channels = NDI_AUDIO_CHANNELS
        audio_frame.no_samples = len(samples)
        audio_frame.data = samples
        audio_frame.channel_stride_in_bytes = samples.nbytes

        ndi.send_send_audio_v2(self._sender, audio_frame)

    def close(self) -> None:
        if self._sender is not None:
            with suppress(Exception):
                ndi.send_destroy(self._sender)
            self._sender = None

        if self._initialized:
            with suppress(Exception):
                ndi.destroy()
            self._initialized = False

        _LOGGER.info("Renderer NDI sender shut down")


# Simple module-level singleton so the FastAPI app can easily enable it
_sender: NDISender | None = None


def get_ndi_sender() -> NDISender | None:
    """Return the active renderer NDI sender, if NDI output is enabled."""
    return _sender


def maybe_enable_ndi(source_name: str | None = None) -> bool:
    """
    Idempotent helper called from the renderer lifespan.

    Returns True if NDI was successfully enabled.
    """
    global _sender

    if _sender is not None:
        return True

    name = source_name or "AVTR-1"
    _sender = NDISender(name)
    if _sender.start():
        return True
    else:
        _sender = None
        return False


def shutdown_ndi() -> None:
    global _sender
    if _sender is not None:
        _sender.close()
        _sender = None
