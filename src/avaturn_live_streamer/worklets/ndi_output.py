# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
NDI output worklet for the interactive local streamer.

Provides the lowest-latency path from the AVTR-1 renderer to Resolume (or any
other NDI consumer) by sending native 25 fps video + per-frame audio directly
over NDI. No WebRTC, no browser, no extra encoding hops.

Usage (from the interactive demo):
    pixi run -e streamer python scripts/run_local_stream.py --ndi --ndi-name "AVTR-1"

Then in Resolume: right-click Sources → NDI → pick "AVTR-1".

Requirements:
    - Official NDI SDK installed (https://ndi.video)
    - `pip install ndi-python` (or pixi add in streamer env)
    - On Linux: `sudo apt install avahi-daemon && sudo systemctl enable --now avahi-daemon`

The worklet subscribes to the same VideoFrameGenerated events as the WebRTC
path, so both outputs can be active simultaneously if desired.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import numpy as np

from avaturn_live_streamer import constant
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import Shutdown, VideoFrameGenerated
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.exceptions import async_log_entry_exit

_LOGGER = get_logger()

# Try to import ndi-python. We keep the whole module import-safe so the
# rest of the streamer continues to work when ndi-python is not installed.
try:
    import ndi  # type: ignore[import-not-found]
except ImportError:
    ndi = None  # type: ignore[assignment]


# NDI likes 48 kHz for best compatibility with broadcast/VJ tools.
NDI_AUDIO_SAMPLE_RATE = 48_000
NDI_AUDIO_CHANNELS = 1


def _is_ndi_available() -> bool:
    return ndi is not None


def _yuv_i420_to_bgra(buffer: bytes, width: int, height: int) -> np.ndarray:
    """
    Convert the renderer's YUV I420 bytes into a BGRA numpy array suitable
    for NDI. Uses PyAV (already a streamer dependency) for fast libswscale
    conversion.
    """
    import av  # local import so the module stays importable without av too

    arr = np.frombuffer(buffer, dtype=np.uint8).reshape(height * 3 // 2, width)
    vf = av.VideoFrame.from_ndarray(arr, format="yuv420p")
    # This triggers a high-quality CPU color conversion via libswscale.
    bgra = vf.to_ndarray(format="bgra")
    return bgra


def _audio_to_ndi_float32(audio: SpeechBuffer) -> np.ndarray:
    """
    Resample the per-frame avatar audio (typically 16 kHz int16 mono) to
    48 kHz float32 in the range [-1.0, 1.0], which is what NDI expects.
    """
    if audio.is_empty or len(audio._buffer) == 0:
        # Return a tiny silent buffer so we keep the audio stream alive.
        # NDI is happier with continuous audio.
        samples = np.zeros(
            int(NDI_AUDIO_SAMPLE_RATE * float(constant.FRAME_DURATION)), dtype=np.float32
        )
        return samples

    resampled = audio.resample(NDI_AUDIO_SAMPLE_RATE)
    # Convert int16 -> float32 -1..1
    return (resampled._buffer.astype(np.float32)) / 32768.0


class NDIOutputWorklet:
    """
    Event-bus worklet that emits every rendered frame + its driving audio
    over NDI as soon as it is produced by the renderer.

    This is the recommended path when you need the absolute lowest latency
    into Resolume Arena / Avenue, vMix, OBS, etc.
    """

    def __init__(self, source_name: str = "AVTR-1") -> None:
        self.source_name = source_name
        self._sender: Any = None
        self._initialized = False

    @async_log_entry_exit
    async def run(self, bus: EventBus, clocks: StreamClocks) -> None:
        if not _is_ndi_available():
            _LOGGER.error(
                "NDI output requested but ndi-python is not installed. "
                "Install the NDI SDK from https://ndi.video then run: pip install ndi-python"
            )
            bus.ready()   # Must always signal ready, even if we're bailing out
            return

        # Initialize the NDI library (safe to call multiple times in theory,
        # but we only do it from this worklet).
        if not ndi.initialize():
            _LOGGER.error("Failed to initialize NDI library")
            bus.ready()
            return

        send_create = ndi.SendCreate()
        send_create.ndi_name = self.source_name
        # We drive the clock ourselves from the render loop. Setting these
        # to False prevents the SDK from inserting extra pacing/sleep.
        send_create.clock_video = False
        send_create.clock_audio = False

        self._sender = ndi.send_create(send_create)
        if self._sender is None:
            _LOGGER.error("Failed to create NDI sender '%s'", self.source_name)
            ndi.destroy()
            bus.ready()
            return

        self._initialized = True
        _LOGGER.info("NDI sender active: %s (connect from Resolume / vMix / OBS)", self.source_name)

        try:
            async with bus.subscribe(VideoFrameGenerated, Shutdown) as sub:
                bus.ready()

                # Prime the pump: wait for the first real frame so we don't
                # emit an empty NDI source before the avatar is ready.
                first = await sub.get_next()
                if isinstance(first, Shutdown) or first is None:
                    return

                await self._send_ndi_frame(first.frame)

                async for event in sub:
                    if isinstance(event, Shutdown):
                        break
                    if isinstance(event, VideoFrameGenerated):
                        await self._send_ndi_frame(event.frame)
        finally:
            await self._shutdown()

    async def _send_ndi_frame(self, frame: Any) -> None:
        """Convert one AVTR frame (YUV + audio slice) and hand it to NDI."""
        if not self._sender:
            return

        height, width = constant.VIDEO_RESOLUTION

        # Video
        try:
            bgra = _yuv_i420_to_bgra(frame.buffer, width, height)
        except Exception as exc:
            _LOGGER.warning("NDI video conversion failed", error=str(exc))
            return

        video_frame = ndi.VideoFrameV2()
        video_frame.xres = width
        video_frame.yres = height
        video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_BGRA
        video_frame.frame_rate_N = constant.VIDEO_FPS
        video_frame.frame_rate_D = 1
        video_frame.data = bgra
        video_frame.line_stride_in_bytes = bgra.strides[0]

        # Audio (the exact audio that drove this lip-sync frame)
        audio_samples = _audio_to_ndi_float32(frame.audio)

        audio_frame = ndi.AudioFrameV2()
        audio_frame.sample_rate = NDI_AUDIO_SAMPLE_RATE
        audio_frame.no_channels = NDI_AUDIO_CHANNELS
        audio_frame.no_samples = len(audio_samples)
        audio_frame.data = audio_samples
        audio_frame.channel_stride_in_bytes = audio_samples.nbytes  # planar layout for 1ch

        # Send both. Order matters less than keeping them close in time.
        # Because we are on the render thread pacing, this should be smooth.
        try:
            ndi.send_send_video_v2(self._sender, video_frame)
            ndi.send_send_audio_v2(self._sender, audio_frame)
        except Exception as exc:
            _LOGGER.warning("NDI send failed", error=str(exc))

    async def _shutdown(self) -> None:
        if self._sender is not None:
            with suppress(Exception):
                ndi.send_destroy(self._sender)
            self._sender = None

        if self._initialized:
            with suppress(Exception):
                ndi.destroy()
            self._initialized = False

        _LOGGER.info("NDI sender shut down")
