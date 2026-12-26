#!/usr/bin/env bash
cd "/home/orangepi/SenseVoiceSmall-RKNN2"

# Prefer ES8388 PulseAudio sink for OrangePi 5 Plus speaker/headset output.
if command -v pactl >/dev/null 2>&1; then
    pactl set-default-sink alsa_output.platform-es8388-sound.stereo-fallback >/dev/null 2>&1 || true
fi

exec python3 "/home/orangepi/SenseVoiceSmall-RKNN2/stt_wav_rknn_gui_v0_5_3.py"
