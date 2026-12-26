#!/usr/bin/env bash
set -euo pipefail
sudo apt-get update
sudo apt-get install -y v4l-utils python3-gi python3-gi-cairo python3-cairo \
  gir1.2-gtk-3.0 gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  python3-numpy python3-opencv gstreamer1.0-tools \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good
printf '\nSystem packages installed. Existing DX-RT / dx_engine / DX-APP installation is required.\n'
