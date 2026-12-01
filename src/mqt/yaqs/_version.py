# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Version information for MQT YAQS."""

from __future__ import annotations

from importlib.metadata import version

__version__ = version("mqt-yaqs")
version_info = tuple(int(part) if part.isdecimal() else part for part in __version__.split("."))
