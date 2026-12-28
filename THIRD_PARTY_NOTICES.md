# Third-Party Notices

ZeroSheen is 100% original clean-room source code released under the MIT License (see `LICENSE`).
It relies on the following open-source Python packages installed via `requirements.txt`:

- **PySide6 (Qt for Python)** — LGPL-3.0 (https://www.qt.io/licensing/)
- **lameenc (LAME MP3 Encoder bindings)** — LGPL-2.1 (https://github.com/chrisstaite/lameenc)
- **NumPy** — BSD-3-Clause (https://numpy.org/)
- **SciPy** — BSD-3-Clause (https://scipy.org/)
- **soundfile (libsndfile)** — BSD-3-Clause / LGPL-2.1 (https://github.com/bastibe/python-soundfile)
- **sounddevice (PortAudio)** — MIT (https://github.com/spatialaudio/python-sounddevice)
- **miniaudio** — MIT / Unlicense (https://github.com/irmen/pyminiaudio)

If you distribute pre-compiled standalone binaries that bundle LGPL libraries (`PySide6`, `lameenc`, `libsndfile`), ensure you include the corresponding LGPL license texts and allow dynamic relinking per the LGPL terms.
