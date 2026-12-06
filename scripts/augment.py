"""Tăng cường audio khi train (chạy trong DataLoader worker, chỉ dùng numpy/scipy).

Mục tiêu chính là chống bịa chữ trên audio thật: thêm khoảng lặng có nền nhiễu ở hai đầu, tạp âm (nhiễu màu hoặc
tiếng nói lẫn của câu khác trong batch), vang, đổi tốc độ, giả lập điện thoại, đổi âm lượng. noise_only() sinh câu
không có tiếng nói cho nhãn "language None<asr_text>".
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy.signal import fftconvolve, resample_poly


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


class Augmenter:
    def __init__(self, sr: int = 16000, p_pad: float = 0.5, max_pad: float = 1.5, p_noise: float = 0.4,
                 snr: tuple[float, float] = (5, 25), p_babble: float = 0.3, p_rir: float = 0.15,
                 p_speed: float = 0.3, p_tel: float = 0.1, p_gain: float = 0.3, max_len: float = 30.0):
        self.sr, self.p_pad, self.max_pad, self.p_noise, self.snr = sr, p_pad, max_pad, p_noise, snr
        self.p_babble, self.p_rir, self.p_speed, self.p_tel, self.p_gain = p_babble, p_rir, p_speed, p_tel, p_gain
        self.max_len = max_len
        self._pid, self.rng = None, None

    def _r(self) -> np.random.Generator:
        if self._pid != os.getpid():   # mỗi DataLoader worker một bộ sinh số ngẫu nhiên riêng
            self._pid, self.rng = os.getpid(), np.random.default_rng([os.getpid(), time.time_ns() % 2**32])
        return self.rng

    def colored(self, n: int) -> np.ndarray:
        r = self._r()
        x = np.fft.rfft(r.standard_normal(n))
        f = np.arange(len(x), dtype=np.float64)
        f[0] = 1
        x /= f ** (r.choice([0.0, 1.0, 2.0]) / 2)   # trắng / hồng / nâu
        y = np.fft.irfft(x, n)
        return (y / _rms(y)).astype(np.float32)

    def rir(self) -> np.ndarray:
        r = self._r()
        rt60 = r.uniform(0.2, 0.8)
        t = np.arange(int(rt60 * self.sr)) / self.sr
        h = r.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
        h[0] = 1.0
        return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)

    def noise_only(self, dur: float) -> np.ndarray:
        r = self._r()
        n = int(dur * self.sr)
        x = self.colored(n) * 10 ** (r.uniform(-60, -20) / 20)
        if r.random() < 0.3:
            x = fftconvolve(x, self.rir())[:n]
        return x.astype(np.float32)

    def __call__(self, x: np.ndarray, others: list[np.ndarray] | None = None) -> np.ndarray:
        r = self._r()
        x = x.astype(np.float32)
        if r.random() < self.p_speed and len(x) < 0.85 * self.max_len * self.sr:
            x = resample_poly(x, 10, 9) if r.random() < 0.5 else resample_poly(x, 10, 11)   # 0.9x / 1.1x
        if r.random() < self.p_rir:
            g = _rms(x)
            x = fftconvolve(x, self.rir())[:len(x)]
            x *= g / _rms(x)
        speech_rms = _rms(x)
        if r.random() < self.p_pad:
            room = max(0.0, self.max_len - len(x) / self.sr)
            a, b = (min(r.uniform(0, self.max_pad), room / 2) for _ in range(2))
            x = np.concatenate([np.zeros(int(a * self.sr), np.float32), x, np.zeros(int(b * self.sr), np.float32)])
        if r.random() < self.p_noise:
            snr = r.uniform(*self.snr)
            pool = [o for o in (others or []) if len(o) > self.sr]
            if pool and r.random() < self.p_babble:
                k = int(r.integers(1, min(4, len(pool)) + 1))
                nz = np.zeros(len(x), np.float32)
                for o in r.choice(len(pool), size=k, replace=False):
                    o = np.resize(pool[o], len(x))   # lặp lại cho đủ độ dài
                    nz += np.roll(o, int(r.integers(len(x)))) / _rms(o)
                snr += 5   # tiếng nói lẫn: giữ lời chính nổi rõ hơn
            else:
                nz = self.colored(len(x))
            x = x + nz / _rms(nz) * speech_rms * 10 ** (-snr / 20)
        elif r.random() < 0.7:
            x = x + self.colored(len(x)) * 10 ** (r.uniform(-65, -45) / 20)   # nền nhiễu nhẹ, không lặng tuyệt đối
        if r.random() < self.p_tel:
            n = len(x)
            x = resample_poly(resample_poly(x, 1, 2), 2, 1)[:n]   # băng thông 4 kHz như điện thoại
        if r.random() < self.p_gain:
            x = x * 10 ** (r.uniform(-10, 6) / 20)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 0.99:
            x = x * (0.99 / peak)
        return x.astype(np.float32)
