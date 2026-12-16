import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate
from restore import process, RATE


class FakeSeparator:
    def separate_numpy(self, samples, sample_rate):
        return {"Vocals": samples * 0.6}


class TestRestore(unittest.TestCase):
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root / "Тест записи.wav"
            x = np.random.default_rng(42).normal(0, 0.1, RATE + 137).astype("float32")
            wavfile.write(src, RATE, x)
            for noise in (0, 5):
                dest = root / str(noise)
                process(src, dest, FakeSeparator(), noise)
                files = list((dest / src.name).glob("*.wav"))
                self.assertEqual(len(files), 5)
                for path in files:
                    rate, y = wavfile.read(path)
                    self.assertEqual(rate, RATE)
                    self.assertEqual(y.shape, (len(x), 2))
                    self.assertEqual(y.dtype, np.float32)
                    self.assertEqual(correlate(y[:, 0], x).argmax(), len(x)-1, path)
                with self.assertRaises(FileExistsError):
                    process(src, dest, FakeSeparator(), noise)
