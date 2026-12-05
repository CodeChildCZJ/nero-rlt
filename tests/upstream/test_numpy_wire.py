import unittest
import msgpack
import numpy as np

from nero_rlt import numpy_wire


class NumericWireTest(unittest.TestCase):
    def test_upstream_envelope_compatibility(self):
        value = np.arange(24, dtype=np.float32).reshape(4, 6)
        upstream_envelope = {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": "<f4",
            b"shape": (4, 6),
        }
        decoded = numpy_wire.unpackb(msgpack.packb({"actions": upstream_envelope}))
        np.testing.assert_array_equal(decoded["actions"], value)
        raw = msgpack.unpackb(numpy_wire.packb({"actions": value}))
        self.assertEqual(raw["actions"][b"dtype"], "<f4")
        self.assertEqual(raw["actions"][b"data"], value.tobytes())

    def test_rejects_objects_and_malformed_payload(self):
        with self.assertRaises(ValueError):
            numpy_wire.packb(np.array([object()], dtype=object))
        with self.assertRaises(ValueError):
            numpy_wire.unpackb(
                msgpack.packb({b"__ndarray__": True, b"data": b"short", b"dtype": "<f4", b"shape": [2, 6]})
            )


if __name__ == "__main__":
    unittest.main()
