import threading
import unittest

import numpy as np
from nero_rlt import numpy_wire as msgpack_numpy
from websockets.sync.server import serve

from nero_rlt.transport import RemoteRLTTransport
from nero_rlt.wire import CAPABILITY, decode_request


class TransportTest(unittest.TestCase):
    def test_actual_loopback_jpeg_msgpack_roundtrip(self):
        def handler(socket):
            socket.send(msgpack_numpy.packb({"rlt_jpeg": CAPABILITY}))
            request, timing = decode_request(msgpack_numpy.unpackb(socket.recv()))
            self.assertEqual(request["fixed"].shape, (480, 640, 3))
            self.assertGreater(request["wrist"].mean(), request["fixed"].mean())
            socket.send(
                msgpack_numpy.packb(
                    dict(
                        ok=True,
                        sequence_id=request["sequence_id"],
                        wire_timing=timing,
                        selected_actions=np.zeros((20, 6), np.float32),
                    )
                )
            )

        with serve(handler, "127.0.0.1", 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            transport = RemoteRLTTransport(f"ws://127.0.0.1:{server.socket.getsockname()[1]}", "jpeg")
            try:
                result = transport.request(
                    dict(
                        command="infer",
                        sequence_id=8,
                        fixed=np.zeros((480, 640, 3), np.uint8),
                        wrist=np.full((480, 640, 3), 150, np.uint8),
                    )
                )
                self.assertEqual(result["selected_actions"].shape, (20, 6))
                self.assertEqual(result["client_timing"]["codec"], "jpeg")
            finally:
                if transport._client is not None:
                    transport._client.close()
                server.shutdown()
                thread.join(3)


if __name__ == "__main__":
    unittest.main()
