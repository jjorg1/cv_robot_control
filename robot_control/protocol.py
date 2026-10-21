import json
import struct


HEADER_SIZE = 4
MAX_MESSAGE_SIZE = 1_000_000


def recv_exact(sock, size):
    data = bytearray()

    while len(data) < size:
        chunk = sock.recv(size - len(data))

        if not chunk:
            raise ConnectionError("Pi disconnected")
        
        data.extend(chunk)

    return bytes(data)


def send_message(sock, message):
    payload = json.dumps(message).encode("utf-8")
    if not 0 < len(payload) <= MAX_MESSAGE_SIZE:
        raise ValueError("Invalid message size")
    
    header = struct.pack("!I", len(payload))
    sock.sendall(header + payload)


def recv_message(sock):
    header = recv_exact(sock, HEADER_SIZE)
    size = struct.unpack("!I", header)[0]

    if not 0 < size <= MAX_MESSAGE_SIZE:
        raise ValueError("Invalid message size")

    payload = recv_exact(sock, size)
    return json.loads(payload.decode("utf-8"))