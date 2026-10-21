import json
import struct
from uuid import MAX


HEADER_SIZE = 4
MAX_MESSAGE_SIZE = 1_000_000

def recv_exact(sock, size):
    data = bytearray()

    while len(data) < size:
        chunk = sock.recv(size - len(data))
        
        if not chunk:
            raise ConnectionError("Peer disconnected")
        
        data.extend(chunk)

    return bytes(data)

def send_message(sock, message):
    """Send one length-prefixed JSON message"""
    payload = json.dumps(message).encode("utf-8")

    if len(payload) > MAX_MESSAGE_SIZE:
        raise ValueError("Message too large")

    header = struct.pack("!I", len(payload))
    sock.sendall(header + payload)

def recv_message(sock):
    """Receive one length-prefixed JSON message"""
    header = recv_exact(sock, HEADER_SIZE)
    message_size = struct.unpack("!I", header)[0]

    if not 0 < message_size <= MAX_MESSAGE_SIZE:
        raise ValueError("Invalid message size")

    payload = recv_exact(sock, message_size)

    return json.loads(payload.decode("utf-8"))