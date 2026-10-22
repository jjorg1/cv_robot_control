# tcp_client.py
Defines class `TCPClient` for robot side communication with the Raspberry Pi server.

## `__init__(host, port, connect_timeout, request_timeout)`
* `connect_timeout` defaults to 5.0
* `request_timeout` defaults to 3.0
* `sock` defaults to None

## `connect()`
If socket has not yet been connected to, sets up connection.

## `request(message)`
If connected to socket, calls `send_message(self.sock, message)` and returns `recv_message(self.sock)`.

## `close()`
Closes socket.