# protocol.py
Contains communication protocols. Functions within are called to send and receive messages. Establishes `HEADER_SIZE` and `MAX_MESSAGE_SIZE`.




## `recv_exact(sock, size)`
Takes connection and size of message, reads message chunk by chunk, extending to output variable `data`. Returns `data` in bytes.





## `send_message(sock, message)`
Sends one length-prefixed JSON message.




## `recv_message(sock)`
Receives one length-prefixed JSON message. Calls `recv_exact(sock, HEADER_SIZE)` to find message size, then unpacks message with `recv_exact(sock, message_size)`. Returns deserialized json object.