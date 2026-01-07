import socket


def send_message_to_server(message: str):
    host = "localhost"
    port = 9999

    try:
        # Create a socket object
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            # Connect to server
            client_socket.connect((host, port))

            # Send the message to the server
            client_socket.sendall(f"{message}\0".encode())
            print(f"Sent message: {message}")

            # Receive response from the server
            response = client_socket.recv(1024)
            response = response.decode().strip()
            if len(response) > 0:
                print("Server response:", response)
    except ConnectionRefusedError as e:
        print(f"Connection to the server refused: {e}")


if __name__ == "__main__":
    number_of_nodes = 5
    number_of_messages = 10

    hello_message = lambda n: f"Hello>Node{n}"
    std_message = lambda n: f"RcvdPkt>Node{n}#Gateway1#12.5#8#10"
    adr_req = lambda n: f"ADRReq>Node{n}"

    # send initial hello messages
    for n in range(number_of_nodes):
        send_message_to_server(hello_message(n))

    for _ in range(number_of_messages):
        for n in range(number_of_nodes):
            send_message_to_server(std_message(n))
            send_message_to_server(adr_req(n))
