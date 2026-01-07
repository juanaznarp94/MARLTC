import socketserver
import threading
from typing import Any

from . import flora_messages


class SocketServer:
    def __init__(
        self,
        config: dict[str, Any],
        data_from_simulation: dict[str, list[flora_messages.InMessage]],
        data_to_simulation: dict[str, flora_messages.OutMessage],
        execute_gym_step: threading.Event,
        wait_for_gym_step: threading.Event,
    ):
        self._host = config["host"]
        self._port = config["port"]
        self._messages_per_step = config["messages_per_step"]
        self._data_from_simulation = data_from_simulation
        self._data_to_simulation = data_to_simulation
        self._execute_gym_step = execute_gym_step
        self._wait_for_gym_step = wait_for_gym_step

        self._server = None

    def start(self):
        if self._server is not None:
            self.stop()
        socketserver.TCPServer.allow_reuse_address = True
        socketserver.TCPServer.allow_reuse_port = True
        self._server = socketserver.TCPServer(
            (self._host, self._port), self.get_request_handler_class()
        )
        server_thread = threading.Thread(target=self._server.serve_forever)
        server_thread.daemon = True
        server_thread.start()

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        self._server = None

    def get_request_handler_class(self):
        class TCPRequestHandler(socketserver.BaseRequestHandler):
            messages_per_step = self._messages_per_step

            data_from_simulation = self._data_from_simulation
            data_to_simulation = self._data_to_simulation

            execute_gym_step = self._execute_gym_step
            wait_for_gym_step = self._wait_for_gym_step

            def handle(self):
                # load message from buffer
                data: bytes = self.request.recv(1024).strip()

                message = flora_messages.decode_message(data)

                # handle initial hello messages from nodes
                if isinstance(message, flora_messages.HelloMessage):
                    if message.node not in self.data_from_simulation:
                        self.data_from_simulation[message.node] = [message]
                    # continue gym execution
                    self.execute_gym_step.set()
                    # halt simulation until MAC address of node has been registered
                    self.wait_for_gym_step.wait()
                    self.wait_for_gym_step.clear()

                # append to buffer for sharing with gym if message contains data
                elif isinstance(message, flora_messages.NodeDataMessage):
                    if message.node not in self.data_from_simulation:
                        self.data_from_simulation[message.node] = []
                    self.data_from_simulation[message.node].append(message)

                # parse ADR request
                elif isinstance(message, flora_messages.ADRRequestMessage):
                    adr_response = None

                    while adr_response is None:
                        # gym has prepared an ADR response
                        if message.node in self.data_to_simulation:
                            adr_response = self.data_to_simulation.pop(message.node)
                        # gym has not prepared an ADR response but number of maximum messages from node has not been reached yet
                        elif (
                            len(self.data_from_simulation.get(message.node, []))
                            < self.messages_per_step
                        ):
                            adr_response = flora_messages.ADRResponseMessage()
                        # gym has not prepared an ADR response and number of desired messages has been received
                        else:
                            # continue gym execution
                            self.execute_gym_step.set()
                            # halt simulation until step has been completed
                            self.wait_for_gym_step.wait()
                            self.wait_for_gym_step.clear()

                    self.request.sendall(adr_response.to_bytes())

                # simulation completed
                elif isinstance(message, flora_messages.FinishMessage):
                    self.data_from_simulation["SimFinished"] = [message]
                    # continue gym execution
                    self.execute_gym_step.set()

        return TCPRequestHandler
