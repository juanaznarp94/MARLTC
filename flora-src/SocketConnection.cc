/*
 * SocketConnection.cc
 *
 *  Created on: Apr 11, 2024
 *      Author: fabian
 */

#include "SocketConnection.h"

namespace extension {

void SocketConnection::initialize(const std::string& address, const uint port) {
    // Configure server address
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons(port);
    serverAddr.sin_addr.s_addr = inet_addr(address.c_str());

    // Create socket
    memset(serverAddr.sin_zero, '\0', sizeof(serverAddr.sin_zero));


    // Connect to server
    addr_size = sizeof(serverAddr);
}

SocketConnection::~SocketConnection() {
    // Disconnect from server
    disconnectFromServer();
}

void SocketConnection::connectToServer() {
    if (!isConnected) {
        clientSocket = ::socket(AF_INET, SOCK_STREAM, 0);
        isConnected = (connect(clientSocket, (struct sockaddr *)&serverAddr, addr_size) == 0);
    }

    if (!isConnected) {
        throw std::runtime_error("Unable to connect to socket server: " + std::string(std::strerror(errno)));
    }

}

void SocketConnection::disconnectFromServer() {
    close(clientSocket);
    isConnected = false;
}

void SocketConnection::send(const std::string& prefix, const std::string& data, const bool waitForResponse) {
    // Establish connection if required
    if (!isConnected) {
        connectToServer();
    }

    // Create message
    std::ostringstream messageString;
    messageString << prefix << ">" << data;
    std::string message = messageString.str();

    // Send message
    int retryCounter = 0;
    bool success = false;
    do {
        if (::send(clientSocket, message.c_str(), strlen(message.c_str()), 0)) {
            success = true;
        } else {
            retryCounter++;
        }
    } while (!success && retryCounter < 3);

    // Raise error if unsuccessful
    if (!success) {
        throw std::runtime_error("Unable to send data to socket server: " + std::string(std::strerror(errno)));
    }

    // Disconnect if no response expected
    if (!waitForResponse) {
        disconnectFromServer();
    }
}

std::string SocketConnection::receive(const bool keepConnection) {
    // Establish connection if required
    if (!isConnected) {
        connectToServer();
    }

    // Receive message
    char buffer[1024];
    if (recv(clientSocket, buffer, 1024, 0) < 0) {
        throw std::runtime_error("Unable to receive data from socket server: " + std::string(std::strerror(errno)));
    }

    // Disconnect if desired
    if (!keepConnection) {
        disconnectFromServer();
    }

    // Convert to string
    std::string message(buffer);
    return message;
}

} // namespace extension

