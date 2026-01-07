/*
 * SocketConnection.h
 *
 *  Created on: Apr 11, 2024
 *      Author: fabian
 */

#ifndef LORA_SOCKETCONNECTION_H_
#define LORA_SOCKETCONNECTION_H_

#include <iostream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <string>
#include <cstring>
#include <sstream>

namespace extension {

class SocketConnection {
    private:
        bool isConnected = false;

    protected:
        int clientSocket;
        struct sockaddr_in serverAddr;
        socklen_t addr_size;

    public:
        void initialize(const std::string& address, const uint port);
        ~SocketConnection();
        void send(const std::string& prefix, const std::string& data, const bool waitForResponse = false);
        std::string receive(const bool keepConnection = false);

    private:
        void connectToServer();
        void disconnectFromServer();
};

} // namespace extension

#endif /* LORA_SOCKETCONNECTION_H_ */
