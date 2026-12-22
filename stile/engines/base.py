"""What every engine shares: errors, and talking to a server in a way that can be cancelled."""
import http.client, json, socket, urllib.parse


class EngineError(Exception):
    """Something to tell the person, in words."""


class Reply:
    """An answer on its way. Read it with lines(); cancel() works from another thread."""

    def __init__(self, conn, sock, response):
        self.conn, self.sock, self.response = conn, sock, response
        self.status = response.status

    def lines(self):
        while True:
            line = self.response.readline()
            if not line:
                return
            yield line

    def read(self):
        return self.response.read()

    def cancel(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes a read that's waiting
        except OSError:
            pass

    def close(self):
        self.response.close()
        self.conn.close()


def open_request(url, method, path, body=None, timeout=5, api_key=None):
    """Send a request and return its Reply as soon as the headers arrive."""
    parts = urllib.parse.urlparse(url)
    kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = kind(parts.hostname, parts.port, timeout=timeout)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        conn.connect()
        sock = conn.sock
        conn.request(method, parts.path + path, None if body is None else json.dumps(body), headers)
        return Reply(conn, sock, conn.getresponse())
    except BaseException:
        conn.close()
        raise
