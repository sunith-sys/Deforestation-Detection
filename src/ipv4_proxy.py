"""Minimal local HTTPS CONNECT proxy that reaches upstream hosts over IPv4 only.

Why: on some networks the IPv6 route to Azure Blob (where Planetary Computer serves COGs)
is a path-MTU blackhole: small responses succeed, bulk transfers stall forever
(measured: a 2 MB range read took 21 s over IPv4 vs 163 KB in 610 s over IPv6). GDAL's
curl prefers IPv6 and exposes no IP-resolve option, so GDAL_HTTP_PROXY points at this proxy.
TLS is end-to-end (CONNECT tunnel); the proxy only pipes bytes.
"""
import os
import select
import socket
import socketserver


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            self._handle()
        except OSError:
            pass   # client/upstream closed the tunnel; normal

    def _handle(self):
        c = self.request
        c.settimeout(60)
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = c.recv(4096)
            if not chunk:
                return
            data += chunk
        line = data.split(b"\r\n", 1)[0].decode("latin1")
        parts = line.split()
        if len(parts) < 2 or parts[0].upper() != "CONNECT":
            c.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return
        host, port = parts[1].rsplit(":", 1)
        try:
            addr = socket.getaddrinfo(host, int(port), socket.AF_INET, socket.SOCK_STREAM)[0][4]
            u = socket.create_connection(addr, timeout=20)
        except OSError:
            c.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            return
        c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        u.settimeout(None); c.settimeout(None)
        socks = [c, u]
        try:
            while True:
                r, _, x = select.select(socks, [], socks, 120)
                if x or not r:
                    break
                for s in r:
                    buf = s.recv(65536)
                    if not buf:
                        return
                    (u if s is c else c).sendall(buf)
        finally:
            u.close()


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


_PROC = None


def serve_forever_print_port():
    srv = _Server(("127.0.0.1", 0), _Handler)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()


def start():
    """Start the proxy as a separate process (an in-process proxy competes for the GIL with
    GDAL reads and can stall them); export GDAL_HTTP_PROXY so child processes inherit it."""
    global _PROC
    if os.environ.get("GDAL_HTTP_PROXY"):
        return os.environ["GDAL_HTTP_PROXY"]
    import atexit
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _PROC = subprocess.Popen([sys.executable, "-c", "from src.ipv4_proxy import serve_forever_print_port as f; f()"],
                             cwd=root, stdout=subprocess.PIPE, text=True)
    line = _PROC.stdout.readline().strip()
    if not line.isdigit():
        _PROC.terminate()
        raise RuntimeError("IPv4 proxy failed to start; unset DEFOREST_FORCE_IPV4 to connect directly")
    port = int(line)
    atexit.register(_PROC.terminate)
    os.environ["GDAL_HTTP_PROXY"] = f"127.0.0.1:{port}"
    return os.environ["GDAL_HTTP_PROXY"]


def force_ipv4_for_python():
    import urllib3.util.connection as uc
    uc.allowed_gai_family = lambda: socket.AF_INET
