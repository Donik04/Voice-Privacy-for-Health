#!/usr/bin/env python3
"""Tiny HTTP/HTTPS proxy to run on YOUR LAPTOP (Python 3.8+, standard library only).

DKUCC cannot reach GitHub, Hugging Face or Box, but the laptop can. Run this proxy on the laptop,
open SSH with a reverse tunnel, and the cluster's downloads (git, pip, wget, curl, huggingface,
torch.hub, micromamba) go out through the laptop's connection.

    1) laptop, window 1:  python health/cluster/offline/laptop_proxy.py            (listens on 127.0.0.1:18899)
    2) laptop, window 2:  ssh -J amax-dku -R 127.0.0.1:18899:127.0.0.1:18899 dkucc
    3) cluster (in that SSH session):  source health/cluster/offline/proxy_env.sh  then run the installer

It listens on 127.0.0.1 only, so nothing else on your network can use it. Stop it with Ctrl+C
when the downloads are finished. Every destination host is printed, so you can see the traffic.
"""
import asyncio
import sys
from urllib.parse import urlsplit

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18899


async def pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(client_r, client_w):
    try:
        head = await asyncio.wait_for(client_r.readuntil(b"\r\n\r\n"), 30)
        first, rest = head.split(b"\r\n", 1)
        method, target, version = first.decode("latin-1").split(" ", 2)
        if method.upper() == "CONNECT":  # HTTPS: blind TCP tunnel
            host, port = target.rsplit(":", 1)
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(host, int(port)), 20)
            client_w.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await client_w.drain()
        else:  # plain HTTP: forward the request in origin form
            u = urlsplit(target)
            host, port = u.hostname, u.port or 80
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            headers = [h for h in rest.split(b"\r\n") if not h.lower().startswith(b"proxy-")]
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(host, port), 20)
            up_w.write(f"{method} {path} {version}\r\n".encode("latin-1") + b"\r\n".join(headers))
            await up_w.drain()
        print(f"  {method:7s} {host}:{port}", flush=True)
    except Exception as e:  # bad request or unreachable host
        try:
            client_w.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            await client_w.drain()
            client_w.close()
        except Exception:
            pass
        print(f"  FAILED  {e!r}", flush=True)
        return
    await asyncio.gather(pipe(client_r, up_w), pipe(up_r, client_w))


async def main():
    server = await asyncio.start_server(handle, "127.0.0.1", PORT)
    print(f"proxy listening on 127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("proxy stopped")
