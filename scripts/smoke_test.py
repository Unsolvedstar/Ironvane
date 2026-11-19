"""Post-deployment checks against a live address (standard library only; run it from any machine).

    # through Vercel (what users see):
    FLEET_SMOKE_PASSWORD=... python scripts/smoke_test.py --url https://fleet.acme.com --username admin \\
        --backend https://api.acme.com --api-key <FLEET_API_KEY>

    # backend alone, BEFORE Vercel exists: pretend to be the front end
    FLEET_SMOKE_PASSWORD=... python scripts/smoke_test.py --url https://api.acme.com --username admin \\
        --simulate-front-end <FLEET_PROXY_SECRET> --origin https://fleet.acme.com

Exit code 0 only if every check passes. It signs in, so it appears in `auth-log` (and a wrong password counts
towards the lockout). It never prints the password.
"""
import argparse
import getpass
import json
import os
import ssl
import sys
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class Client:
    def __init__(self, base, insecure=False, extra=None):
        self.base, self.extra = base.rstrip("/"), extra or {}
        ctx = ssl.create_default_context()
        if insecure:
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        self.opener = urllib.request.build_opener(NoRedirect, urllib.request.HTTPSHandler(context=ctx))

    def req(self, method, path, body=None, headers=None, cookie=None):
        h = {"User-Agent": "fleet-smoke-test", **self.extra, **(headers or {})}
        if cookie:
            h["Cookie"] = cookie
        data = None
        if body is not None:
            data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        r = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            resp = self.opener.open(r, timeout=60)
        except urllib.error.HTTPError as e:
            resp = e
        except urllib.error.URLError as e:
            return 0, {}, f"connection failed: {e.reason}"
        text = resp.read().decode("utf-8", "replace")
        return resp.status if hasattr(resp, "status") else resp.code, {k.lower(): v for k, v in resp.headers.items()}, text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="the address users open (or the backend, with --simulate-front-end)")
    ap.add_argument("--username", default="admin")
    ap.add_argument("--origin", help="Origin header to send like a browser does (default: --url)")
    ap.add_argument("--backend", help="the backend's own address: checks that it refuses direct visits")
    ap.add_argument("--api-key", help="with --backend: also checks that machine-key ingestion works directly")
    ap.add_argument("--simulate-front-end", metavar="SECRET", help="send the proxy secret + forwarded headers like Vercel does")
    ap.add_argument("--insecure", action="store_true", help="accept a self-signed certificate (private/internal setups)")
    a = ap.parse_args(argv)

    password = os.environ.get("FLEET_SMOKE_PASSWORD") or (getpass.getpass("Password: ") if sys.stdin.isatty() else "")
    if not password:
        sys.exit("Set FLEET_SMOKE_PASSWORD (or run interactively).")
    origin = (a.origin or a.url).rstrip("/")
    extra = {}
    if a.simulate_front_end:
        extra = {"X-Fleet-Proxy-Secret": a.simulate_front_end, "X-Real-IP": "203.0.113.50",
                 "X-Forwarded-For": "203.0.113.50", "X-Forwarded-Proto": "https"}
    c = Client(a.url, a.insecure, extra)
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""), flush=True)

    s, h, t = c.req("GET", "/api/health")
    check("health endpoint answers {ok: true}", s == 200 and '"ok":true' in t.replace(" ", ""), f"{s} {t[:80]}")
    if s == 0:
        sys.exit(f"Cannot reach {a.url}: {t}")
    s, h, t = c.req("GET", "/", headers={})
    check("anonymous visit is redirected to the login page", s in (301, 302, 303, 307, 308) and h.get("location", "").endswith("/login"), f"{s} {h.get('location')}")
    s, _, _ = c.req("GET", "/api/fleet")
    check("anonymous API call is refused (401)", s == 401, str(s))
    s, h, t = c.req("GET", "/login")
    check("login page is served", s == 200 and "Sign in" in t, str(s))
    check("login page is never cacheable", h.get("cache-control") == "no-store", h.get("cache-control", "missing"))

    csrf = {"X-Requested-With": "fleet", "Origin": origin}
    s, _, t = c.req("POST", "/api/login", {"username": a.username, "password": password + "-wrong"}, csrf)
    check("wrong password is refused with the generic message", s == 401 and "Invalid username or password" in t, f"{s} {t[:80]}")
    s, h, t = c.req("POST", "/api/login", {"username": a.username, "password": password}, csrf)
    check("sign-in succeeds (this also proves FLEET_ALLOWED_ORIGINS accepts " + origin + ")", s == 200, f"{s} {t[:100]}")
    if s != 200:
        print("\nSign-in failed, so the remaining signed-in checks are skipped.")
        sys.exit(1)
    sc = h.get("set-cookie", "")
    cookie = sc.split(";")[0]
    low = sc.lower()
    check("session cookie is HttpOnly", "httponly" in low)
    check("session cookie is Secure (browser will only send it over https)", "secure" in low, sc[:120])
    check("session cookie is SameSite", "samesite" in low)

    s, _, t = c.req("GET", "/api/me", headers={}, cookie=cookie)
    check("session works on the next request", s == 200 and a.username.lower() in t.lower(), f"{s} {t[:80]}")
    s, _, t = c.req("GET", "/api/fleet?h=abc", cookie=cookie)
    check("query strings reach the backend (h=abc is rejected, not ignored)", s == 422, f"{s}: a 200 means the proxy dropped the query string")
    s, _, _ = c.req("GET", "/api/fleet?h=250", cookie=cookie)
    check("fleet endpoint answers", s == 200, str(s))
    s, h, _ = c.req("GET", "/api/model", cookie=cookie)
    check("data responses are never cacheable (no CDN may keep fleet data)", s == 200 and h.get("cache-control") == "no-store", h.get("cache-control", "missing"))
    check("security headers present", h.get("x-frame-options") == "DENY" and h.get("x-content-type-options") == "nosniff"
          and "frame-ancestors" in h.get("content-security-policy", ""))
    s, _, _ = c.req("POST", "/api/login", {"username": a.username, "password": password}, {"X-Requested-With": "fleet", "Origin": "https://evil.example"})
    check("a login from a foreign origin is refused", s == 403, str(s))
    s, _, _ = c.req("POST", "/api/logout", None, csrf, cookie=cookie)
    check("sign-out works", s == 200, str(s))
    s, _, _ = c.req("GET", "/api/me", cookie=cookie)
    check("the old session is dead after sign-out", s == 401, str(s))

    if a.backend:
        b = Client(a.backend, a.insecure)
        s, _, t = b.req("GET", "/")
        check("backend refuses direct visits to the dashboard", s == 403, f"{s}: backend reachable without the front end")
        s, _, _ = b.req("POST", "/api/login", {"username": a.username, "password": password}, {"X-Requested-With": "fleet"})
        check("backend refuses direct sign-in", s == 403, str(s))
        s, _, _ = b.req("GET", "/api/health")
        check("backend health stays reachable (for platform health checks)", s == 200, str(s))
        if a.api_key:
            s, _, t = b.req("POST", "/api/ingest/telemetry", {"records": []}, {"X-API-Key": a.api_key})
            check("machine-key ingestion works directly on the backend", s == 200, f"{s} {t[:80]}")
            s, _, _ = b.req("POST", "/api/ingest/telemetry", {"records": []}, {"X-API-Key": "wrong"})
            check("ingestion with a wrong key is refused", s == 401, str(s))

    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} checks passed" + ("" if not failed else f"  ({failed} FAILED)"))
    print("Also check by hand: `docker compose exec app python -m fleetpm.cli auth-log -n 5` should list YOUR public "
          "address for these sign-ins, not a Vercel address.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
