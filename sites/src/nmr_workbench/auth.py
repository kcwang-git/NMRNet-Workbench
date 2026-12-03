from __future__ import annotations

from dataclasses import dataclass, field
import base64
import hashlib
import hmac
import os
import secrets
import time


COOKIE_NAME = "nmr_session"
PASSWORD_SCHEME = "pbkdf2_sha256"


@dataclass(frozen=True)
class AuthSettings:
    username: str
    password_hash: str
    session_secret: str
    session_ttl_seconds: int = 24 * 60 * 60
    cookie_secure: bool = False
    _sessions: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_environment(cls) -> AuthSettings | None:
        username = os.environ.get("NMR_WORKBENCH_USERNAME", "").strip()
        password_hash = os.environ.get("NMR_WORKBENCH_PASSWORD_HASH", "").strip()
        session_secret = os.environ.get("NMR_WORKBENCH_SESSION_SECRET", "").strip()
        configured = (username, password_hash, session_secret)
        if not any(configured):
            if os.environ.get("NMR_WORKBENCH_REQUIRE_AUTH") == "1":
                raise RuntimeError("NMR 服务要求配置登录认证")
            return None
        if not all(configured):
            raise RuntimeError("NMR 登录认证配置不完整")
        return cls(
            username=username,
            password_hash=password_hash,
            session_secret=session_secret,
            session_ttl_seconds=max(
                300, int(os.environ.get("NMR_WORKBENCH_SESSION_TTL", "86400"))
            ),
            cookie_secure=os.environ.get("NMR_WORKBENCH_COOKIE_SECURE", "0") == "1",
        )

    def verify_password(self, password: str) -> bool:
        try:
            scheme, iterations_text, salt_hex, expected_hex = self.password_hash.split("$", 3)
            if scheme != PASSWORD_SCHEME:
                return False
            iterations = int(iterations_text)
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(expected_hex)
        except (TypeError, ValueError):
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iterations
        )
        return hmac.compare_digest(actual, expected)

    def issue_session(self, now: int | None = None) -> str:
        current = int(now if now is not None else time.time())
        expires = current + self.session_ttl_seconds
        for token in [token for token, expiry in self._sessions.items() if expiry <= current]:
            self._sessions.pop(token, None)
        payload = f"{self.username}|{expires}|{secrets.token_urlsafe(24)}".encode("utf-8")
        encoded = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        signature = hmac.new(
            self.session_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
        ).hexdigest()
        token = f"{encoded}.{signature}"
        self._sessions[token] = expires
        return token

    def valid_session(self, token: str | None, now: int | None = None) -> bool:
        current = int(now if now is not None else time.time())
        return self._sessions.get(token or "", 0) > current

    def revoke_session(self, token: str | None) -> None:
        self._sessions.pop(token or "", None)


LOGIN_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NMR Workbench 登录</title>
<style>
:root{font-family:Inter,"Noto Sans SC","Microsoft YaHei",sans-serif;color:#202629;background:#f4f6f6}
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px}
.login{width:min(390px,100%);background:#fff;border:1px solid #dfe3e5;box-shadow:0 18px 48px rgba(26,37,41,.11);padding:34px}
.mark{width:36px;height:3px;background:#159889;margin-bottom:24px}h1{font-size:22px;margin:0 0 8px}p{font-size:13px;color:#728087;margin:0 0 26px}
label{display:block;font-size:12px;color:#59666d;margin:0 0 7px}input{width:100%;height:42px;border:1px solid #ccd3d6;padding:0 12px;font-size:14px;outline:none;margin-bottom:17px}
input:focus{border-color:#159889;box-shadow:0 0 0 3px rgba(21,152,137,.12)}button{width:100%;height:42px;border:0;background:#128979;color:#fff;font-weight:650;cursor:pointer;margin-top:4px}
button:hover{background:#0d7467}button:disabled{opacity:.55;cursor:wait}.error{min-height:20px;margin:13px 0 0;color:#c73535;font-size:12px;text-align:center}
</style>
</head>
<body><main class="login"><div class="mark"></div><h1>NMR Workbench</h1><p>登录后进入计算控制台</p>
<form id="loginForm"><label for="username">用户名</label><input id="username" autocomplete="username" required autofocus>
<label for="password">密码</label><input id="password" type="password" autocomplete="current-password" required>
<button id="submit" type="submit">登录</button><div class="error" id="error" role="alert"></div></form></main>
<script>
const form=document.getElementById('loginForm'),button=document.getElementById('submit'),error=document.getElementById('error');
form.addEventListener('submit',async event=>{event.preventDefault();button.disabled=true;error.textContent='';try{
const response=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:document.getElementById('username').value,password:document.getElementById('password').value})});
const payload=await response.json();if(!response.ok)throw new Error(payload.detail||'登录失败');location.replace('/');
}catch(exc){error.textContent=exc.message||'登录失败';button.disabled=false;}});
</script></body></html>"""
