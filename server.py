"""
AI 图像生成企业平台 - 后端服务
双击 一键启动.bat 即可运行，员工通过浏览器访问。
"""
import os, sys, json, time, uuid, hashlib, asyncio, base64
from datetime import datetime, date, timedelta
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from jose import jwt
from openai import AsyncOpenAI
import aiosqlite

# === 配置 ===
BASE_DIR = Path(__file__).parent
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = BASE_DIR / "data.db"
STORAGE_DIR.mkdir(exist_ok=True)

from dotenv import load_dotenv
load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.getenv("SECRET_KEY", "ai-card-tool-secret-2024")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", None)
DEFAULT_DAILY_QUOTA = int(os.getenv("DEFAULT_DAILY_QUOTA", "50"))

# 并发控制：同时最多几个请求调用 OpenAI
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "5"))
semaphore = asyncio.Semaphore(MAX_CONCURRENT)

# OpenAI 客户端
client_kwargs = {"api_key": OPENAI_API_KEY or "placeholder"}
if OPENAI_BASE_URL:
    client_kwargs["base_url"] = OPENAI_BASE_URL
openai_client = AsyncOpenAI(**client_kwargs)

# === 数据库初始化 ===
DB_INIT_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    display_name TEXT DEFAULT '',
    role TEXT DEFAULT 'user',
    daily_quota INTEGER DEFAULT 50,
    monthly_quota INTEGER DEFAULT 1000,
    is_active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS generations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    preset TEXT DEFAULT '',
    white_bg INTEGER DEFAULT 0,
    ratio TEXT DEFAULT '1:1',
    file_path TEXT,
    status TEXT DEFAULT 'pending',
    error_msg TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now','localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS templates (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT DEFAULT '',
    prompt_template TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(DB_INIT_SQL)
        # 创建默认管理员 admin/admin123
        admin_hash = hashlib.sha256("admin123".encode()).hexdigest()
        await db.execute(
            "INSERT OR IGNORE INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("admin-001", "admin", admin_hash, "管理员", "admin", 999, 99999)
        )
        await db.commit()
        # 预置模板
        templates = [
            ("tpl-01", "端午节-粽子卡通", "节日", "A cute cartoon zongzi (rice dumpling) character with a happy face, holding a dragon boat paddle, festive Dragon Boat Festival atmosphere, traditional Chinese style, vibrant colors"),
            ("tpl-02", "端午节-龙舟", "节日", "A colorful dragon boat racing scene, traditional Chinese Dragon Boat Festival, splashing water, team of rowers, festive atmosphere, bright sunny day"),
            ("tpl-03", "中秋节-月饼", "节日", "Elegant mooncakes arrangement with a full moon background, Mid-Autumn Festival theme, traditional Chinese lanterns, warm golden lighting, premium food photography style"),
            ("tpl-04", "双11大促", "活动", "Dynamic shopping festival promotional visual, bold red and gold colors, gift boxes flying, confetti, celebration atmosphere, modern e-commerce style"),
            ("tpl-05", "产品展示-食品", "产品", "Premium food product photography, elegant plating, soft natural lighting, shallow depth of field, clean minimalist background, commercial quality"),
            ("tpl-06", "产品展示-护肤品", "产品", "Luxury skincare product bottle on marble surface, soft diffused lighting, water droplets, botanical elements, high-end beauty brand aesthetic"),
        ]
        for t in templates:
            await db.execute("INSERT OR IGNORE INTO templates (id, name, category, prompt_template) VALUES (?, ?, ?, ?)", t)
        await db.commit()

# === FastAPI 应用 ===
@asynccontextmanager
async def lifespan(app):
    global openai_client, semaphore
    await init_db()
    # 从数据库加载已保存的设置（覆盖 .env）
    import sqlite3
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("SELECT key, value FROM settings")
    saved = {row[0]: row[1] for row in cur.fetchall()}
    conn.close()
    if saved.get("openai_api_key"):
        kwargs = {"api_key": saved["openai_api_key"]}
        if saved.get("openai_base_url"):
            kwargs["base_url"] = saved["openai_base_url"]
        openai_client = AsyncOpenAI(**kwargs)
    if saved.get("max_concurrent"):
        semaphore = asyncio.Semaphore(int(saved["max_concurrent"]))
    yield

app = FastAPI(title="AI Card Tool", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")

# === 工具函数 ===
def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def create_token(user_id: str, role: str) -> str:
    payload = {"sub": user_id, "role": role, "exp": time.time() + 86400 * 7}
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")

async def get_current_user(request: Request) -> dict:
    token = request.headers.get("Authorization", "").replace("Bearer ", "")
    if not token:
        raise HTTPException(401, "未登录")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except Exception:
        raise HTTPException(401, "登录已过期，请重新登录")
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users WHERE id = ?", (payload["sub"],))
        user = await cur.fetchone()
    if not user or not user["is_active"]:
        raise HTTPException(403, "账号已被禁用")
    return dict(user)

async def get_today_usage(user_id: str) -> int:
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT COUNT(*) FROM generations WHERE user_id = ? AND status = 'done' AND created_at LIKE ?",
            (user_id, f"{today}%")
        )
        row = await cur.fetchone()
    return row[0] if row else 0

# === 请求模型 ===
class LoginReq(BaseModel):
    username: str
    password: str

class GenerateReq(BaseModel):
    prompt: str
    ratio: str = "1:1"
    white_bg: bool = False
    preset: str = ""

class CreateUserReq(BaseModel):
    username: str
    password: str
    display_name: str = ""
    daily_quota: int = 50
    monthly_quota: int = 1000

class UpdateQuotaReq(BaseModel):
    daily_quota: int
    monthly_quota: int

# === API 路由：认证 ===
@app.post("/api/login")
async def login(req: LoginReq):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users WHERE username = ?", (req.username,))
        user = await cur.fetchone()
    if not user or user["password_hash"] != hash_password(req.password):
        raise HTTPException(401, "用户名或密码错误")
    if not user["is_active"]:
        raise HTTPException(403, "账号已被禁用，请联系管理员")
    token = create_token(user["id"], user["role"])
    return {"token": token, "user": {"id": user["id"], "username": user["username"],
            "display_name": user["display_name"], "role": user["role"]}}

@app.get("/api/me")
async def get_me(request: Request):
    user = await get_current_user(request)
    user.pop("password_hash", None)
    today_used = await get_today_usage(user["id"])
    return {"user": user, "today_used": today_used, "today_remaining": user["daily_quota"] - today_used}

# === 图像生成核心 ===
# 比例预设：宽:高 → OpenAI 支持的尺寸
RATIO_TO_SIZE = {
    "1:1": "1024x1024",
    "9:5.4": "1536x1024",   # 物理卡片比例，后处理裁切到 1620x972
    "16:9": "1536x1024",
    "9:16": "1024x1536",
    "3:2": "1536x1024",
    "2:3": "1024x1536",
}

WHITE_BG_PREFIX = "Product on a pure solid white background (#FFFFFF), studio lighting, clean isolated subject, no shadows on the background. "

async def generate_image_core(user_id: str, prompt: str, ratio: str, white_bg: bool, preset: str) -> dict:
    """调用 OpenAI 生成图像，本地保存，返回生成记录"""
    gen_id = uuid.uuid4().hex
    final_prompt = (WHITE_BG_PREFIX if white_bg else "") + prompt
    size = RATIO_TO_SIZE.get(ratio, "1024x1024")

    # 写入 pending 记录
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO generations (id, user_id, prompt, preset, white_bg, ratio, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
            (gen_id, user_id, prompt, preset, 1 if white_bg else 0, ratio)
        )
        await db.commit()

    try:
        async with semaphore:  # 并发控制
            resp = await openai_client.images.generate(
                model="gpt-image-1",
                prompt=final_prompt,
                size=size,
                quality="high",
                n=1,
            )

        # gpt-image-1 返回 base64
        img_b64 = resp.data[0].b64_json
        img_bytes = base64.b64decode(img_b64)

        # 保存原始图
        user_dir = STORAGE_DIR / user_id
        user_dir.mkdir(exist_ok=True)
        raw_path = user_dir / f"{gen_id}_raw.png"
        raw_path.write_bytes(img_bytes)

        # 后处理：upscale 到 2K + 按比例裁切
        final_path = user_dir / f"{gen_id}.png"
        await asyncio.to_thread(post_process, str(raw_path), str(final_path), ratio)

        # 删除原图节省空间
        try: raw_path.unlink()
        except: pass

        rel_path = f"{user_id}/{gen_id}.png"
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "UPDATE generations SET status='done', file_path=? WHERE id=?",
                (rel_path, gen_id)
            )
            await db.commit()

        return {"id": gen_id, "url": f"/storage/{rel_path}", "status": "done"}

    except Exception as e:
        err = str(e)[:500]
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute("UPDATE generations SET status='failed', error_msg=? WHERE id=?", (err, gen_id))
            await db.commit()
        raise HTTPException(500, f"生成失败：{err}")

def post_process(raw_path: str, out_path: str, ratio: str):
    """同步函数：upscale 到 2K + 按比例裁切 + 锐化"""
    from PIL import Image, ImageEnhance, ImageFilter

    img = Image.open(raw_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')

    # 9:5.4 卡片比例：裁切成精确比例
    if ratio == "9:5.4":
        target_w, target_h = 1620, 972  # 9:5.4 = 1.667
        cur_w, cur_h = img.size
        cur_ratio = cur_w / cur_h
        target_ratio = target_w / target_h
        if cur_ratio > target_ratio:
            new_w = int(cur_h * target_ratio)
            left = (cur_w - new_w) // 2
            img = img.crop((left, 0, left + new_w, cur_h))
        else:
            new_h = int(cur_w / target_ratio)
            top = (cur_h - new_h) // 2
            img = img.crop((0, top, cur_w, top + new_h))

    # upscale 到 2K（最长边 2048）
    cur_w, cur_h = img.size
    max_side = max(cur_w, cur_h)
    if max_side < 2048:
        scale = 2048 / max_side
        new_size = (int(cur_w * scale), int(cur_h * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # 印刷级锐化与增强
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Sharpness(img).enhance(1.3)

    img.save(out_path, format='PNG', optimize=True)

@app.post("/api/generate")
async def generate(req: GenerateReq, request: Request):
    user = await get_current_user(request)
    # 检查额度
    today_used = await get_today_usage(user["id"])
    if today_used >= user["daily_quota"]:
        raise HTTPException(403, f"今日额度已用完（{user['daily_quota']}张）")
    if not req.prompt.strip():
        raise HTTPException(400, "请输入描述内容")
    result = await generate_image_core(user["id"], req.prompt, req.ratio, req.white_bg, req.preset)
    today_used += 1
    result["today_used"] = today_used
    result["today_remaining"] = user["daily_quota"] - today_used
    return result

# === 历史记录 ===
@app.get("/api/history")
async def get_history(request: Request, page: int = 1, limit: int = 20):
    user = await get_current_user(request)
    offset = (page - 1) * limit
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM generations WHERE user_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (user["id"], limit, offset)
        )
        rows = [dict(r) for r in await cur.fetchall()]
        cur2 = await db.execute("SELECT COUNT(*) FROM generations WHERE user_id = ?", (user["id"],))
        total = (await cur2.fetchone())[0]
    return {"items": rows, "total": total, "page": page}

# === 模板管理 ===
@app.get("/api/templates")
async def get_templates(request: Request):
    await get_current_user(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM templates ORDER BY category, name")
        rows = [dict(r) for r in await cur.fetchall()]
    return {"templates": rows}

# === 管理后台 API ===
async def require_admin(request: Request) -> dict:
    user = await get_current_user(request)
    if user["role"] != "admin":
        raise HTTPException(403, "需要管理员权限")
    return user

@app.get("/api/admin/users")
async def admin_list_users(request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users ORDER BY created_at DESC")
        users = [dict(r) for r in await cur.fetchall()]
    # 附加今日用量
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        for u in users:
            cur = await db.execute(
                "SELECT COUNT(*) FROM generations WHERE user_id=? AND status='done' AND created_at LIKE ?",
                (u["id"], f"{today}%")
            )
            u["today_used"] = (await cur.fetchone())[0]
    return {"users": users}

@app.post("/api/admin/users")
async def admin_create_user(req: CreateUserReq, request: Request):
    await require_admin(request)
    user_id = uuid.uuid4().hex[:12]
    async with aiosqlite.connect(DB_PATH) as db:
        try:
            await db.execute(
                "INSERT INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, 'user', ?, ?)",
                (user_id, req.username, hash_password(req.password), req.display_name, req.daily_quota, req.monthly_quota)
            )
            await db.commit()
        except Exception:
            raise HTTPException(400, f"用户名 {req.username} 已存在")
    return {"id": user_id, "username": req.username}

@app.post("/api/admin/users/batch")
async def admin_batch_create(request: Request):
    """批量创建用户，body: {"users": [{"username":"...", "password":"...", "display_name":"..."}]}"""
    await require_admin(request)
    body = await request.json()
    created = []
    async with aiosqlite.connect(DB_PATH) as db:
        for u in body.get("users", []):
            uid = uuid.uuid4().hex[:12]
            try:
                await db.execute(
                    "INSERT INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, 'user', ?, ?)",
                    (uid, u["username"], hash_password(u.get("password", "123456")),
                     u.get("display_name", u["username"]), DEFAULT_DAILY_QUOTA, 1000)
                )
                created.append(u["username"])
            except Exception:
                pass
        await db.commit()
    return {"created": created, "count": len(created)}

@app.put("/api/admin/users/{user_id}/quota")
async def admin_update_quota(user_id: str, req: UpdateQuotaReq, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE users SET daily_quota=?, monthly_quota=? WHERE id=?",
                         (req.daily_quota, req.monthly_quota, user_id))
        await db.commit()
    return {"ok": True}

@app.put("/api/admin/users/{user_id}/toggle")
async def admin_toggle_user(user_id: str, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT is_active FROM users WHERE id=?", (user_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(404, "用户不存在")
        new_status = 0 if row[0] else 1
        await db.execute("UPDATE users SET is_active=? WHERE id=?", (new_status, user_id))
        await db.commit()
    return {"is_active": new_status}

# === API 配置管理 ===
@app.get("/api/admin/settings")
async def admin_get_settings(request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT key, value FROM settings")
        rows = {r["key"]: r["value"] for r in await cur.fetchall()}
    return {
        "openai_api_key": rows.get("openai_api_key", OPENAI_API_KEY)[:8] + "***" if rows.get("openai_api_key", OPENAI_API_KEY) else "",
        "openai_base_url": rows.get("openai_base_url", OPENAI_BASE_URL or ""),
        "max_concurrent": rows.get("max_concurrent", str(MAX_CONCURRENT)),
        "default_daily_quota": rows.get("default_daily_quota", str(DEFAULT_DAILY_QUOTA)),
    }

@app.post("/api/admin/settings")
async def admin_save_settings(request: Request):
    await require_admin(request)
    body = await request.json()
    global openai_client, semaphore
    async with aiosqlite.connect(DB_PATH) as db:
        for key, value in body.items():
            if key in ("openai_api_key", "openai_base_url", "max_concurrent", "default_daily_quota"):
                await db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
        await db.commit()
    # 热更新 OpenAI 客户端
    if "openai_api_key" in body and body["openai_api_key"]:
        kwargs = {"api_key": body["openai_api_key"]}
        base_url = body.get("openai_base_url", "")
        if base_url:
            kwargs["base_url"] = base_url
        openai_client = AsyncOpenAI(**kwargs)
    if "max_concurrent" in body:
        semaphore = asyncio.Semaphore(int(body["max_concurrent"]))
    return {"ok": True, "message": "设置已保存并生效"}
@app.get("/api/admin/stats")
async def admin_stats(request: Request, days: int = 7):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        # 每日消耗
        cur = await db.execute("""
            SELECT DATE(created_at) as day, COUNT(*) as count
            FROM generations WHERE status='done'
            AND created_at >= date('now', 'localtime', ?)
            GROUP BY DATE(created_at) ORDER BY day
        """, (f"-{days} days",))
        daily = [dict(r) for r in await cur.fetchall()]
        # 每用户消耗
        cur = await db.execute("""
            SELECT u.display_name, u.username, COUNT(g.id) as count
            FROM generations g JOIN users u ON g.user_id = u.id
            WHERE g.status='done' AND g.created_at >= date('now','localtime', ?)
            GROUP BY g.user_id ORDER BY count DESC
        """, (f"-{days} days",))
        by_user = [dict(r) for r in await cur.fetchall()]
        # 总计
        cur = await db.execute("SELECT COUNT(*) FROM generations WHERE status='done'")
        total = (await cur.fetchone())[0]
    return {"daily": daily, "by_user": by_user, "total_all_time": total}

# === 企业素材库（管理员可看全部） ===
@app.get("/api/admin/gallery")
async def admin_gallery(request: Request, page: int = 1, limit: int = 40):
    await require_admin(request)
    offset = (page - 1) * limit
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("""
            SELECT g.*, u.display_name, u.username
            FROM generations g JOIN users u ON g.user_id = u.id
            WHERE g.status='done' ORDER BY g.created_at DESC LIMIT ? OFFSET ?
        """, (limit, offset))
        rows = [dict(r) for r in await cur.fetchall()]
        cur2 = await db.execute("SELECT COUNT(*) FROM generations WHERE status='done'")
        total = (await cur2.fetchone())[0]
    return {"items": rows, "total": total, "page": page}

# === 模板管理（管理员） ===
@app.post("/api/admin/templates")
async def admin_create_template(request: Request):
    await require_admin(request)
    body = await request.json()
    tid = uuid.uuid4().hex[:12]
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO templates (id, name, category, prompt_template) VALUES (?, ?, ?, ?)",
            (tid, body["name"], body.get("category", ""), body["prompt_template"])
        )
        await db.commit()
    return {"id": tid}

@app.delete("/api/admin/templates/{tid}")
async def admin_delete_template(tid: str, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM templates WHERE id=?", (tid,))
        await db.commit()
    return {"ok": True}

# === 静态页面 ===
@app.get("/")
async def index_page():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/admin")
async def admin_page():
    return FileResponse(BASE_DIR / "admin.html")

# === 启动 ===
if __name__ == "__main__":
    import uvicorn
    import socket
    # 获取局域网 IP
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
    except Exception:
        local_ip = "127.0.0.1"
    finally:
        s.close()

    print("=" * 60)
    print("  AI 图像生成平台已启动!")
    print(f"  员工访问地址: http://{local_ip}:8000")
    print(f"  管理后台地址: http://{local_ip}:8000/admin")
    print(f"  默认管理员: admin / admin123")
    print("=" * 60)
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
