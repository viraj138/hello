"""
Standalone demo for the Salon Front Desk AI.
Mocks out Redis, Composio, OpenAI, and WhatsApp so it runs with zero credentials.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

# ── Patch heavy external deps before importing main ──────────────
import sys, types

# Stub codewords_client
cw = types.ModuleType("codewords_client")
def _log(*a, **kw): print(*a, *[f"{k}={v}" for k, v in kw.items()])
cw.logger = MagicMock(info=_log, warning=_log, error=_log)
cw.run_service = lambda app: None

class FakeRedis:
    def __init__(self): self._store = {}
    async def get(self, k): return self._store.get(k)
    async def set(self, k, v, ex=None): self._store[k] = v
    async def rpush(self, k, v):
        self._store.setdefault(k, []).append(v)
        return len(self._store[k])
    async def expire(self, k, t): pass
    async def lrange(self, k, s, e): return self._store.get(k, [])
    async def lpush(self, k, v):
        self._store.setdefault(k, []).insert(0, v)

fake_redis_instance = FakeRedis()

from contextlib import asynccontextmanager
@asynccontextmanager
async def fake_redis_client():
    yield fake_redis_instance, "demo"

cw.redis_client = fake_redis_client

class FakeCodewordsClient:
    async def __aenter__(self): return self
    async def __aexit__(self, *a): pass
    async def run(self, **kwargs):
        r = MagicMock()
        r.json.return_value = {"successful": True, "data": {"id": "evt_DEMO123", "free_slots": [{"start": "09:00"}]}}
        r.raise_for_status = lambda: None
        return r

cw.AsyncCodewordsClient = FakeCodewordsClient
sys.modules["codewords_client"] = cw

# Stub openai
import openai as _openai_real
_orig_parse = None

sys.path.insert(0, "/home/user/hello")

# ── Now import main (patching OpenAI parse call) ─────────────────
from unittest.mock import patch, AsyncMock

SCENARIOS = [
    {
        "label": "1. Book a haircut",
        "intent_mock": {
            "action": "book", "service_key": "haircut",
            "preferred_staff": "Sarah", "preferred_date": "2026-04-10",
            "preferred_time": "14:00", "booking_id_to_modify": "", "special_requests": "",
        },
        "request": {
            "customer_name": "Jane Doe",
            "customer_email": "jane@example.com",
            "customer_phone": "+12025551234",
            "message": "I'd like a haircut with Sarah on April 10th at 2pm",
            "action": "auto",
        },
    },
    {
        "label": "2. Walk-in for manicure",
        "intent_mock": {
            "action": "walkin", "service_key": "manicure",
            "preferred_staff": "", "preferred_date": "", "preferred_time": "",
            "booking_id_to_modify": "", "special_requests": "",
        },
        "request": {
            "customer_name": "Bob Smith",
            "customer_email": "",
            "customer_phone": "",
            "message": "I'm here for a walk-in manicure",
            "action": "walkin",
        },
    },
    {
        "label": "3. List services (info)",
        "intent_mock": {
            "action": "info", "service_key": "",
            "preferred_staff": "", "preferred_date": "", "preferred_time": "",
            "booking_id_to_modify": "", "special_requests": "",
        },
        "request": {
            "customer_name": "Alice",
            "customer_email": "",
            "customer_phone": "",
            "message": "What services do you offer?",
            "action": "info",
        },
    },
    {
        "label": "4. Error — missing date/time",
        "intent_mock": {
            "action": "book", "service_key": "facial",
            "preferred_staff": "", "preferred_date": "", "preferred_time": "",
            "booking_id_to_modify": "", "special_requests": "",
        },
        "request": {
            "customer_name": "Carlos",
            "customer_email": "",
            "customer_phone": "",
            "message": "Book me a facial",
            "action": "book",
        },
    },
    {
        "label": "5. Error — unknown service",
        "intent_mock": {
            "action": "book", "service_key": "laser_tattoo_removal",
            "preferred_staff": "", "preferred_date": "2026-04-11", "preferred_time": "10:00",
            "booking_id_to_modify": "", "special_requests": "",
        },
        "request": {
            "customer_name": "Dana",
            "customer_email": "",
            "customer_phone": "",
            "message": "Book laser tattoo removal tomorrow at 10am",
            "action": "book",
        },
    },
]

async def run_demo():
    from main import process, BookingRequest, AIIntent
    from fastapi import HTTPException

    print("\n" + "="*60)
    print("  SALON FRONT DESK AI — DEMO")
    print("="*60)

    for s in SCENARIOS:
        print(f"\n{'─'*60}")
        print(f"  {s['label']}")
        print(f"  Message : \"{s['request']['message']}\"")

        parsed = AIIntent(**s["intent_mock"])

        with patch("main.parse_customer_intent", new=AsyncMock(return_value=parsed)), \
             patch("main.send_email",    new=AsyncMock(return_value=True)), \
             patch("main.send_whatsapp", new=AsyncMock(return_value=True)), \
             patch("main.notify_staff",  new=AsyncMock(return_value=True)):
            try:
                req = BookingRequest(**s["request"])
                resp = await process(req)
                print(f"  Success : {resp.success}")
                print(f"  Message : {resp.message}")
                if resp.booking_id:
                    print(f"  Booking : {resp.booking_id}")
                if resp.calendar_event_id:
                    print(f"  CalEvent: {resp.calendar_event_id}")
                if resp.upsell_suggestions:
                    print(f"  Upsells : {resp.upsell_suggestions}")
                if resp.notifications_sent:
                    print(f"  Notified: {resp.notifications_sent}")
                if resp.queue_position:
                    print(f"  Queue # : {resp.queue_position}")
            except HTTPException as e:
                print(f"  HTTP {e.status_code}: {e.detail}")

    print(f"\n{'='*60}")
    print("  Demo complete.")
    print("="*60 + "\n")

asyncio.run(run_demo())
